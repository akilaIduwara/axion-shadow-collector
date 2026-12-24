"""The technique registry: one record per technique of the master command, with honest statuses derived from what exists.
Descriptive knowledge (definition, conditions) and executable detection (detectors.py) are kept apart; a record points to its detector by id."""
import json
from pathlib import Path
from . import catalog, detectors

HERE = Path(__file__).parent
VERSION = "2.0.0"
CREATED = "2026-12-25"
PREFIX = {"SMC": "SMC", "ICT": "ICT", "Price action": "PA", "Indicators": "IND", "Wyckoff": "WYC", "Elliott and harmonics": "EWH", "Volume and order flow": "VOF",
          "Derivatives": "DER", "Market-wide": "MKT", "Quantitative": "QNT", "On-chain": "ONC", "News, fundamental and macro": "NFM"}
SCHEMA = {"technique_id": str, "name": str, "category": str, "subcategory": str, "description": str, "definition": str, "detection_spec": (dict, type(None)),
          "required_data": list, "supported_markets": list, "supported_timeframes": list, "bullish_conditions": str, "bearish_conditions": str,
          "confirmation_conditions": str, "invalidation_conditions": str, "risk_considerations": str, "known_limitations": str, "related_techniques": list,
          "source_references": list, "implementation_status": str, "validation_status": str, "version": str, "created_at": str, "updated_at": str}
IMPLEMENTATION = ("REGISTERED", "DEFINED", "IMPLEMENTED", "TESTED", "BLOCKED")
VALIDATION = ("NOT TESTED", "TESTED", "VALIDATED", "REJECTED", "BLOCKED")
SUBJECTIVE = {"Elliott and harmonics", "Wyckoff"}
RESULTS = HERE / "research_results.json"          # what research/all_methods.py found for the research rules (2020-2026, costs, both halves)


def detector_map():
    return {cls.technique_id: cls for cls in detectors.FOUNDATION}


def results():
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}


def build():
    """All records, in a stable order: ids never change as long as the catalog keeps its order (new techniques are appended)."""
    found, res, out = detector_map(), results(), []
    for cat, items in catalog.C.items():
        for k, (name, sub, data, rule) in enumerate(items, 1):
            tid = f"{PREFIX[cat]}-{k:03d}"; det = found.get(tid); state, where = catalog.DATA[data]
            spec = {"detector": det.__name__, "module": "research/knowledge/detectors.py", "parameters": det.params, "rule": (det.__doc__ or "").strip()} if det else \
                   {"research_rule": rule, "module": "research/method_rules.py"} if rule else None
            r = res.get(rule) if rule else None
            impl = "BLOCKED" if state == "BLOCKED" else "TESTED" if det else "IMPLEMENTED" if rule else "REGISTERED"
            valid = "BLOCKED" if state == "BLOCKED" else ("REJECTED" if r and not r.get("passed") else "TESTED" if r else "NOT TESTED")
            lim = [where]
            if cat in SUBJECTIVE: lim.append("subjective in practice; only the operational definition in the code is tested, not the method as traders use it")
            if r: lim.append("as a signal on its own (2020-2026, three candle sizes, costs): at best %s of 100 trades lost in the worse half; none met the phone limits" % r.get("best_loss"))
            if data in ("orderbook", "trades", "liquidations", "onchain", "oi", "longshort", "fundamental"): lim.append("no history on this machine: cannot be tested without new data (Phase 3)")
            out.append(dict(technique_id=tid, name=name, category=cat, subcategory=sub,
                            description=f"{name}: {sub} technique of the {cat} family, as listed in the owner's master command.",
                            definition=(det.__doc__ or "").strip() if det else (f"Operational definition in research/method_rules.py, rule '{rule}'." if rule else "Not yet defined operationally."),
                            detection_spec=spec, required_data=[data], supported_markets=list(catalog.MARKETS) if data != "funding" and cat != "Derivatives" else ["Futures"],
                            supported_timeframes=["1h", "4h", "1d"] if state != "BLOCKED" else [],
                            bullish_conditions="see detection_spec" if spec else "undefined", bearish_conditions="see detection_spec (mirrored)" if spec else "undefined",
                            confirmation_conditions="hypotheses only, see relations.py; none is tested as a confirmation yet",
                            invalidation_conditions="returned by the detector with each detection" if det else "undefined",
                            risk_considerations="no standalone edge found for any tested technique; never a signal on its own (master command 1.3)",
                            known_limitations="; ".join(lim), related_techniques=[], source_references=["owner's Final All-in-One Master Command, Part 3", "Phase 2 command, section 2"],
                            implementation_status=impl, validation_status=valid, version=VERSION, created_at=CREATED, updated_at=CREATED))
    from . import relations
    for a, b, kind, why in relations.EDGES:
        for x, y in ((a, b), (b, a)):
            rec = next(r for r in out if r["technique_id"] == x)
            if y not in rec["related_techniques"]: rec["related_techniques"].append(y)
    return out


def validate(records):
    """Schema check of every record; returns a list of problems (empty = valid)."""
    bad, ids = [], set()
    for r in records:
        for key, kind in SCHEMA.items():
            if key not in r: bad.append(f"{r.get('technique_id')}: missing {key}")
            elif not isinstance(r[key], kind): bad.append(f"{r['technique_id']}: {key} has type {type(r[key]).__name__}")
        if set(r) - set(SCHEMA): bad.append(f"{r.get('technique_id')}: unknown keys {sorted(set(r) - set(SCHEMA))}")
        if r.get("technique_id") in ids: bad.append(f"duplicate id {r['technique_id']}")
        ids.add(r.get("technique_id"))
        if r.get("implementation_status") not in IMPLEMENTATION: bad.append(f"{r['technique_id']}: implementation_status {r.get('implementation_status')}")
        if r.get("validation_status") not in VALIDATION: bad.append(f"{r['technique_id']}: validation_status {r.get('validation_status')}")
        if r.get("validation_status") == "VALIDATED": bad.append(f"{r['technique_id']}: nothing may be VALIDATED without an out-of-sample record")
        for x in r.get("required_data", []):
            if x not in catalog.DATA: bad.append(f"{r['technique_id']}: unknown data {x}")
    return bad


def coverage(records):
    """One row per technique with the columns of the Phase 2 command."""
    yes = lambda b: "YES" if b else "NO"; rows = []
    for r in records:
        spec, data = r["detection_spec"] or {}, catalog.DATA[r["required_data"][0]][0]
        rows.append({"Technique": f"{r['technique_id']} {r['name']}", "Category": r["category"], "Defined": yes(spec), "Data Available": data,
                     "Detector Implemented": "FOUNDATION" if "detector" in spec else "RESEARCH RULE" if "research_rule" in spec else "NO",
                     "Unit Tests": "YES" if "detector" in spec else "LEAK TEST" if "research_rule" in spec else "NO",
                     "Historical Validation": r["validation_status"], "Out-of-Sample Validation": r["validation_status"] if r["validation_status"] in ("REJECTED", "BLOCKED") else "NOT TESTED",
                     "Production Eligible": "NO", "Status": r["implementation_status"]})
    return rows
