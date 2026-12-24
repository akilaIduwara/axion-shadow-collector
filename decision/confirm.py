"""Multi-confirmation intelligence engine (Phase 6). For one symbol at the close of one bar it lists the evidence that the implemented detectors and
the available data actually support, says which pieces of evidence are built from the same information, and reports conflicts and missing data.

What it deliberately does NOT do:
- It never adds scores and never weights evidence. A count of confirmations is not a probability of success and is never shown as one.
- It never fabricates a confirmation: a technique without code here (e.g. premium/discount zones) or without data (open interest, liquidations,
  mark price, order book) is reported as missing, with the reason.
- Independence is an estimate: evidence is grouped by the information it is built from (family), by the knowledge relation graph
  (research/knowledge/relations.py: 'shares' and 'overlaps' edges, still HYPOTHESIS) and by correlations measured on the Phase 5 training folds.

Every item is known at or before the bar's close (`known_at` <= bar open time + 1 h); `extract` only looks at the series up to bar i."""
import json
from pathlib import Path
import numpy as np
from brains import base, common as cm
from brains.base import Context
from knowledge import detectors as d, relations

VERSION = "C1"
H = 3600000
# family = the information a piece of evidence is built from. Two items of one family are never two independent confirmations.
FAMILY = {"SMC-036": "swing_structure", "SMC-001": "swing_structure", "SMC-008": "swing_structure", "SMC-009": "swing_structure", "SMC-010": "swing_structure",
          "SMC-035": "higher_timeframe", "SMC-025": "liquidity", "SMC-023": "liquidity", "SMC-016": "imbalance", "SMC-029": "imbalance",
          "SMC-011": "order_block", "SMC-012": "order_block", "IND-002": "moving_average", "QNT-009": "moving_average", "IND-005": "volume_weighted_price",
          "IND-007": "oscillator", "IND-035": "participation", "IND-012": "volatility", "IND-037": "volatility",
          "MKT-001": "market_trend", "MKT-009": "market_volatility", "MKT-011": "market_breadth", "MKT-012": "market_breadth", "MKT-014": "market_liquidity"}
CONTEXT_FAMILIES = ("market_trend", "market_volatility", "market_breadth", "market_liquidity")
NOT_HERE = {  # asked for by the Phase 6 command, not computed by this package: reported, never filled
    "SMC-030": "premium zones: listed as IMPLEMENTED in the registry but no detector code exists in this package",
    "SMC-031": "discount zones: no detector code in this package", "ICT-032": "premium/discount arrays: no detector code in this package",
    "IND-008": "Stochastic RSI: not implemented (would overlap RSI anyway)", "IND-009": "MACD: not implemented (would overlap the EMAs anyway)"}
DATA_MISSING = {"DER-001": "open_interest", "DER-009": "liquidations", "DER-011": "open_interest"}
EVENT_WINDOW = dict(bos=12, choch=12, mss=12, sweep=12, fvg=6, disp=6, ob=12, eq=24)


def _ev(tid, side, i, t, detail, value=None):
    reg = base.registry()[tid]
    return dict(technique_id=tid, family=FAMILY[tid], side=side, known_at=int(t[i]), detail=detail, value=None if value is None else base.num(value),
                provenance=base.IMPLEMENTED.get(tid, "knowledge.detectors"), registry_status=reg["implementation_status"])


def _last_event(events, i, window, side=None):
    """The most recent event of a detector known by bar i (event.at <= i) within `window` bars."""
    best = None
    for e in events:
        if e.at <= i and i - e.at < window and (side is None or e.direction == side) and (best is None or e.at > best.at): best = e
    return best


def extract(series, i, ctx=None):
    """Evidence list for the close of bar i of a brains.base.Series. Uses only bars 0..i."""
    s = series if len(series.bars) == i + 1 else series.upto(i)
    ctx = ctx or Context(s); t = s.bars.t; c = ctx.c[i]; out = []
    up_struct = d.Structure().run(s.bars)
    if up_struct.status == d.OK:
        last = [e for e in up_struct.detections if e.at <= i]
        if last: e = last[-1]; out.append(_ev("SMC-001", e.direction, i, t, f"last structure label {e.result}", e.levels.get("price")))
    if np.isfinite(ctx.last_high[i]) and np.isfinite(ctx.last_low[i]):
        out.append(_ev("SMC-036", "neutral", i, t, "last confirmed swing high and low (range)", (ctx.last_high[i] - ctx.last_low[i]) / c))
    mss = d.MarketStructureShift().run(s.bars); eq = d.EqualHighsLows().run(s.bars)
    for name, tid, evs in (("bos", "SMC-008", ctx.bos), ("choch", "SMC-009", ctx.choch), ("mss", "SMC-010", mss.detections if mss.status == d.OK else []),
                           ("sweep", "SMC-025", ctx.sweep), ("fvg", "SMC-016", ctx.fvg), ("disp", "SMC-029", ctx.disp)):
        e = _last_event(evs, i, EVENT_WINDOW[name])
        if e: out.append(_ev(tid, e.direction, i, t, f"{e.result} {i - e.at} bars ago"))
    e = _last_event(eq.detections if eq.status == d.OK else [], i, EVENT_WINDOW["eq"])
    if e: out.append(_ev("SMC-023", "neutral", i, t, f"{e.result} {i - e.at} bars ago (liquidity resting there)"))
    for up in (True, False):
        ob = cm.order_block(ctx, up, "confirm.ob")
        k = np.nonzero(ob[max(0, i - EVENT_WINDOW["ob"] + 1): i + 1])[0]
        if len(k): out.append(_ev("SMC-011" if up else "SMC-012", "bullish" if up else "bearish", i, t, f"return into an {'bullish' if up else 'bearish'} order block {EVENT_WINDOW['ob'] - 1 - k[-1]} bars ago"))
    four = cm.four_hour_trend(ctx, True)[i], cm.four_hour_trend(ctx, False)[i]
    if four[0] or four[1]: out.append(_ev("SMC-035", "bullish" if four[0] else "bearish", i, t, "completed 4 h bars: EMA20 " + ("above" if four[0] else "below") + " EMA50"))
    if np.isfinite(ctx.ema50[i]): out.append(_ev("IND-002", "bullish" if c > ctx.ema50[i] else "bearish", i, t, f"close {'above' if c > ctx.ema50[i] else 'below'} EMA50", ctx.ema50[i]))
    if np.isfinite(ctx.ema50[i]) and np.isfinite(ctx.ema200[i]):
        if ctx.ema50[i] > ctx.ema200[i] and c > ctx.ema50[i]: out.append(_ev("QNT-009", "bullish", i, t, "EMA50 above EMA200 and close above EMA50"))
        elif ctx.ema50[i] < ctx.ema200[i] and c < ctx.ema50[i]: out.append(_ev("QNT-009", "bearish", i, t, "EMA50 below EMA200 and close below EMA50"))
    if np.isfinite(ctx.vwap[i]): out.append(_ev("IND-005", "bullish" if c > ctx.vwap[i] else "bearish", i, t, f"close {'above' if c > ctx.vwap[i] else 'below'} VWAP24", ctx.vwap[i]))
    r = ctx.rsi[i]
    if np.isfinite(r): out.append(_ev("IND-007", "bullish" if r > 55 else "bearish" if r < 45 else "neutral", i, t, "RSI14 above 55" if r > 55 else "RSI14 below 45" if r < 45 else "RSI14 between 45 and 55", r))
    if np.isfinite(ctx.rvol[i]) and ctx.rvol[i] >= 1.5:
        out.append(_ev("IND-035", "bullish" if ctx.c[i] > ctx.o[i] else "bearish", i, t, "relative volume >= 1.5 on a " + ("rising" if ctx.c[i] > ctx.o[i] else "falling") + " bar", ctx.rvol[i]))
    if np.isfinite(ctx.atr[i]): out.append(_ev("IND-012", "neutral", i, t, "ATR14 in percent of price", 100 * ctx.atr[i] / c))
    if np.isfinite(ctx.volreg[i]): out.append(_ev("IND-037", "neutral", i, t, {0: "low", 1: "normal", 2: "high"}.get(int(ctx.volreg[i]), "?") + " volatility regime", ctx.volreg[i]))
    e = s.extra
    if "regime" in e:
        tr = e["regime_trend"][i]
        if np.isfinite(tr): out.append(_ev("MKT-001", {1: "bullish", -1: "bearish", 0: "neutral"}[int(tr)], i, t, "BTC trend " + {1: "up", -1: "down", 0: "sideways"}[int(tr)]))
        v = e["regime_vol"][i]
        if np.isfinite(v): out.append(_ev("MKT-009", "neutral", i, t, "BTC volatility " + {0: "low", 1: "normal", 2: "high"}.get(int(v), "?")))
        if e["regime_crash"][i] == 1: out.append(_ev("MKT-011", "bearish", i, t, "market-wide crash hour (median liquid coin <= -10% in 24 h)", e["regime_median24"][i]))
        m, b = e["regime_median24"][i], e["regime_breadth"][i]
        if np.isfinite(m) and np.isfinite(b):
            side = "bullish" if (m > 0 and b >= .5) else "bearish" if (m < 0 and b < .5) else "neutral"
            out.append(_ev("MKT-012", side, i, t, f"correlated market move: median 24 h {m:+.1%}, {b:.0%} of liquid coins above EMA50", m))
        if e["regime_liquidity"][i] == 1: out.append(_ev("MKT-014", "neutral", i, t, "market liquidity contraction (24 h volume below half its 30-day median)"))
    return out


def missing(series):
    """Evidence that cannot be computed here, with the reason (nothing is filled)."""
    out = [dict(technique_id=k, reason=v, kind="NOT_IMPLEMENTED") for k, v in NOT_HERE.items()]
    out += [dict(technique_id=k, reason=f"{v}: {series.unavailable[v]}", kind="DATA_UNAVAILABLE") for k, v in DATA_MISSING.items() if v in series.unavailable]
    out += [dict(technique_id=None, reason=f"{k}: {v}", kind="DATA_UNAVAILABLE") for k, v in series.unavailable.items() if k not in DATA_MISSING.values()]
    if "regime" not in series.extra: out.append(dict(technique_id="MKT-001", reason="no market context for this series", kind="DATA_UNAVAILABLE"))
    return out


def measured_pairs(path=None):
    """Correlations of confirmation flags measured on the latest Phase 5 Futures training fold (|r| >= 0.3), as technique-id pairs."""
    p = Path(path) if path else Path(__file__).resolve().parents[1] / "ml" / "results" / "phase5_futures.json"
    if not p.exists(): return {}
    pairs = json.loads(p.read_text())["redundancy_last_fold"]["correlated_pairs"]
    return {tuple(k.replace("c_", "").split("~")): v for k, v in pairs.items()}


def dependency_graph(measured=None, threshold=.5):
    """Edges that make two techniques dependent: shared family, 'shares'/'overlaps' relations (HYPOTHESIS), measured |r| >= threshold (MEASURED)."""
    edges = [dict(a=a, b=b, kind=k, basis="HYPOTHESIS", why=w) for a, b, k, w in relations.EDGES if k in ("shares", "overlaps")]
    for (a, b), r in (measured if measured is not None else measured_pairs()).items():
        if abs(r) >= threshold: edges.append(dict(a=a, b=b, kind="measured", basis="MEASURED", why=f"phi {r:+.2f} on the Phase 5 training fold"))
    return edges


def assess(evidence, direction=None, graph=None, missing_items=()):
    """Group dependent evidence, count independent groups per side, flag conflicts. Counts are NOT probabilities."""
    graph = graph if graph is not None else dependency_graph()
    tids = sorted({e["technique_id"] for e in evidence}); parent = {t: t for t in tids}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def join(a, b): parent[find(a)] = find(b)
    by_family = {}
    for e in evidence: by_family.setdefault(e["family"], []).append(e["technique_id"])
    for ts in by_family.values():
        for x in ts[1:]: join(ts[0], x)
    warnings = []
    for g in graph:
        if g["a"] in parent and g["b"] in parent:
            join(g["a"], g["b"]); warnings.append(f"{g['a']} and {g['b']} are not independent ({g['basis']}: {g['why']})")
    for fam, ts in by_family.items():
        if len(set(ts)) > 1: warnings.append(f"{', '.join(sorted(set(ts)))} share the {fam} information: counted once")
    groups = {}
    for e in evidence: groups.setdefault(find(e["technique_id"]), []).append(e)
    G = []
    for items in groups.values():
        sides = sorted({e["side"] for e in items}); fams = sorted({e["family"] for e in items})
        direct = [x for x in sides if x != "neutral"]
        G.append(dict(techniques=sorted({e["technique_id"] for e in items}), families=fams, context=all(f in CONTEXT_FAMILIES for f in fams),
                      side=direct[0] if len(direct) == 1 else "mixed" if direct else "neutral"))
    def count(side, context): return sum(1 for g in G if g["side"] == side and g["context"] == context)
    out = dict(version=VERSION, n_evidence=len(evidence), raw_by_side={s: sum(e["side"] == s for e in evidence) for s in ("bullish", "bearish", "neutral")},
               independent_by_side=dict(bullish=count("bullish", False), bearish=count("bearish", False)),
               context_by_side=dict(bullish=count("bullish", True), bearish=count("bearish", True)), groups=G, mixed_groups=sum(g["side"] == "mixed" for g in G),
               dependency_warnings=sorted(set(warnings)), missing=list(missing_items),
               independence_basis="estimate: families + knowledge relations (HYPOTHESIS) + Phase 5 measured correlations; not a probability",
               note="counts of evidence are not probabilities of success and carry no weights")
    ib = out["independent_by_side"]
    out["conflict"] = bool(ib["bullish"] and ib["bearish"])
    if direction in ("long", "short"):
        want, against = ("bullish", "bearish") if direction == "long" else ("bearish", "bullish")
        out["supporting_groups"], out["opposing_groups"] = ib[want], ib[against]
        out["context_against"] = out["context_by_side"][against] > out["context_by_side"][want]
    return out


def for_candidate(series, i, direction, ctx=None):
    ev = extract(series, i, ctx); return dict(evidence=ev, assessment=assess(ev, direction, missing_items=missing(series)))
