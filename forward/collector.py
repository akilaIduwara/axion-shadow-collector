"""Forward shadow collector (Phase 6). One run = one closed UTC hour: it rebuilds the frozen Phase 4/5 Futures pipeline from bars that had closed
by the run's clock, scores every candidate with the two frozen linear models, passes each through the NO_TRADE engine and appends PREDICTION
records. Paper only: nothing is sent, nothing is ordered, no model is activated.

Safeguards: one run per hour (idempotent, a lock against parallel runs), hours without a run are recorded as MISSED (never reconstructed), a run
more than `freshness_min` minutes after the bar close records MISSED instead of a late prediction, a clock that disagrees with the exchange by more
than `max_clock_skew_ms` stops the run, frozen files whose hashes differ from the specification stop the run, and every failure is a RUN record
with the error. LIVE mode refuses to run before an ACTIVATION record exists (the owner's approval)."""
import hashlib, json, sys, time, traceback
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from knowledge import detectors as d                                        # noqa: E402
from brains import regime as rg, adapters                                    # noqa: E402
from brains.base import Series                                               # noqa: E402
from brains.futures import FuturesBrain                                      # noqa: E402
from ml import dataset as ds, groups as gr, labels as lb                     # noqa: E402
from decision import confirm, engine                                         # noqa: E402
from forward import models as fm, store as st                                # noqa: E402

VERSION = "FC1"
H = 3600000
SPEC_FILE = Path(__file__).parent / "spec6.json"
SPEC_HASH_FILE = Path(__file__).parent / "spec6.sha256"
EXCLUDE = ("BLOCKED", "INVALID_DATA", "INSUFFICIENT_DATA")


def spec_hash(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_spec(path=SPEC_FILE, hash_file=SPEC_HASH_FILE):
    spec = json.loads(Path(path).read_text(encoding="utf-8")); h = spec_hash(spec)
    if Path(hash_file).read_text().strip() != h: raise RuntimeError("spec6.json differs from its frozen hash: collector refused")
    return spec, h


def frozen_problems(spec, root=ROOT):
    """Files whose content differs from the frozen specification (empty list = everything as frozen)."""
    out = []
    for rel, want in spec["frozen_files"].items():
        p = Path(root) / rel
        if not p.exists(): out.append(f"{rel} missing")
        elif hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != want: out.append(f"{rel} changed")
    return out


def build_series(src, spec, end_open):
    """Series of the frozen universe at the close of the bar that opened at end_open, with the whole-market regime (as research/brains/adapters)."""
    hours = spec["sampling"]["history_hours"]; M = src.market(end_open, hours); names = list(M["names"]); t = np.asarray(M["t"], "int64")
    if int(t[-1]) != end_open: raise RuntimeError("market data does not reach the bar being scored")
    ref = names.index("BTCUSDT")
    reg = rg.classify(t, M["c"], M["qv"], ref, M["h"][ref], M["l"][ref], min_volume=2e6)
    unavailable0 = {x: why for x, (s_, why) in adapters.AVAILABILITY["Futures"].items() if s_ == "UNAVAILABLE"}
    out, missing = {}, {}
    for u in spec["universe"]:
        sym = u["symbol"]
        if sym not in names: missing[sym] = "not listed by the source"; continue
        k = names.index(sym); c = M["c"][k]; fin = np.nonzero(np.isfinite(c))[0]
        if not len(fin) or fin[-1] != len(t) - 1: missing[sym] = "no closed bar for this hour (not trading, suspended or late data)"; continue
        a = fin[0]; sl = slice(a, len(t))
        bars = d.Bars(t[sl], M["o"][k, sl], M["h"][k, sl], M["l"][k, sl], c[sl], M["qv"][k, sl], "Futures", "1h")
        extra = {key: v[sl] for key, v in reg.items()}; unavailable = dict(unavailable0)
        ft, fr = src.funding(sym, int(t[a]) - 9 * H, end_open + H)
        if len(ft):
            idx = np.searchsorted(ft, bars.t + H, side="right") - 1; extra["funding"] = np.where(idx >= 0, fr[np.maximum(idx, 0)], np.nan)
        else: unavailable["funding"] = "no settled funding rate for this contract"
        sp = src.spot_close(sym, bars.t)
        if sp is not None: extra["spot_close"] = sp
        else: unavailable["spot_price"] = "the contract has no Spot pair here"
        out[sym] = Series(sym, "Futures", bars, extra, dict(not_a_coin=u["not_a_coin"]), unavailable)
    return out, missing


def candidates(series, now):
    brain = FuturesBrain(); recs = []
    for s in series.values(): recs += brain.at(s, len(s.bars) - 1, as_of=now)
    return [r for r in recs if r["strategy_id"] != "data_gate" and r["research_status"] not in EXCLUDE], recs


def rows_for(cands, bar_close, cooldown_last, cooldown_hours):
    """Phase 5 feature rows and the G2 flags (setup_first, 24 h cooldown) for the candidates of one hour."""
    same = Counter((r["timestamp"], r["direction"]) for r in cands); rows = []
    for r in cands:
        f = ds.features(r); inv = r["invalidation_evidence"]; stop = inv[0]["level"] if inv else None; close = r["feature_snapshot"].get("close")
        q = r["feature_snapshot"].get("quote_volume_24h")
        tradable = bool(q is not None and q >= lb.MIN_VOLUME["Futures"] and stop and close and ((stop < close) if r["direction"] == "long" else (stop > close)))
        f["same_hour_same_direction"] = float(same[(r["timestamp"], r["direction"])])
        rows.append(dict(rec=r, feats=f, family=r["strategy_id"].split(".")[0], direction=r["direction"], stop=stop, close=close, tradable=tradable))
    keep = [x for x in rows if x["tradable"]]; order = {f: k for k, f in enumerate(gr.FAMILY_ORDER)}
    for x in keep:
        same_setup = [y for y in keep if y["rec"]["symbol"] == x["rec"]["symbol"] and y["direction"] == x["direction"]]
        x["feats"]["n_families_same_bar"] = float(len({y["family"] for y in same_setup}))
        x["setup_first"] = min(same_setup, key=lambda y: (order.get(y["family"], 99), y["rec"]["strategy_id"])) is x
        x["feats"]["n_symbols_same_hour"] = float(len({y["rec"]["symbol"] for y in keep if y["direction"] == x["direction"]}))
    for x in sorted(keep, key=lambda y: (y["rec"]["symbol"], y["rec"]["strategy_id"])):
        k = (x["rec"]["symbol"], x["direction"]); last = cooldown_last.get(k)
        x["cooldown_keep"] = bool(x["setup_first"] and (last is None or bar_close - last >= cooldown_hours * H))
        if x["cooldown_keep"]: cooldown_last[k] = bar_close
    for x in rows:
        x.setdefault("setup_first", False); x.setdefault("cooldown_keep", False); x["g2_keep"] = x["cooldown_keep"]
    return rows


def _cooldown_state(store, mode):
    last = {}
    for p in store.pred.values():
        if p["mode"] == mode and p.get("g2_keep"): last[(p["symbol"], p["direction"])] = max(last.get((p["symbol"], p["direction"]), 0), p["market_ms"])
    return last


def _open_positions(store, mode, model_id, bar_close):
    out = []
    for oid, p in store.pred.items():
        if p["mode"] != mode or p["model_id"] != model_id or p["decision"] not in ("RESEARCH_LONG", "RESEARCH_SHORT"): continue
        if p["market_ms"] <= bar_close - 74 * H: continue
        o = store.outcome(oid)
        if o is None or (o.get("exit_ms") or 0) > bar_close: out.append(dict(symbol=p["symbol"], direction=p["direction"]))
    return out


def _compact(ev):
    return [dict(t=e["technique_id"], f=e["family"], s=e["side"], d=e["detail"]) for e in ev]


def run(now, src, store, spec, spec_sha, mode="REHEARSAL", emergency_stop=None, models=None, lock_path=None, check_files=True):
    """One collection for the hour that closed at floor(now). Returns the RUN record (or a MISSED / duplicate note)."""
    bar_close = (now // H) * H; end_open = bar_close - H; started = int(time.time() * 1000)
    if mode == "LIVE" and store.activation("LIVE") is None: raise st.StoreError("LIVE collection needs the owner's ACTIVATION record first")
    with st.Lock(lock_path or Path(store.path).with_suffix(".lock")) as lock:
        if (mode, bar_close) in store.runs or (mode, bar_close) in store.missed: return dict(type="DUPLICATE", bar_close_ms=bar_close)
        act = store.activation(mode); first = act["start_ms"] if act else None; last = store.last_bar(mode)
        if last is not None:
            for h in range(last + H, bar_close, H):
                if first is None or h >= first: store.append("MISSED", dict(mode=mode, bar_close_ms=h, reason="no run recorded for this hour (collector down, delayed or skipped)", created_ms=now))
        late = (now - bar_close) / 60000
        if late > spec["sampling"]["freshness_min"]:
            return store.append("MISSED", dict(mode=mode, bar_close_ms=bar_close, reason=f"run started {late:.0f} min after the bar closed (limit {spec['sampling']['freshness_min']})", created_ms=now))
        base = dict(mode=mode, bar_close_ms=bar_close, run_started_ms=started, collector_version=VERSION, source=src.name, took_over_lock=lock.took_over, created_ms=now)
        try:
            skew = int(src.server_time_ms()) - now
            if abs(skew) > spec["sampling"]["max_clock_skew_ms"]: return store.append("RUN", base | dict(status="FAILED", error=f"clock differs from the exchange by {skew} ms", clock_skew_ms=skew))
            probs = frozen_problems(spec) if check_files else []
            if probs: return store.append("RUN", base | dict(status="FAILED", error="frozen files changed: " + "; ".join(probs), clock_skew_ms=skew))
            models = models or {m: fm.load(m, spec["models"][m]["json_sha256"]) for m in spec["models"]}
            series, missing = build_series(src, spec, end_open)
            cands, all_recs = candidates(series, now)
            rows = rows_for(cands, bar_close, _cooldown_state(store, mode), spec["selection"]["cooldown_hours"])
            spreads = src.spread([u["symbol"] for u in spec["universe"]]) or {}
            dec_count = Counter(); sel = Counter(); written = 0; untradable = Counter()
            conf_cache = {}
            for x in rows:
                r = x["rec"]; sym = r["symbol"]; s = series[sym]; i = len(s.bars) - 1
                if not x["tradable"]:                     # as in Phase 5: never fillable at the decision time -> counted in the RUN record, no prediction
                    q = r["feature_snapshot"].get("quote_volume_24h"); untradable["illiquid (24 h quote volume below 20 M USD)" if not (q and q >= lb.MIN_VOLUME["Futures"]) else "no stop on the losing side"] += 1
                    continue
                key = (sym, x["direction"])
                if key not in conf_cache: conf_cache[key] = confirm.for_candidate(s, i, x["direction"])
                cf = conf_cache[key]
                opposite = any(y["rec"]["symbol"] == sym and y["direction"] != x["direction"] and y["tradable"] for y in rows)
                fh = hashlib.sha256(json.dumps(x["feats"], sort_keys=True, default=str).encode()).hexdigest()[:16]
                slip = lb.DEFAULT["slip_thin"] if (r["feature_snapshot"].get("quote_volume_24h") or 0) < lb.DEFAULT["thin_volume"] else lb.DEFAULT["slip"]
                fund = r["feature_snapshot"].get("funding_rate")
                costs = dict(fees_round_trip=2 * lb.FEES["Futures"], slippage_round_trip=2 * slip, slippage_round_trip_adverse=2 * slip * lb.DEFAULT["adverse_slip_mult"],
                             funding_72h_estimate=None if fund is None else round(-fund * 9 * (1 if x["direction"] == "long" else -1), 6))
                for m, lin in models.items():
                    score = lin.score(x["feats"], x["family"], x["direction"]); cut = spec["models"][m]["selection_cut"]
                    selected = bool(x["g2_keep"] and score >= cut); sel[m] += selected
                    dec = engine.decide(dict(symbol=sym, direction=x["direction"], now_ms=now, bar_close_ms=bar_close, close=x["close"], stop=x["stop"],
                                             atr14_pct=r["feature_snapshot"].get("atr14_pct"), quote_volume_24h=r["feature_snapshot"].get("quote_volume_24h"),
                                             spread=spreads.get(sym), features=r["feature_snapshot"], risk_flags=r["risk_flags"], confirmation=cf["assessment"],
                                             selected=selected, score=score, calibration="PROBABILITY_NOT_VERIFIED", opposite_candidate=opposite,
                                             duplicate=not x["g2_keep"], open_positions=_open_positions(store, mode, lin.id, bar_close), emergency_stop=emergency_stop,
                                             history_bars=len(s.bars), min_history=250))
                    dec_count[(m, dec["decision"])] += 1
                    oid = "O-" + hashlib.sha256(f"{mode}|{lin.id}|{r['candidate_id']}".encode()).hexdigest()[:20]
                    if oid in store.pred: continue
                    store.append("PREDICTION", dict(
                        observation_id=oid, prediction_ms=now, market_ms=bar_close, symbol=sym, market_type="Futures", model_id=lin.id, model_version=spec["models"][m]["json_sha256"][:16],
                        model_name=m, feature_version=ds.FEATURE_VERSION, feature_snapshot_hash=fh, features=x["feats"], model_score=round(score, 8), selection_cut=cut,
                        selected=selected, g2_keep=x["g2_keep"], setup_first=x["setup_first"], cooldown_keep=x["cooldown_keep"], tradable=x["tradable"],
                        decision=dec["decision"], decision_detail=dec, risk_flags=r["risk_flags"], data_freshness_min=round(late, 2), market_regime=r["market_regime"],
                        confirmation_evidence=dict(items=_compact(cf["evidence"]), independent_by_side=cf["assessment"]["independent_by_side"], conflict=cf["assessment"]["conflict"],
                                                   dependency_warnings=cf["assessment"]["dependency_warnings"]),
                        invalidation_evidence=r["invalidation_evidence"], estimated_costs=costs, outcome_status="PENDING", collector_version=VERSION,
                        dataset_version="forward-" + spec_sha[:12], mode=mode, prospective=bool(mode == "LIVE" and late <= spec["sampling"]["freshness_min"]),
                        candidate_id=r["candidate_id"], strategy_id=r["strategy_id"], family=x["family"], direction=x["direction"], stop=x["stop"], close=x["close"],
                        spread=spreads.get(sym), probability_status="PROBABILITY_NOT_VERIFIED", actionable=False, created_ms=now))
                    written += 1
            return store.append("RUN", base | dict(status="OK", clock_skew_ms=skew, series=len(series), symbols_missing=missing, records_from_brain=len(all_recs),
                                                   candidates=len(cands), tradable=sum(x["tradable"] for x in rows), untradable=dict(untradable), g2_kept=sum(x["g2_keep"] for x in rows),
                                                   selected=dict(sel), decisions={f"{m}:{k}": v for (m, k), v in sorted(dec_count.items())}, predictions_written=written,
                                                   source_requests=getattr(src, "requests", None), seconds=round(time.time() - started / 1000, 2)))
        except Exception as e:                                                            # recorded, never hidden; the next hour runs normally
            return store.append("RUN", base | dict(status="FAILED", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:]))
