"""Forward shadow dashboard and evaluation (Phase 6, research only).   usage: python -m forward.report <store.jsonl> [out.html]

status() reads the append-only store and says, separately and plainly: is the infrastructure working, is LIVE collection active, is the evaluation
pending or complete, and (only when complete) PASSED / FAILED / INCONCLUSIVE by the frozen rule. Rehearsal stores are labelled REHEARSAL and can
never reach a verdict. Scores are never shown as probabilities."""
import html, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from forward import store as st                                            # noqa: E402
from ml import wf, calibration as cal                                     # noqa: E402

H, DAY = 3600000, 86400000


def _stats(vals, days, k=2):
    vals = np.asarray(vals, float)
    if not len(vals): return dict(n=0)
    ci = wf.clustered(vals, np.asarray(days), alpha=.05 / k)
    daily = {}
    for v, d_ in zip(vals, days): daily.setdefault(d_, []).append(v)
    eq = np.cumsum([np.mean(daily[d_]) for d_ in sorted(daily)]); dd = float(np.min(eq - np.maximum.accumulate(np.r_[0, eq])[1:])) if len(eq) else 0.
    pos, neg = vals[vals > 0].sum(), -vals[vals < 0].sum()
    return dict(n=len(vals), days=len(set(days)), mean=round(float(vals.mean()), 5), median=round(float(np.median(vals)), 5), low=ci.get("low"), high=ci.get("high"),
                win_rate=round(float((vals > 0).mean()), 4), worst=round(float(vals.min()), 5), p05=round(float(np.quantile(vals, .05)), 5),
                profit_factor=round(float(pos / neg), 3) if neg > 0 else None, max_drawdown_daily_mean_sum=round(dd, 5))


def status(store, spec, now, mode=None):
    mode = mode or ("LIVE" if store.activation("LIVE") else "REHEARSAL")
    recs = [r for r in store.records if r.get("mode") == mode]; runs = [r for r in recs if r["type"] == "RUN"]; missed = [r for r in recs if r["type"] == "MISSED"]
    preds = [r for r in recs if r["type"] == "PREDICTION"]; act = store.activation(mode)
    ok, problems = store.verify(); last_ok = max((r["created_ms"] for r in runs if r["status"] == "OK"), default=None)
    hours = len(runs) + len(missed); ok_runs = sum(r["status"] == "OK" for r in runs)
    if mode == "LIVE" and act:                    # every hour since the start counts, also hours with no record at all (a schedule that stopped)
        expected = max(0, (now // H * H - act["start_ms"]) // H + 1) if now >= act["start_ms"] else 0
        missed_share = round(1 - ok_runs / expected, 4) if expected else None
    else: expected = hours; missed_share = round(len(missed) / hours, 4) if hours else None
    out = dict(mode=mode, now_ms=now, store_ok=ok, store_problems=problems[:5], records=len(recs))
    out["collector"] = dict(runs=len(runs), ok=sum(r["status"] == "OK" for r in runs), failed=sum(r["status"] == "FAILED" for r in runs), missed_hours=len(missed),
                            expected_hours=expected, missed_share=missed_share, missed_rule="hours without an OK run (MISSED, FAILED or no record) / hours since the start",
                            last_successful_run_ms=last_ok,
                            heartbeat_age_hours=round((now - last_ok) / H, 2) if last_ok else None, last_errors=[r["error"] for r in runs if r["status"] == "FAILED"][-3:])
    pend = sum(1 for p in preds if p["observation_id"] not in store.out); out["observations"] = dict(predictions=len(preds), pending_outcomes=pend, completed_outcomes=len(preds) - pend,
                                                                                                    candidates=len({p["candidate_id"] for p in preds}))
    outc = Counter(store.outcome(p["observation_id"])["status"] for p in preds if p["observation_id"] in store.out); out["outcome_status"] = dict(outc)
    days_run = (now - act["start_ms"]) / DAY if act else None
    models = {}
    for m in spec["models"]:
        mp = [p for p in preds if p.get("model_name") == m]; dec = Counter(p["decision"] for p in mp)
        def res(filter_fn, field="primary"):
            v, d_, reg = [], [], []
            for p in mp:
                if not filter_fn(p): continue
                o = store.outcome(p["observation_id"])
                if o and o["status"] == "RESOLVED" and (mode != "LIVE" or p["prospective"]): v.append(o[field]["net_return"]); d_.append(p["market_ms"] // DAY); reg.append(p["market_regime"].get("primary"))
            return v, d_, reg
        v, d_, reg = res(lambda p: p["selected"]); g2v, g2d, _ = res(lambda p: p["g2_keep"]); sv, sd, _ = res(lambda p: p["decision"] in ("RESEARCH_LONG", "RESEARCH_SHORT"))
        nv, nd, _ = res(lambda p: p["selected"], "secondary_normal_slippage")
        by_reg = {}
        for x, g in zip(v, reg): by_reg.setdefault(g, []).append(x)
        cal_rows = [(p["model_score"], store.outcome(p["observation_id"])["primary"]["net_return"] > 0) for p in mp if p["g2_keep"] and p["observation_id"] in store.out
                    and store.outcome(p["observation_id"])["status"] == "RESOLVED"]
        calib = dict(status="PROBABILITY_NOT_VERIFIED", labels=len(cal_rows))
        if m == "logreg" and len(cal_rows) >= 50:
            mt = cal.metrics(np.array([a for a, _ in cal_rows]), np.array([b for _, b in cal_rows], int)); calib.update(ece=mt["ece"], brier=mt["brier"], base_rate=mt["base_rate"])
        prim = _stats(v, d_); base = _stats(g2v, g2d)
        enough = prim.get("n", 0) >= spec["minimum_sample"]["selected_resolved"] and prim.get("days", 0) >= spec["minimum_sample"]["independent_days"]
        models[m] = dict(model_id=spec["models"][m]["model_id"], predictions=len(mp), selected=sum(p["selected"] for p in mp), decisions=dict(dec),
                         no_trade_share=round(dec.get("NO_TRADE", 0) / len(mp), 4) if mp else None, conflicted_share=round(dec.get("CONFLICTED", 0) / len(mp), 4) if mp else None,
                         primary=prim, secondary_normal_slippage=_stats(nv, nd), engine_population=_stats(sv, sd), g2_baseline=base,
                         selected_blocked=sum(p["selected"] and p["decision"] == "BLOCKED" for p in mp),
                         populations=dict(model_selection="primary: every selected prediction whatever the engine decided (BLOCKED included); judges the MODEL only",
                                          confirmation_engine="engine_population: decision RESEARCH_LONG or RESEARCH_SHORT only, descriptive, no verdict; BLOCKED, NO_TRADE, "
                                                              "CONFLICTED, RESEARCH_WATCH, INSUFFICIENT_DATA and INVALID_DATA never count as confirmations"),
                         by_regime={k: dict(n=len(x), mean=round(float(np.mean(x)), 5)) for k, x in by_reg.items()}, calibration=calib,
                         evidence=dict(minimum_met=enough, selected_resolved=prim.get("n", 0), days=prim.get("days", 0), needed=spec["minimum_sample"]))
        models[m]["verdict"] = _verdict(mode, days_run, out["collector"]["missed_share"], prim, base, enough)
    out["models"] = models
    phase = ["INFRASTRUCTURE_OPERATIONAL" if ok and out["collector"]["ok"] else "INFRASTRUCTURE_NOT_VERIFIED"]
    if mode == "LIVE":
        active = last_ok is not None and now - last_ok <= 2 * H; phase.append("FORWARD_COLLECTION_ACTIVE" if active else "FORWARD_COLLECTION_STOPPED")
        done = all(x["verdict"] in ("PASSED", "FAILED", "INCONCLUSIVE") for x in models.values()); phase.append("FORWARD_EVALUATION_COMPLETED" if done else "FORWARD_EVALUATION_PENDING")
    else: phase += ["REHEARSAL_ONLY: research-exposed replay data, not forward evidence", "FORWARD_COLLECTION_NOT_STARTED"]
    out["phase"] = phase; out["progress"] = dict(days=round(days_run, 2) if days_run is not None else None, minimum_days=spec["duration"]["minimum_days"], maximum_days=spec["duration"]["maximum_days"])
    return out


def _verdict(mode, days, missed_share, prim, base, enough):
    if mode != "LIVE": return "NOT_APPLICABLE (rehearsal)"
    if days is None or days < 90: return "PENDING"
    if missed_share is not None and missed_share > .25: return "INCONCLUSIVE"
    if not enough: return "INCONCLUSIVE" if days >= 180 else "PENDING"
    passed = prim["low"] is not None and prim["low"] > 0 and prim["mean"] > base.get("mean", np.inf)
    return "PASSED" if passed else "FAILED"


def _pct(x): return "—" if x is None else f"{100 * x:+.2f}%"


def html_page(s):
    e = html.escape
    rows = "".join(f"<tr><td>{e(m)}</td><td>{x['predictions']}</td><td>{x['selected']}</td><td>{x['primary'].get('n', 0)}</td><td>{x['primary'].get('days', 0)}</td>"
                   f"<td>{_pct(x['primary'].get('mean'))}</td><td>{_pct(x['primary'].get('low'))} to {_pct(x['primary'].get('high'))}</td><td>{_pct(x['primary'].get('worst'))}</td>"
                   f"<td>{_pct(x['primary'].get('max_drawdown_daily_mean_sum'))}</td><td>{_pct(x['g2_baseline'].get('mean'))}</td><td>{x['no_trade_share']}</td>"
                   f"<td>{x['conflicted_share']}</td><td>{e(x['calibration']['status'])}</td><td><b>{e(x['verdict'])}</b></td></tr>" for m, x in s["models"].items())
    dec = "".join(f"<li>{e(m)}: {e(json.dumps(x['decisions']))}</li>" for m, x in s["models"].items())
    reg = "".join(f"<li>{e(m)}: {e(json.dumps(x['by_regime']))}</li>" for m, x in s["models"].items())
    c = s["collector"]; o = s["observations"]
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>AXION forward shadow status (research only)</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;margin:24px;color:#1b1b1b;background:#fafafa}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:right}}
th{{background:#eee}}td:first-child{{text-align:left}}.tag{{display:inline-block;padding:2px 8px;margin:2px;border-radius:4px;background:#e6e6e6}}.warn{{background:#fff3cd;padding:8px;border:1px solid #e0c060}}</style></head><body>
<h1>Forward shadow status: Futures logistic and ridge (research only)</h1>
<p class="warn">Paper only. No phone message, no order, no active model. Scores are ranks, <b>PROBABILITY_NOT_VERIFIED</b>. Mode: <b>{e(s['mode'])}</b>.</p>
<p>{''.join(f'<span class="tag">{e(p)}</span>' for p in s['phase'])}</p>
<h2>Collector</h2><p>Runs {c['runs']} (OK {c['ok']}, failed {c['failed']}), missed hours {c['missed_hours']} (share {c['missed_share']}), last successful run (ms) {c['last_successful_run_ms']},
heartbeat age {c['heartbeat_age_hours']} h. Store intact: {s['store_ok']}. Last errors: {e('; '.join(c['last_errors']) or 'none')}</p>
<h2>Observations</h2><p>Predictions {o['predictions']} on {o['candidates']} candidates; outcomes completed {o['completed_outcomes']}, pending {o['pending_outcomes']};
outcome status {e(json.dumps(s['outcome_status']))}. Progress: day {s['progress']['days']} of minimum {s['progress']['minimum_days']} (maximum {s['progress']['maximum_days']}).</p>
<h2>Models (primary = adverse execution, net after costs, day-clustered 97.5% interval)</h2>
<table><tr><th>Model</th><th>Predictions</th><th>Selected</th><th>Resolved selected</th><th>Days</th><th>Mean net</th><th>Interval</th><th>Worst</th><th>Drawdown</th><th>G2 baseline mean</th><th>NO_TRADE share</th><th>CONFLICTED share</th><th>Calibration</th><th>Verdict</th></tr>{rows}</table>
<h3>Decision distribution</h3><ul>{dec}</ul><h3>By market regime (primary, selected)</h3><ul>{reg}</ul>
</body></html>"""


if __name__ == "__main__":
    import time
    s_ = st.Store(sys.argv[1]); spec = json.loads((Path(__file__).parent / "spec6.json").read_text()); now = int(time.time() * 1000)
    if s_.records: now = max(now if s_.activation("LIVE") else 0, max(r["created_ms"] for r in s_.records))
    res = status(s_, spec, now); print(json.dumps(res, indent=1, default=str)[:4000])
    if len(sys.argv) > 2: Path(sys.argv[2]).write_text(html_page(res), encoding="utf-8")
