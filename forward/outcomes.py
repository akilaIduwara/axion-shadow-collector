"""Outcome reconciliation for forward predictions (Phase 6), separate from the collector. It runs later, reads only bars that closed after the
prediction, and appends one OUTCOME record per observation; the prediction itself is never touched.

Execution (frozen in spec6.json): the entry is the open of the first full hour after the prediction was recorded (bar i+2 of the scored bar i),
which is the Phase 5 'adverse' timing. Primary outcome: label L1 adverse (that entry, slippage x3, stop first when stop and target share a bar, a
touch of the target is not a fill, settled funding). Secondary: the same entry with normal slippage. Gaps, delistings and exchange interruptions are
reported as such: INCOMPLETE (wait), UNRESOLVED (more than 10% of the window missing, or still incomplete after `give_up_hours`), delisted closes."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from ml import labels as lb                                                       # noqa: E402

H = 3600000
KEEP = ("status", "reason", "exit_reason", "ambiguous", "delisted", "entry", "stop", "target", "risk_pct", "gross_return", "fees", "slippage", "funding", "net_return",
        "net_r", "fixed_horizon_return", "mfe", "mae", "bars_held", "time_to_target", "time_to_stop", "positive")


def _grid(b, start_open, end_open):
    """Hourly grid from start_open to end_open with NaN where the source had no bar (never filled)."""
    t = np.arange(start_open, end_open + H, H, dtype="int64"); out = {k: np.full(len(t), np.nan) for k in ("o", "h", "l", "c", "qv")}
    cols = ((np.asarray(b["t"], "int64") - start_open) // H).astype(int); ok = (cols >= 0) & (cols < len(t))
    for k in out: out[k][cols[ok]] = np.asarray(b[k], float)[ok]
    return t, out


def label_one(src, p, now, horizon=72, give_up_hours=168):
    """(outcome body or None when it is too early). p = PREDICTION record."""
    bar_open = p["market_ms"] - H; entry_open = p["market_ms"] + H; last_needed = entry_open + (horizon - 1) * H
    if now < last_needed + H: return None                                          # window not closed yet
    b = src.bars(p["symbol"], bar_open - 23 * H, last_needed); t, g = _grid(b, bar_open - 23 * H, last_needed)
    v = np.where(np.isfinite(g["qv"]), g["qv"], 0.); qv24 = np.convolve(v, np.ones(24))[:len(v)]; qv24[:23] = np.nan
    i = 23; fin = np.nonzero(np.isfinite(g["c"]))[0]
    trading = p["symbol"] in src.trading([p["symbol"]])
    if len(fin) and fin[-1] < len(t) - 1:                                           # bars stop before the window ends
        if trading and now < last_needed + give_up_hours * H: return None           # exchange data late or interrupted: wait
        if not trading: t, g, qv24 = t[: fin[-1] + 1], {k: x[: fin[-1] + 1] for k, x in g.items()}, qv24[: fin[-1] + 1]   # delisted: close at the last price
    ft, fr = src.funding(p["symbol"], entry_open - H, last_needed + H)
    args = (g["o"], g["h"], g["l"], g["c"], qv24)
    adv = lb.label(*args, i, p["direction"], p["stop"], "Futures", False, t=t, funding=(ft, fr), adverse=True, horizon=horizon)
    nor = lb.label(*args, i + 1, p["direction"], p["stop"], "Futures", False, t=t, funding=(ft, fr), adverse=False, horizon=horizon)
    e = i + 2
    exit_ms = int(t[e + adv["bars_held"] - 1] + H) if adv.get("status") == "RESOLVED" else None
    gaps = int((~np.isfinite(g["c"][e:])).sum()) if len(g["c"]) > e else None
    return dict(observation_id=p["observation_id"], outcome_ms=now, status=adv["status"], entry_open_ms=int(t[e]) if len(t) > e else None, exit_ms=exit_ms,
                primary={k: adv.get(k) for k in KEEP if k in adv}, secondary_normal_slippage={k: nor.get(k) for k in KEEP if k in nor}, missing_bars_in_window=gaps,
                label_version=lb.LABEL_VERSION, execution="entry at the open of the first full hour after the prediction; adverse = slippage x3")


def reconcile(now, src, store, mode):
    """Append outcomes for every prediction of `mode` whose window has closed. Returns counts."""
    done = waiting = 0; cache = {}
    for oid, p in list(store.pred.items()):
        if p["mode"] != mode or oid in store.out: continue
        key = (p["symbol"], p["market_ms"], p["direction"], p["stop"])               # both models share one candidate's outcome
        if key not in cache: cache[key] = label_one(src, p, now)
        body = cache[key]
        if body is None: waiting += 1; continue
        store.append("OUTCOME", dict(body, observation_id=oid, mode=mode, created_ms=now)); done += 1
    return dict(recorded=done, waiting=waiting)
