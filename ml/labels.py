"""Versioned outcome labels for research candidates (Phase 5). Labels look at the future by design; features never do.

Execution model (LABEL_VERSION L1, written before any model was trained):
- Entry: the open of the bar after the candidate's bar (the candidate is known at the close), worsened by slippage.
- Stop: the candidate's invalidation level. Filled at the stop price worsened by slippage, or at the bar's open when the bar opens beyond it (gap).
- Target: 1.5 R from the entry (R = entry-to-stop distance), so different setups are measured on the same risk scale. A target counts only when the
  price trades THROUGH it by `through` (0.1%): a touch is not a fill.
- Both in one bar: the order inside the bar is unknown -> the stop is assumed first (conservative) and the label is marked ambiguous.
- Time: closed at the close of the last bar of the window (default 72 h).
- Costs per side: Spot 0.10%, Futures 0.05%, Alpha 0.10% fees; slippage 0.05% per side, 0.15% when the 24 h quote volume is under 10 M USD.
  Futures also pay or receive the funding settled while the position is open (sign by direction).
- Adverse execution: slippage x3 and the entry one bar later.
Status: RESOLVED, or not labelled at all -- INCOMPLETE (data end before the window ends and no barrier was reached), UNRESOLVED (more than 10% of the
window's bars missing, e.g. a suspension), UNFILLABLE (24 h quote volume at the entry below the market minimum), NO_STOP (no usable invalidation).
A coin whose history ends before the data end (delisted) is closed at its last close and flagged `delisted`. Nothing missing is filled in."""
import numpy as np

LABEL_VERSION = "L1"
FEES = dict(Spot=.001, Futures=.0005, Alpha=.001)
MIN_VOLUME = dict(Spot=2e6, Futures=2e7, Alpha=2e5)
DEFAULT = dict(horizon=72, target_r=1.5, through=.001, slip=.0005, slip_thin=.0015, thin_volume=1e7, max_gap_share=.1, adverse_slip_mult=3., adverse_delay=1)


def label(o, h, l, c, qv24, i, direction, stop, market, data_end, t=None, funding=None, adverse=False, **cfg):
    """Outcome of a candidate made at the close of bar i. o/h/l/c are the symbol's hourly arrays; data_end is True when the arrays end because the
    dataset ends (not because the coin stopped trading). Returns a dict; status != RESOLVED carries no outcome numbers."""
    p = dict(DEFAULT, **cfg); sgn = 1 if direction == "long" else -1; n = len(c)
    base = dict(label_version=LABEL_VERSION, adverse=adverse, horizon=p["horizon"], target_r=p["target_r"])
    if direction not in ("long", "short"): return base | dict(status="NOT_DIRECTIONAL")
    e = i + 1 + (p["adverse_delay"] if adverse else 0)
    if e >= n or not np.isfinite(o[e]): return base | dict(status="INCOMPLETE" if data_end or e >= n else "UNRESOLVED", reason="no entry bar")
    vol = qv24[i]
    if not (np.isfinite(vol) and vol >= MIN_VOLUME[market]): return base | dict(status="UNFILLABLE", reason="24 h quote volume below the market minimum")
    slip = (p["slip_thin"] if vol < p["thin_volume"] else p["slip"]) * (p["adverse_slip_mult"] if adverse else 1)
    entry = o[e] * (1 + sgn * slip); fee = FEES[market]
    if stop is None or not np.isfinite(stop) or (stop - entry) * sgn >= 0: return base | dict(status="NO_STOP", reason="invalidation not on the losing side of the entry")
    risk = abs(entry - stop); target = entry + sgn * p["target_r"] * risk; need = target * (1 + sgn * p["through"])
    end = min(n, e + p["horizon"]); w = slice(e, end); hh, ll, oo, cc = h[w], l[w], o[w], c[w]
    present = np.isfinite(cc)
    if (~present).mean() > p["max_gap_share"]: return base | dict(status="UNRESOLVED", reason="more than 10% of the window missing")
    exit_px = reason = None; k_exit = None; ambiguous = False; t_target = t_stop = None
    for k in range(len(cc)):
        if not present[k]: continue
        hit_stop = (ll[k] <= stop) if sgn > 0 else (hh[k] >= stop); hit_tgt = (hh[k] >= need) if sgn > 0 else (ll[k] <= need)
        if hit_stop and hit_tgt: ambiguous = True
        if hit_stop:
            gap = (oo[k] < stop) if sgn > 0 else (oo[k] > stop); px = oo[k] if gap else stop
            exit_px, reason, k_exit, t_stop = px * (1 - sgn * slip), "stop", k, k + 1; break
        if hit_tgt: exit_px, reason, k_exit, t_target = target * (1 - sgn * slip), "target", k, k + 1; break
    full = end - e == p["horizon"]
    if exit_px is None:
        last = np.nonzero(present)[0]
        if not len(last): return base | dict(status="UNRESOLVED", reason="no prices in the window")
        if not full:
            if data_end: return base | dict(status="INCOMPLETE", reason="data end before the window and no barrier reached")
            exit_px, reason, k_exit = cc[last[-1]] * (1 - sgn * slip), "delisted", last[-1]
        else: exit_px, reason, k_exit = cc[last[-1]] * (1 - sgn * slip), "time", last[-1]
    gross = sgn * (exit_px / entry - 1)
    fund = 0.
    if funding is not None and market == "Futures" and t is not None:
        ft, fr = funding; a, b = t[e], t[e + k_exit] + 3600000                                       # settlements while the position was open
        fund = -sgn * float(np.sum(fr[(ft > a) & (ft <= b)]))
    net = gross - 2 * fee + fund
    seen = slice(0, k_exit + 1)
    mfe = sgn * ((np.nanmax(hh[seen]) if sgn > 0 else np.nanmin(ll[seen])) / entry - 1); mae = sgn * ((np.nanmin(ll[seen]) if sgn > 0 else np.nanmax(hh[seen])) / entry - 1)
    return base | dict(status="RESOLVED", exit_reason=reason, ambiguous=ambiguous, delisted=reason == "delisted", entry=float(entry), stop=float(stop), target=float(target),
                       risk_pct=float(risk / entry), gross_return=float(gross), fees=float(2 * fee), slippage=float(2 * slip), funding=float(fund), net_return=float(net),
                       net_r=float(net / (risk / entry)), fixed_horizon_return=float(sgn * (cc[np.nonzero(present)[0][-1]] / entry - 1)) if full else None,
                       mfe=float(mfe), mae=float(mae), bars_held=int(k_exit + 1), time_to_target=t_target, time_to_stop=t_stop,
                       vol_adjusted=float(gross / max(risk / entry, 1e-9)), positive=bool(net > 0))
