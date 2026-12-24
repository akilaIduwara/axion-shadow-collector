"""Shared, deterministic market-regime classifier (research only). Rules, not probabilities. Every value at hour t uses data up to the close of t.

Inputs: a market's close and quote-volume matrices (coins x hours), the row of the reference coin (BTC) and its high/low.
Labels: BULL_TREND, BEAR_TREND, SIDEWAYS (BTC against EMA200 and the 24 h slope of EMA50), HIGH/LOW_VOLATILITY (BTC ATR% ranked against its own
last 200 hours), CRASH (median 24 h move of liquid coins <= -10%), RECOVERY (within 7 days after a crash hour, median 24 h move > 0),
MOMENTUM_EXPANSION (at least 65% of liquid coins above their EMA50 and median 72 h move >= +5%), LIQUIDITY_CONTRACTION (market 24 h quote volume
below half of its median of the last 30 days)."""
import numpy as np, pandas as pd
from knowledge import detectors as d

PRIMARY = ("CRASH", "RECOVERY", "LIQUIDITY_CONTRACTION", "MOMENTUM_EXPANSION", "BULL_TREND", "BEAR_TREND", "SIDEWAYS", "UNAVAILABLE")
TECHNIQUES = dict(trend="MKT-001", volatility="MKT-009", crash="MKT-011", momentum="MKT-012", liquidity="MKT-014")
RULES = dict(crash=-.10, recovery_hours=168, breadth=.65, momentum_72h=.05, liquidity_ratio=.5, liquidity_days=30, min_coins=15)


def classify(t, c, qv, ref, ref_h, ref_l, min_volume=2e6, rules=RULES):
    """Arrays aligned with t: 'regime' (index into PRIMARY) plus the component labels."""
    T = c.shape[1]; c = np.asarray(c, "float64"); qv = np.asarray(qv, "float64")
    rc = c[ref]; e50, e200 = d.ema(rc, 50), d.ema(rc, 200); slope = np.full(T, np.nan); slope[24:] = e50[24:] - e50[:-24]
    with np.errstate(invalid="ignore"):
        trend = np.where(~np.isfinite(e200) | ~np.isfinite(slope), np.nan, np.where((rc > e200) & (slope > 0), 1, np.where((rc < e200) & (slope < 0), -1, 0)))
    bars = d.Bars(t, rc, ref_h, ref_l, rc); vr = d.VolatilityRegime().run(bars)
    vol = vr.detections[0].levels["series"] if vr.status == d.OK else np.full(T, np.nan)
    day = pd.DataFrame(np.nan_to_num(qv).T).rolling(24, min_periods=24).sum().to_numpy().T
    liquid = day >= min_volume
    def med(w):
        r = np.full(c.shape, np.nan); r[:, w:] = c[:, w:] / c[:, :-w] - 1; r[~liquid] = np.nan; n = np.isfinite(r).sum(0)
        with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); m = np.nanmedian(r, 0)
        m[n < rules["min_coins"]] = np.nan; return m
    m24, m72 = med(24), med(72)
    above = pd.DataFrame(c.T).ewm(span=50, adjust=False, ignore_na=True).mean().to_numpy().T
    with np.errstate(invalid="ignore"):
        up = (c > above) & liquid & np.isfinite(c); n_liq = (liquid & np.isfinite(c)).sum(0)
        breadth = np.where(n_liq >= rules["min_coins"], up.sum(0) / np.maximum(n_liq, 1), np.nan)
    total = np.where(liquid, day, 0).sum(0); base = pd.Series(total).rolling(24 * rules["liquidity_days"], min_periods=24 * 7).median().to_numpy()
    with np.errstate(invalid="ignore"):
        crash = m24 <= rules["crash"]; since = np.full(T, 10 ** 9); last = -10 ** 9
        for i in range(T):
            if crash[i]: last = i
            since[i] = i - last
        recovery = ~crash & (since <= rules["recovery_hours"]) & (m24 > 0)
        momentum = (breadth >= rules["breadth"]) & (m72 >= rules["momentum_72h"])
        liquidity = total < rules["liquidity_ratio"] * base
    primary = np.full(T, PRIMARY.index("UNAVAILABLE"))
    for i in range(T):
        if crash[i]: primary[i] = 0
        elif recovery[i]: primary[i] = 1
        elif liquidity[i]: primary[i] = 2
        elif momentum[i]: primary[i] = 3
        elif np.isfinite(trend[i]): primary[i] = {1: 4, -1: 5, 0: 6}[int(trend[i])]
    return dict(regime=primary.astype(float), regime_trend=trend, regime_vol=vol, regime_crash=crash.astype(float), regime_recovery=recovery.astype(float),
                regime_momentum=momentum.astype(float), regime_liquidity=liquidity.astype(float), regime_median24=m24, regime_breadth=breadth)


def describe(e, i):
    """The regime record of one bar from the arrays (as sliced into a Series)."""
    p = e["regime"][i]
    if not np.isfinite(p): return dict(primary="UNAVAILABLE", labels=[])
    labels = []
    tr = e["regime_trend"][i]
    if np.isfinite(tr): labels.append({1: "BULL_TREND", -1: "BEAR_TREND", 0: "SIDEWAYS"}[int(tr)])
    v = e["regime_vol"][i]
    if np.isfinite(v) and v != 1: labels.append("HIGH_VOLATILITY" if v == 2 else "LOW_VOLATILITY")
    for k, name in (("regime_crash", "CRASH"), ("regime_recovery", "RECOVERY"), ("regime_momentum", "MOMENTUM_EXPANSION"), ("regime_liquidity", "LIQUIDITY_CONTRACTION")):
        if e[k][i] == 1: labels.append(name)
    m = e["regime_median24"][i]; b = e["regime_breadth"][i]
    return dict(primary=PRIMARY[int(p)], labels=labels, technique_ids=sorted(TECHNIQUES.values()),
                median_move_24h=round(float(m), 5) if np.isfinite(m) else None, breadth_above_ema50=round(float(b), 4) if np.isfinite(b) else None)


def changes(t, regime):
    """[(timestamp ms of the close, from, to)] whenever the primary regime changes."""
    out = []
    for i in range(1, len(regime)):
        if regime[i] != regime[i - 1]: out.append((int(t[i]) + 3600000, PRIMARY[int(regime[i - 1])], PRIMARY[int(regime[i])]))
    return out
