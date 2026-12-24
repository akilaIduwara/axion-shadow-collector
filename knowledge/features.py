"""Feature catalog and extraction interface for later machine learning (no model is trained in Phase 2). Each feature value at bar i uses bars 0..i only."""
import numpy as np
from . import detectors as d

CATALOG = [
    # id, source technique, lookback (bars), needs volume, leakage risk, function(bars, i-th value array)
    dict(feature_id="F-RSI14", source="IND-007", lookback=15, volume=False, leakage="low: Wilder RSI of closes up to the bar"),
    dict(feature_id="F-ATR14-PCT", source="IND-012", lookback=15, volume=False, leakage="low"),
    dict(feature_id="F-EMA20-DIST", source="IND-002", lookback=20, volume=False, leakage="low: distance of the close from EMA20 in ATRs"),
    dict(feature_id="F-RVOL20", source="IND-035", lookback=21, volume=True, leakage="low"),
    dict(feature_id="F-VWAP24-DIST", source="IND-005", lookback=24, volume=True, leakage="low"),
    dict(feature_id="F-VOLREGIME", source="IND-037", lookback=200, volume=False, leakage="low: rank against the past only"),
    dict(feature_id="F-BARS-SINCE-BOS-UP", source="SMC-008", lookback=21, volume=False, leakage="medium: uses swings confirmed k bars late; checked by test"),
    dict(feature_id="F-BARS-SINCE-BOS-DN", source="SMC-008", lookback=21, volume=False, leakage="medium"),
    dict(feature_id="F-BARS-SINCE-CHOCH", source="SMC-009", lookback=21, volume=False, leakage="medium"),
    dict(feature_id="F-BARS-SINCE-SWEEP-BULL", source="SMC-025", lookback=8, volume=False, leakage="medium"),
    dict(feature_id="F-FVG-BULL-COUNT24", source="SMC-016", lookback=24, volume=False, leakage="low"),
    dict(feature_id="F-DISPLACEMENT", source="SMC-029", lookback=16, volume=False, leakage="low: body against the ATR of the bars before"),
    dict(feature_id="F-STRUCTURE", source="SMC-001", lookback=7, volume=False, leakage="medium: +1 after HH and HL, -1 after LH and LL, known k bars late"),
]
for f in CATALOG:
    f.update(version="1.0.0", timestamp="value known at the close of the bar", missing="NaN; never filled forward across missing bars", quality="Bars.quality must be OK",
             markets=["Spot", "Futures", "Alpha"])


def _since(n, events, side=None):
    out, last = np.full(n, np.nan), None
    marks = {}
    for e in events:
        if side is None or e.direction == side: marks.setdefault(e.at, True)
    for i in range(n):
        if i in marks: last = i
        out[i] = np.nan if last is None else i - last
    return out


def extract(bars, ids=None):
    """{feature_id: array aligned with bars}; a feature whose data is missing is all NaN with the reason in '_status'."""
    ids = ids or [f["feature_id"] for f in CATALOG]; n = len(bars); out, status = {}, {}
    state, note = bars.quality()
    if state != d.OK: return {i: np.full(n, np.nan) for i in ids} | {"_status": {i: note for i in ids}}
    a = d.atr(bars); has_v = bars.v is not None and np.isfinite(bars.v).any()
    rep = lambda cls: cls().run(bars)
    for fid in ids:
        f = next(x for x in CATALOG if x["feature_id"] == fid)
        if f["volume"] and not has_v: out[fid] = np.full(n, np.nan); status[fid] = d.UNAVAILABLE; continue
        if fid == "F-RSI14": x = d.rsi(bars.c)
        elif fid == "F-ATR14-PCT": x = 100 * a / bars.c
        elif fid == "F-EMA20-DIST": x = (bars.c - d.ema(bars.c, 20)) / a
        elif fid == "F-RVOL20": r = rep(d.RelativeVolume); x = r.detections[0].levels["series"] if r.status == d.OK else np.full(n, np.nan)
        elif fid == "F-VWAP24-DIST": r = rep(d.VWAP); x = (bars.c - r.detections[0].levels["series"]) / a if r.status == d.OK else np.full(n, np.nan)
        elif fid == "F-VOLREGIME": r = rep(d.VolatilityRegime); x = r.detections[0].levels["series"] if r.status == d.OK else np.full(n, np.nan)
        elif fid in ("F-BARS-SINCE-BOS-UP", "F-BARS-SINCE-BOS-DN"): r = rep(d.BreakOfStructure); x = _since(n, r.detections, "bullish" if fid.endswith("UP") else "bearish")
        elif fid == "F-BARS-SINCE-CHOCH": x = _since(n, rep(d.ChangeOfCharacter).detections)
        elif fid == "F-BARS-SINCE-SWEEP-BULL": x = _since(n, rep(d.LiquiditySweep).detections, "bullish")
        elif fid == "F-FVG-BULL-COUNT24":
            hits = np.zeros(n)
            for e in rep(d.FairValueGap).detections:
                if e.direction == "bullish": hits[e.at] += 1
            x = np.convolve(hits, np.ones(24))[:n]
        elif fid == "F-DISPLACEMENT": prev = np.r_[np.nan, a[:-1]]; x = (bars.c - bars.o) / prev
        elif fid == "F-STRUCTURE":
            x = np.full(n, np.nan); cur = {}; val = np.nan
            evs = sorted(rep(d.Structure).detections, key=lambda e: e.at); j = 0
            for i in range(n):
                while j < len(evs) and evs[j].at <= i: cur[evs[j].result[1]] = evs[j].result; j += 1
                hs, ls = cur.get("H"), cur.get("L")
                val = 1. if (hs, ls) == ("HH", "HL") else -1. if (hs, ls) == ("LH", "LL") else (0. if cur else np.nan)
                x[i] = val
        else: raise KeyError(fid)
        out[fid] = np.asarray(x, dtype="float64"); status[fid] = d.OK
    out["_status"] = status
    return out
