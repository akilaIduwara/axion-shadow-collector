"""Detector interface and the foundation detectors of Phase 2 (25 December 2026). Research only: nothing here writes to the phone.

Input: `Bars`, closed candles oldest first (t = open time in ms, o, h, l, c, v; v may be missing). Every detector answers for bar i using bars 0..i only.
A swing point needs K bars on its right side, so it is reported at the bar that confirms it (`at`), never at the bar where it happened (`bar`).
Unit tests prove the mechanics, not that a detector earns money: statistical validation is separate (research/all_methods.py rejected all of them as signals
on their own, 2020-2026)."""
from dataclasses import dataclass, field, asdict
import numpy as np

VERSION = "1.0.0"
OK, INSUFFICIENT, UNAVAILABLE, BAD = "OK", "INSUFFICIENT_DATA", "UNAVAILABLE", "BAD_DATA"


@dataclass
class Bars:
    t: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray = None
    market: str = "Spot"
    timeframe: str = "1h"

    def __post_init__(self):
        for k in ("t", "o", "h", "l", "c"): setattr(self, k, np.asarray(getattr(self, k), dtype="float64"))
        if self.v is not None: self.v = np.asarray(self.v, dtype="float64")

    def __len__(self): return len(self.c)

    def upto(self, i):
        """The bars that existed when bar i closed."""
        cut = slice(0, i + 1)
        return Bars(self.t[cut], self.o[cut], self.h[cut], self.l[cut], self.c[cut], None if self.v is None else self.v[cut], self.market, self.timeframe)

    def quality(self):
        """BAD_DATA when the bars contradict themselves: lengths, order of time, impossible candles. Missing values (NaN) are allowed and handled."""
        n = len(self.c)
        if any(len(x) != n for x in (self.t, self.o, self.h, self.l)) or (self.v is not None and len(self.v) != n): return BAD, "arrays of different length"
        if n > 1 and not np.all(np.diff(self.t) > 0): return BAD, "times not strictly increasing"
        x = np.vstack([self.o, self.h, self.l, self.c]); fin = np.isfinite(x).all(0)
        if np.isinf(x).any(): return BAD, "infinite price"
        if (x[:, fin] <= 0).any(): return BAD, "price not positive"
        if (self.l[fin] > np.minimum(self.o, self.c)[fin] + 1e-12).any() or (self.h[fin] < np.maximum(self.o, self.c)[fin] - 1e-12).any(): return BAD, "impossible candle"
        return OK, ""


@dataclass
class Detection:
    technique_id: str
    detector_version: str
    market: str
    timeframe: str
    bar: int                     # where it happened
    at: int                      # the first bar at whose close it was known
    timestamp: float             # open time of bar `at`
    result: str                  # e.g. "bullish BOS", "swing high"
    direction: str = None        # "bullish", "bearish" or None
    levels: dict = field(default_factory=dict)
    confirmation: list = field(default_factory=list)
    invalidation: list = field(default_factory=list)
    data_quality: str = OK

    def as_dict(self): return asdict(self)


@dataclass
class Report:
    """What a detector returns: a status and, when OK, the detections."""
    technique_id: str
    status: str
    detections: list = field(default_factory=list)
    note: str = ""


class Detector:
    technique_id = ""
    needs_volume = False
    params = {}

    def __init__(self, **params): self.params = dict(type(self).params, **params)

    def minimum(self): return 2

    def run(self, bars):
        state, note = bars.quality()
        if state != OK: return Report(self.technique_id, BAD, note=note)
        if self.needs_volume and (bars.v is None or not np.isfinite(bars.v).any()): return Report(self.technique_id, UNAVAILABLE, note="needs volume")
        if len(bars) < self.minimum(): return Report(self.technique_id, INSUFFICIENT, note=f"needs at least {self.minimum()} bars")
        return Report(self.technique_id, OK, self.detect(bars))

    def detect(self, bars): raise NotImplementedError

    def hit(self, bars, bar, at, result, direction=None, **kw):
        return Detection(self.technique_id, VERSION, bars.market, bars.timeframe, int(bar), int(at), float(bars.t[at]), result, direction, **kw)


# ---------------------------------------------------------------- shared calculations (each value at i uses data up to i)
def ema(x, n):
    out = np.full(len(x), np.nan); k = 2 / (n + 1); e = np.nan
    for i, v in enumerate(x):
        if np.isfinite(v): e = v if not np.isfinite(e) else e + k * (v - e)
        out[i] = e
    return out


def wilder(x, n):
    """Wilder's average, started with a plain mean of the first n values."""
    out = np.full(len(x), np.nan); s, cnt, e = 0., 0, np.nan
    for i, v in enumerate(x):
        if not np.isfinite(v): out[i] = e; continue
        if cnt < n: s += v; cnt += 1; e = s / cnt if cnt == n else np.nan
        else: e += (v - e) / n
        out[i] = e
    return out


def atr(bars, n=14):
    prev = np.r_[np.nan, bars.c[:-1]]; tr = np.nanmax(np.vstack([bars.h - bars.l, np.abs(bars.h - prev), np.abs(bars.l - prev)]), 0)
    return wilder(tr, n)


def rsi(c, n=14):
    d = np.r_[np.nan, np.diff(c)]; up, dn = wilder(np.where(np.isfinite(d), np.maximum(d, 0), np.nan), n), wilder(np.where(np.isfinite(d), np.maximum(-d, 0), np.nan), n)
    with np.errstate(divide="ignore", invalid="ignore"): return np.where(up + dn > 0, 100 * up / (up + dn), 50.)


def swings(bars, k):
    """Confirmed swing points: [(kind, bar, at, price)], kind 'high'/'low'. A high is strictly above the k bars on each side; known at bar+k."""
    out, h, l = [], bars.h, bars.l
    for j in range(k, len(bars) - k):
        win = slice(j - k, j + k + 1)
        if not (np.isfinite(h[win]).all() and np.isfinite(l[win]).all()): continue
        if h[j] == h[win].max() and (h[win] == h[j]).sum() == 1: out.append(("high", j, j + k, h[j]))
        if l[j] == l[win].min() and (l[win] == l[j]).sum() == 1: out.append(("low", j, j + k, l[j]))
    return sorted(out, key=lambda s: (s[2], s[1]))


# ---------------------------------------------------------------- the foundation detectors
class SwingPoints(Detector):
    """SMC-36 operational definition: a bar whose high (low) is the single highest (lowest) of the k bars before and after it."""
    technique_id, params = "SMC-036", dict(k=3)
    def minimum(self): return 2 * self.params["k"] + 1
    def detect(self, bars):
        return [self.hit(bars, b, at, "swing " + kind, None, levels={"price": p}) for kind, b, at, p in swings(bars, self.params["k"])]


class Structure(Detector):
    """HH/HL/LH/LL: each confirmed swing compared with the previous confirmed swing of the same kind."""
    technique_id, params = "SMC-001", dict(k=3)
    def minimum(self): return 2 * self.params["k"] + 1
    def detect(self, bars):
        last, out = {}, []
        for kind, b, at, p in swings(bars, self.params["k"]):
            if kind in last:
                prev = last[kind]; up = p > prev
                label = ("HH" if up else "LH") if kind == "high" else ("HL" if up else "LL")
                out.append(self.hit(bars, b, at, label, "bullish" if up else "bearish", levels={"price": p, "previous": prev}))
            last[kind] = p
        return out


class BreakOfStructure(Detector):
    """BOS: a close beyond the last CONFIRMED swing level (confirmed before this bar), in the direction of the trend of the last two swings.
    CHoCH: the same close against that trend. MSS: a CHoCH whose candle body is larger than `mult` x ATR (displacement)."""
    technique_id, params = "SMC-008", dict(k=3, mult=1.3, kind="BOS")
    def minimum(self): return 2 * self.params["k"] + 15
    def detect(self, bars):
        k, out = self.params["k"], []; sw = swings(bars, k); a = atr(bars); hi = lo = None; highs, lows = [], []; used = set(); s = 0
        for i in range(len(bars)):
            while s < len(sw) and sw[s][2] < i:              # only swings confirmed before bar i
                kind, b, at, p = sw[s]; s += 1
                (highs if kind == "high" else lows).append(p)
                if kind == "high": hi = (b, p)
                else: lo = (b, p)
            if not np.isfinite(bars.c[i]): continue
            trend = None
            if len(highs) >= 2 and len(lows) >= 2:
                trend = "up" if highs[-1] > highs[-2] and lows[-1] > lows[-2] else "down" if highs[-1] < highs[-2] and lows[-1] < lows[-2] else None
            for level, side in ((hi, "bullish"), (lo, "bearish")):
                if level is None or (level[0], side) in used: continue
                crossed = bars.c[i] > level[1] if side == "bullish" else bars.c[i] < level[1]
                if not crossed: continue
                used.add((level[0], side)); along = (trend == "up") == (side == "bullish") if trend else None
                body = abs(bars.c[i] - bars.o[i]); disp = np.isfinite(a[i]) and body > self.params["mult"] * a[i]
                kind = "BOS" if along else "CHoCH" if along is False else "break"
                if self.params["kind"] == "MSS" and not (kind == "CHoCH" and disp): continue
                if self.params["kind"] in ("BOS", "CHoCH") and kind != self.params["kind"]: continue
                out.append(self.hit(bars, i, i, f"{side} {self.params['kind']}", side, levels={"broken": level[1], "swing_bar": level[0]},
                                    confirmation=["close beyond a confirmed swing"] + (["displacement candle"] if disp else []),
                                    invalidation=[f"close back {'below' if side == 'bullish' else 'above'} {level[1]:.8g}"]))
        return out


class ChangeOfCharacter(BreakOfStructure):
    technique_id, params = "SMC-009", dict(k=3, mult=1.3, kind="CHoCH")


class MarketStructureShift(BreakOfStructure):
    technique_id, params = "SMC-010", dict(k=3, mult=1.3, kind="MSS")


class FairValueGap(Detector):
    """Three-candle gap: low of bar i above the high of bar i-2 (bullish), or high of bar i below the low of bar i-2 (bearish). Known at the close of i."""
    technique_id, params = "SMC-016", dict(min_atr=0.)
    def minimum(self): return 3
    def detect(self, bars):
        out = []; a = atr(bars)
        for i in range(2, len(bars)):
            gap_up, gap_dn = bars.l[i] - bars.h[i - 2], bars.l[i - 2] - bars.h[i]
            for size, side, top, bot in ((gap_up, "bullish", bars.l[i], bars.h[i - 2]), (gap_dn, "bearish", bars.l[i - 2], bars.h[i])):
                if np.isfinite(size) and size > 0 and (not self.params["min_atr"] or (np.isfinite(a[i]) and size >= self.params["min_atr"] * a[i])):
                    out.append(self.hit(bars, i - 1, i, f"{side} FVG", side, levels={"top": top, "bottom": bot, "middle": (top + bot) / 2}, invalidation=["price fills the whole gap"]))
        return out


class EqualHighsLows(Detector):
    """Two consecutive confirmed swing highs (lows) within `tol` x ATR of each other."""
    technique_id, params = "SMC-023", dict(k=3, tol=.25)
    def minimum(self): return 2 * self.params["k"] + 15
    def detect(self, bars):
        a = atr(bars); last, out = {}, []
        for kind, b, at, p in swings(bars, self.params["k"]):
            if kind in last and np.isfinite(a[at]) and abs(p - last[kind][1]) <= self.params["tol"] * a[at]:
                out.append(self.hit(bars, b, at, "equal " + ("highs" if kind == "high" else "lows"), None, levels={"first": last[kind][1], "second": p}))
            last[kind] = (b, p)
        return out


class LiquiditySweep(Detector):
    """A bar trades beyond the last confirmed swing level and closes back inside: low below the swing low and close above it (bullish), or the reverse."""
    technique_id, params = "SMC-025", dict(k=3)
    def minimum(self): return 2 * self.params["k"] + 2
    def detect(self, bars):
        sw = swings(bars, self.params["k"]); s = 0; hi = lo = None; used = set(); out = []
        for i in range(len(bars)):
            while s < len(sw) and sw[s][2] < i:
                kind, b, at, p = sw[s]; s += 1
                if kind == "high": hi = (b, p)
                else: lo = (b, p)
            if lo and lo[0] not in used and bars.l[i] < lo[1] < bars.c[i]:
                used.add(lo[0]); out.append(self.hit(bars, i, i, "sell-side sweep", "bullish", levels={"swept": lo[1]}, invalidation=[f"close below {bars.l[i]:.8g}"]))
            if hi and hi[0] not in used and bars.h[i] > hi[1] > bars.c[i]:
                used.add(hi[0]); out.append(self.hit(bars, i, i, "buy-side sweep", "bearish", levels={"swept": hi[1]}, invalidation=[f"close above {bars.h[i]:.8g}"]))
        return out


class Displacement(Detector):
    """A candle body larger than `mult` x ATR of the bars before it."""
    technique_id, params = "SMC-029", dict(mult=1.5, n=14)
    def minimum(self): return self.params["n"] + 2
    def detect(self, bars):
        a = np.r_[np.nan, atr(bars, self.params["n"])[:-1]]; body = bars.c - bars.o; out = []
        for i in np.nonzero(np.isfinite(a) & (np.abs(body) > self.params["mult"] * a))[0]:
            out.append(self.hit(bars, i, i, "displacement", "bullish" if body[i] > 0 else "bearish", levels={"body": abs(body[i]), "atr": a[i]}))
        return out


class _Series(Detector):
    """Indicators: one value per bar, reported as a single detection that carries the whole series (values at i use data up to i)."""
    def series(self, bars): raise NotImplementedError
    def detect(self, bars):
        x = self.series(bars); i = len(bars) - 1
        return [self.hit(bars, i, i, self.technique_id, None, levels={"series": x, "last": float(x[-1]) if np.isfinite(x[-1]) else None})]


class ATR(_Series):
    technique_id, params = "IND-012", dict(n=14)
    def minimum(self): return self.params["n"] + 1
    def series(self, bars): return atr(bars, self.params["n"])


class RSI(_Series):
    technique_id, params = "IND-007", dict(n=14)
    def minimum(self): return self.params["n"] + 1
    def series(self, bars): return rsi(bars.c, self.params["n"])


class EMA(_Series):
    technique_id, params = "IND-002", dict(n=20)
    def series(self, bars): return ema(bars.c, self.params["n"])


class VWAP(_Series):
    """Rolling VWAP of the last n bars from the typical price; UNAVAILABLE without volume."""
    technique_id, needs_volume, params = "IND-005", True, dict(n=24)
    def minimum(self): return self.params["n"]
    def series(self, bars):
        tp = (bars.h + bars.l + bars.c) / 3; v = np.where(np.isfinite(bars.v), bars.v, 0.); out = np.full(len(bars), np.nan); n = self.params["n"]
        pv, vv = np.cumsum(np.nan_to_num(tp) * v), np.cumsum(v)
        for i in range(n - 1, len(bars)):
            a, b = (pv[i] - (pv[i - n] if i >= n else 0)), (vv[i] - (vv[i - n] if i >= n else 0))
            out[i] = a / b if b > 0 else np.nan
        return out


class RelativeVolume(_Series):
    """Volume of the bar divided by the mean volume of the n bars before it."""
    technique_id, needs_volume, params = "IND-035", True, dict(n=20)
    def minimum(self): return self.params["n"] + 1
    def series(self, bars):
        v = bars.v; out = np.full(len(v), np.nan); n = self.params["n"]
        for i in range(n, len(v)):
            base = v[i - n:i]; base = base[np.isfinite(base)]
            if len(base) >= n // 2 and base.mean() > 0 and np.isfinite(v[i]): out[i] = v[i] / base.mean()
        return out


class VolatilityRegime(_Series):
    """ATR as a share of the price, ranked against its own last `window` values: 0 = low (< 1/3), 1 = normal, 2 = high (> 2/3); NaN before enough history."""
    technique_id, params = "IND-037", dict(n=14, window=200)
    def minimum(self): return self.params["n"] + 2
    def series(self, bars):
        x = atr(bars, self.params["n"]) / bars.c; out = np.full(len(x), np.nan); w = self.params["window"]
        for i in range(len(x)):
            past = x[max(0, i - w + 1):i + 1]; past = past[np.isfinite(past)]
            if len(past) >= max(20, w // 4) and np.isfinite(x[i]): q = (past < x[i]).mean(); out[i] = 0 if q < 1 / 3 else 2 if q > 2 / 3 else 1
        return out


FOUNDATION = (SwingPoints, Structure, BreakOfStructure, ChangeOfCharacter, MarketStructureShift, FairValueGap, EqualHighsLows, LiquiditySweep, Displacement,
              ATR, RSI, EMA, VWAP, RelativeVolume, VolatilityRegime)
