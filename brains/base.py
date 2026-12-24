"""Common research-brain interface (Phase 4). Research only: a brain turns timestamped bars into candidate records; it never sends, orders or approves.

A brain sees a Series: one symbol's bars plus aligned context arrays (market regime, funding, spot price ...). Every array value at bar i uses data
up to the close of bar i only, so scan(series) and scan(series.upto(i)) agree on bar i (tested). Records follow SCHEMA, carry stable ids and never
contain a probability or confidence number: nothing here is validated."""
import hashlib, json
from dataclasses import dataclass, field
import numpy as np
from knowledge import detectors as d, registry as kreg

VERSION = "4.0.0"
MARKETS = ("Spot", "Futures", "Alpha")
TIMEFRAMES = {"1h": 3600000, "4h": 14400000}
DIRECTIONS = ("long", "short", "avoid", "watch", "none")
STATES = ("RESEARCH_CANDIDATE", "INSUFFICIENT_DATA", "INVALID_DATA", "BLOCKED", "REJECTED", "SHADOW_ELIGIBLE")
SEVERITY = ("info", "high", "block")
SCHEMA = dict(candidate_id=str, market_type=str, symbol=str, direction=str, strategy_id=str, timestamp=int, timeframe=str, market_regime=dict,
              technique_ids=list, feature_snapshot=dict, confirmation_evidence=list, invalidation_evidence=list, data_quality=dict, risk_flags=list,
              research_status=str, model_version=str, configuration_version=str, explanation=str)
FORBIDDEN = ("probability", "confidence", "win_rate", "expected_return", "accuracy")      # numbers nobody has measured

# Techniques this package actually computes. Foundation detectors (TESTED in Phase 2) and Phase 4 brain code (tested by tests/test_brains.py).
# The knowledge registry's statuses are NOT changed by this list: it only says which ids a candidate may cite.
FOUNDATION = {cls.technique_id: f"knowledge.detectors.{cls.__name__}" for cls in d.FOUNDATION}
BRAIN_CODE = {
    "MKT-011": "brains.regime market-wide crash context (the Spot research rule is not part of this collector)",
    "QNT-009": "brains.common trend (EMA50 above EMA200, close above EMA50)", "QNT-001": "brains.common momentum (72 h return)",
    "QNT-003": "brains.common mean reversion (RSI and distance below VWAP)", "PA-008": "brains.common pullback to EMA20 in an uptrend",
    "PA-005": "brains.common breakout of the 24-bar high/low", "PA-006": "brains.common retest of a broken swing level",
    "SMC-011": "brains.common bullish order block (last down candle before a displacement that broke structure)",
    "SMC-012": "brains.common bearish order block", "ICT-028": "brains.common first return into a fair value gap",
    "IND-034": "Spot research brain (not part of this collector)", "VOF-001": "brains.common volume spike (relative volume)",
    "SMC-035": "brains.common multi-timeframe structure (completed 4 h bars)", "VOF-002": "Alpha research brain (not part of this collector)",
    "DER-003": "brains.futures funding rate (last settled rate)", "DER-004": "brains.futures funding extremes",
    "DER-005": "brains.futures perpetual basis against Spot (last prices)", "DER-015": "brains.futures Spot/Futures 24 h divergence",
    "DER-017": "brains.futures liquidation distance (assumed margin rate)", "DER-018": "brains.futures contract liquidity (24 h quote volume)",
    "DER-022": "brains.futures leverage risk", "DER-023": "brains.futures funding cost over the holding horizon",
    "NFM-001": "Alpha research brain (not part of this collector)",
    "MKT-001": "brains.regime BTC trend", "MKT-009": "brains.regime volatility regime", "MKT-014": "brains.regime liquidity contraction",
    "MKT-012": "brains.regime momentum expansion",
}
IMPLEMENTED = {**FOUNDATION, **BRAIN_CODE}
_REG = None


def registry():
    global _REG
    if _REG is None: _REG = {t["technique_id"]: t for t in kreg.build()}
    return _REG


def stable_hash(obj, n=16):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_plain).encode()).hexdigest()[:n]


def _plain(x):
    if isinstance(x, (np.floating, np.integer)): return x.item()
    if isinstance(x, np.ndarray): return x.tolist()
    raise TypeError(type(x))


def num(x, digits=6):
    """A JSON number, or None when missing (never filled)."""
    x = float(x)
    return round(x, digits) if np.isfinite(x) else None


@dataclass
class Series:
    """One symbol in one market: bars plus context arrays aligned with them (all causal)."""
    symbol: str
    market: str
    bars: d.Bars
    extra: dict = field(default_factory=dict)        # name -> array aligned with bars
    static: dict = field(default_factory=dict)       # facts that do not change with time (listing time, contract type ...)
    unavailable: dict = field(default_factory=dict)  # data item -> reason

    def upto(self, i):
        return Series(self.symbol, self.market, self.bars.upto(i), {k: v[:i + 1] for k, v in self.extra.items()}, self.static, self.unavailable)


class Context:
    """Shared causal calculations for one series, computed once and reused by every family."""
    def __init__(self, s):
        b = self.b = s.bars; n = self.n = len(b); self.s = s
        self.c, self.o, self.h, self.l = b.c, b.o, b.h, b.l
        self.v = b.v if b.v is not None else np.full(n, np.nan)
        self.atr = d.atr(b); self.rsi = d.rsi(b.c); self.ema20, self.ema50, self.ema200 = d.ema(b.c, 20), d.ema(b.c, 50), d.ema(b.c, 200)
        rep = lambda cls: cls().run(b)
        def series(cls):
            r = rep(cls); return r.detections[0].levels["series"] if r.status == d.OK else np.full(n, np.nan)
        self.vwap, self.rvol, self.volreg = series(d.VWAP), series(d.RelativeVolume), series(d.VolatilityRegime)
        self.bos, self.choch, self.sweep, self.fvg, self.disp = (rep(c).detections for c in (d.BreakOfStructure, d.ChangeOfCharacter, d.LiquiditySweep, d.FairValueGap, d.Displacement))
        self.swing = d.swings(b, 3)
        self.last_low, self.last_high = self._last_swing("low"), self._last_swing("high")
        self.qv24 = _rolling_sum(self.v, 24); self._memo = {}; self.levels = {}       # levels[(strategy_id, bar)] = [(technique, detail, price)]

    def memo(self, key, fn):
        if key not in self._memo: self._memo[key] = fn()
        return self._memo[key]

    def seen(self, events_name, side, k):
        """Cached: an event of this side became known in the last k bars."""
        return self.memo((events_name, side, k), lambda: self.recent(self.at_bars(getattr(self, events_name), side), k))

    def _last_swing(self, kind):
        out = np.full(self.n, np.nan)
        for k, bar, at, p in self.swing:
            if k == kind and at < self.n: out[at:] = p
        return out

    def at_bars(self, events, side=None, result=None):
        """Boolean array: True at the bar each event became known."""
        x = np.zeros(self.n, bool)
        for e in events:
            if (side is None or e.direction == side) and (result is None or result in e.result): x[e.at] = True
        return x

    def recent(self, flags, k):
        """True when a flag was raised in the last k bars (this one included)."""
        cs = np.cumsum(np.r_[0, flags.astype(int)]); i = np.arange(self.n); return cs[i + 1] - cs[np.maximum(0, i + 1 - k)] > 0

    def ret(self, k):
        def calc():
            r = np.full(self.n, np.nan); r[k:] = self.c[k:] / self.c[:-k] - 1; return r
        return self.memo(("ret", k), calc)


def _rolling_sum(x, k):
    x = np.where(np.isfinite(x), x, 0.); cs = np.cumsum(np.r_[0, x]); i = np.arange(len(x)); out = cs[i + 1] - cs[np.maximum(0, i + 1 - k)]
    out[: k - 1] = np.nan; return out


def onset(cond):
    """A setup is reported once, on the bar it appears (not on every following bar while it lasts)."""
    cond = np.asarray(cond, bool); return cond & ~np.r_[False, cond[:-1]]


def evidence(ctx, tid, i, detail, value=None):
    return dict(technique_id=tid, known_at=int(ctx.b.t[i]), detail=detail, value=num(value) if value is not None else None)


class Brain:
    """Subclasses set market, FAMILIES and DEFAULTS and implement families(ctx) -> {strategy_id: (direction, trigger bool array)}."""
    market = None
    FAMILIES = {}           # strategy_id -> dict(techniques=[...], needs=[data items], direction=...)
    DEFAULTS = dict(timeframe="1h", min_history=250, max_age_hours=2, min_quote_volume_24h=2e6, shadow_min_confirmations=2)

    def __init__(self, **config):
        self.config = {**Brain.DEFAULTS, **type(self).DEFAULTS, **config}
        self.configuration_version = stable_hash(dict(market=self.market, version=VERSION, config=self.config), 12)
        for sid, fam in self.FAMILIES.items():
            for tid in fam["techniques"]:
                if tid not in registry(): raise ValueError(f"{sid}: {tid} is not in the knowledge registry")

    # ---- to be provided by each brain
    def eligible(self, s): return True, ""
    def families(self, ctx): raise NotImplementedError
    def invalidation(self, ctx, sid, direction, i): raise NotImplementedError
    def risk(self, ctx, sid, direction, i): return []
    def features(self, ctx, i): return {}

    # ---- shared
    def gate(self, s, as_of=None):
        """Gates 1-6 for the whole series: (state or None, reason)."""
        if s.market != self.market or s.market not in MARKETS: return "INVALID_DATA", f"market {s.market} is not {self.market}"
        if not isinstance(s.symbol, str) or not s.symbol or not s.symbol.isascii() or not s.symbol.replace("_", "").isalnum(): return "INVALID_DATA", "invalid symbol"
        ok, why = self.eligible(s)
        if not ok: return "INVALID_DATA", why
        if s.bars.timeframe != self.config["timeframe"] or s.bars.timeframe not in TIMEFRAMES: return "INVALID_DATA", f"timeframe {s.bars.timeframe} not supported"
        state, note = s.bars.quality()
        if state != d.OK: return "INVALID_DATA", note
        if len(s.bars) < self.config["min_history"]: return "INSUFFICIENT_DATA", f"{len(s.bars)} bars, {self.config['min_history']} needed"
        if as_of is not None:
            close = s.bars.t[-1] + TIMEFRAMES[s.bars.timeframe]
            if as_of - close > self.config["max_age_hours"] * 3600000: return "INVALID_DATA", f"stale: last bar closed {(as_of - close) / 3.6e6:.1f} h before {as_of}"
            if close > as_of: return "INVALID_DATA", "bar not closed yet at as_of"
        return None, ""

    def scan(self, s, as_of=None):
        """All candidates of a series (historical replay), each made only from data up to its own bar."""
        state, why = self.gate(s, as_of)
        if state: return [self._status_record(s, state, why)]
        ctx = Context(s); out = []
        for sid, (direction, trig) in self.families(ctx).items():
            for i in np.nonzero(onset(trig))[0]:
                if i + 1 >= self.config["min_history"]: out.append(self.make(ctx, sid, direction, int(i)))      # warm-up bars never produce candidates
        for sid, fam in self.FAMILIES.items():
            missing = [x for x in fam.get("needs", []) if x in s.unavailable]
            if missing: out.append(self._status_record(s, "BLOCKED", "; ".join(f"{x}: {s.unavailable[x]}" for x in missing), sid, fam))
        return sorted(out, key=lambda r: (r["timestamp"], r["strategy_id"], r["direction"]))

    def at(self, s, i, as_of=None):
        """The candidates a live scan would have produced at the close of bar i."""
        t = s.bars.t[i]; return [r for r in self.scan(s.upto(i), as_of) if r["timestamp"] == int(t) + TIMEFRAMES[s.bars.timeframe] or r["research_status"] in ("INVALID_DATA", "INSUFFICIENT_DATA")]

    def make(self, ctx, sid, direction, i):
        fam = self.FAMILIES[sid]; s = ctx.s; tf = TIMEFRAMES[s.bars.timeframe]; ts = int(s.bars.t[i]) + tf
        trig, conf = self.confirmations(ctx, sid, direction, i)
        inval = self.invalidation(ctx, sid, direction, i); flags = self.risk(ctx, sid, direction, i)
        regime = self.regime(ctx, i); feats = self.snapshot(ctx, i)
        tids = sorted({e["technique_id"] for e in trig + conf + inval} | set(fam["techniques"]))
        quality = dict(bars_status=d.OK, history_bars=int(i + 1), price_ok=bool(np.isfinite([ctx.o[i], ctx.h[i], ctx.l[i], ctx.c[i]]).all() and ctx.c[i] > 0),
                       volume_ok=bool(np.isfinite(ctx.v[i]) and ctx.v[i] >= 0), unavailable=dict(s.unavailable), missing_features=sorted(k for k, v in feats.items() if v is None))
        state, why = self.decide(ctx, sid, i, ts, tids, trig, conf, inval, flags, quality)
        rec = dict(market_type=s.market, symbol=s.symbol, direction=direction, strategy_id=sid, timestamp=ts, timeframe=s.bars.timeframe, market_regime=regime,
                   technique_ids=tids, feature_snapshot=feats, confirmation_evidence=trig + conf, invalidation_evidence=inval, data_quality=quality | dict(gate_note=why),
                   risk_flags=flags, research_status=state, model_version=VERSION, configuration_version=self.configuration_version)
        rec["explanation"] = self.explain(rec, trig, conf, inval, flags)
        rec["candidate_id"] = candidate_id(rec)
        return {k: rec[k] for k in SCHEMA}

    def decide(self, ctx, sid, i, ts, tids, trig, conf, inval, flags, quality):
        """Gates 7-10 and the research state. SHADOW_ELIGIBLE = may be tracked on paper; it is NOT validated and NOT a signal."""
        reg = registry()
        for t in tids:
            if t not in reg: return "INVALID_DATA", f"unknown technique {t}"
            if reg[t]["implementation_status"] == "BLOCKED": return "BLOCKED", f"{t} needs data that is not available"
            if t not in IMPLEMENTED: return "BLOCKED", f"{t} has no implementation here"
        if not (quality["price_ok"] and quality["volume_ok"]): return "INVALID_DATA", "price or volume missing at the bar"
        if not inval or not all(x.get("level") is not None for x in inval): return "REJECTED", "no invalidation level"
        if any(e["known_at"] > ts - TIMEFRAMES[ctx.s.bars.timeframe] for e in trig + conf + inval): return "INVALID_DATA", "evidence from after the bar (look-ahead)"
        if any(f["severity"] == "block" for f in flags): return "REJECTED", "; ".join(f["flag"] for f in flags if f["severity"] == "block")
        tested = {e["technique_id"] for e in conf if reg[e["technique_id"]]["implementation_status"] == "TESTED"}
        if len(tested) >= self.config["shadow_min_confirmations"] and not any(f["severity"] == "high" for f in flags): return "SHADOW_ELIGIBLE", f"{len(tested)} confirmations from tested detectors"
        return "RESEARCH_CANDIDATE", f"{len(tested)} confirmations from tested detectors"

    def confirmations(self, ctx, sid, direction, i):
        """(trigger evidence, independent confirmations). Confirmations come only from tested foundation detectors."""
        fam = self.FAMILIES[sid]; trig = [evidence(ctx, t, i, f"{sid} trigger") for t in fam["techniques"]]
        up = direction in ("long", "watch"); conf = []
        if direction in ("long", "short"):
            if np.isfinite(ctx.ema50[i]) and (ctx.c[i] > ctx.ema50[i]) == up: conf.append(evidence(ctx, "IND-002", i, f"close {'above' if up else 'below'} EMA50", ctx.ema50[i]))
            if np.isfinite(ctx.vwap[i]) and (ctx.c[i] > ctx.vwap[i]) == up: conf.append(evidence(ctx, "IND-005", i, f"close {'above' if up else 'below'} VWAP24", ctx.vwap[i]))
            if np.isfinite(ctx.rvol[i]) and ctx.rvol[i] >= 1.5: conf.append(evidence(ctx, "IND-035", i, "relative volume >= 1.5", ctx.rvol[i]))
            side = "bullish" if up else "bearish"
            if ctx.seen("bos", side, 12)[i]: conf.append(evidence(ctx, "SMC-008", i, f"{side} BOS in the last 12 bars"))
            if ctx.seen("sweep", side, 12)[i]: conf.append(evidence(ctx, "SMC-025", i, f"{side} liquidity sweep in the last 12 bars"))
            if ctx.seen("disp", side, 6)[i]: conf.append(evidence(ctx, "SMC-029", i, f"{side} displacement in the last 6 bars"))
            r = ctx.rsi[i]
            if np.isfinite(r) and ((up and 40 <= r <= 70) or (not up and 30 <= r <= 60)): conf.append(evidence(ctx, "IND-007", i, "RSI not stretched", r))
        conf = [e for e in conf if e["technique_id"] not in {x["technique_id"] for x in trig}]
        return trig, conf

    def regime(self, ctx, i):
        e = ctx.s.extra
        if "regime" not in e: return dict(primary="UNAVAILABLE", labels=[], note="no market context")
        from . import regime as rg
        return rg.describe(e, i)

    def snapshot(self, ctx, i):
        base = dict(close=num(ctx.c[i], 10), atr14_pct=num(100 * ctx.atr[i] / ctx.c[i], 4), rsi14=num(ctx.rsi[i], 3),
                    ema20_dist_atr=num((ctx.c[i] - ctx.ema20[i]) / ctx.atr[i], 4), ema50_dist_atr=num((ctx.c[i] - ctx.ema50[i]) / ctx.atr[i], 4),
                    ema200_dist_atr=num((ctx.c[i] - ctx.ema200[i]) / ctx.atr[i], 4), vwap24_dist_atr=num((ctx.c[i] - ctx.vwap[i]) / ctx.atr[i], 4),
                    rvol20=num(ctx.rvol[i], 4), vol_regime=num(ctx.volreg[i], 0), quote_volume_24h=num(ctx.qv24[i], 0),
                    ret_24h=num(ctx.ret(24)[i], 5) if i >= 24 else None, ret_72h=num(ctx.ret(72)[i], 5) if i >= 72 else None)
        return base | self.features(ctx, i)

    def explain(self, rec, trig, conf, inval, flags):
        lv = ", ".join(f"{x['detail']} ({x['level']:.6g})" for x in inval if x.get("level") is not None) or "none"
        return (f"{rec['market_type']} {rec['symbol']} {rec['direction']} research candidate from {rec['strategy_id']} at {rec['timestamp']} UTC ms; "
                f"regime {rec['market_regime'].get('primary')}; techniques {', '.join(rec['technique_ids'])}; {len(conf)} confirmations "
                f"({', '.join(e['detail'] for e in conf) or 'none'}); invalidated by {lv}; risk flags: {', '.join(f['flag'] for f in flags) or 'none'}. "
                f"Status {rec['research_status']}: not validated, not a trading signal.")

    def _status_record(self, s, state, why, sid="data_gate", fam=None):
        n = len(s.bars); ts = int(s.bars.t[-1]) + TIMEFRAMES.get(s.bars.timeframe, 0) if n else 0
        rec = dict(market_type=s.market, symbol=str(s.symbol), direction="none", strategy_id=sid, timestamp=ts, timeframe=s.bars.timeframe, market_regime=dict(primary="UNAVAILABLE", labels=[]),
                   technique_ids=sorted(fam["techniques"]) if fam else [], feature_snapshot={}, confirmation_evidence=[], invalidation_evidence=[],
                   data_quality=dict(gate_note=why, history_bars=n, unavailable=dict(s.unavailable)), risk_flags=[], research_status=state, model_version=VERSION,
                   configuration_version=self.configuration_version, explanation=f"{s.market} {s.symbol} {sid}: {state} ({why}). Nothing is inferred from missing data.")
        rec["candidate_id"] = candidate_id(rec); return {k: rec[k] for k in SCHEMA}


def candidate_id(rec):
    """Stable id: the same market, symbol, family, direction, bar and configuration always give the same id (duplicates collapse)."""
    return "C-" + stable_hash([rec["market_type"], rec["symbol"], rec["strategy_id"], rec["direction"], rec["timestamp"], rec["timeframe"], rec["configuration_version"]])


def flag(name, severity, detail, value=None):
    assert severity in SEVERITY; return dict(flag=name, severity=severity, detail=detail, value=num(value) if value is not None else None)


def level(ctx, tid, i, detail, value):
    return dict(technique_id=tid, known_at=int(ctx.b.t[i]), detail=detail, level=num(value, 10))


def validate(rec):
    """Problems of one record against SCHEMA (empty list = valid)."""
    p = [f"missing {k}" for k in SCHEMA if k not in rec] + [f"unknown key {k}" for k in rec if k not in SCHEMA]
    p += [f"{k} is not {t.__name__}" for k, t in SCHEMA.items() if k in rec and not isinstance(rec[k], t)]
    if p: return p
    if rec["market_type"] not in MARKETS: p.append("market")
    if rec["direction"] not in DIRECTIONS: p.append("direction")
    if rec["research_status"] not in STATES: p.append("status")
    if rec["timeframe"] not in TIMEFRAMES: p.append("timeframe")
    if rec["candidate_id"] != candidate_id(rec): p.append("candidate_id does not match its content")
    reg = registry(); p += [f"unknown technique {t}" for t in rec["technique_ids"] if t not in reg]
    text = json.dumps(rec, default=_plain).lower()
    p += [f"forbidden field {w}" for w in FORBIDDEN if f'"{w}' in text]
    if rec["research_status"] in ("RESEARCH_CANDIDATE", "SHADOW_ELIGIBLE") and not rec["invalidation_evidence"]: p.append("no invalidation")
    return p


def dedupe(records):
    """Keep one record per candidate_id (the first); returns (records, duplicates dropped)."""
    seen, out = set(), []
    for r in records:
        if r["candidate_id"] not in seen: seen.add(r["candidate_id"]); out.append(r)
    return out, len(records) - len(out)
