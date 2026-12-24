"""Abstention-first decision engine (Phase 6). The default answer is NO_TRADE; a research direction is given only when every hard safety check
passes, the evidence is not contradictory and a frozen model selected the candidate. Research decisions are paper-only and never reach a phone.

Order of checks (the first that applies wins):
  INVALID_DATA      the input itself is wrong (symbol, prices, times)
  BLOCKED           hard safety blockers: emergency stop on or unreadable, stale prices, illiquid, spread too wide, volatility or downside too
                    large, duplicate, overlapping correlated exposure, portfolio limit, setup already invalidated
  INSUFFICIENT_DATA required market data or history missing
  CONFLICTED        independent evidence (or candidates) point both ways on the same symbol and bar
  NO_TRADE          research uncertainty: the model did not select it, probability unverified with no selection, evidence against
  RESEARCH_WATCH    selected, but with research-uncertainty flags (high risk flags, market context against)
  RESEARCH_LONG / RESEARCH_SHORT  selected with no blocker and no uncertainty flag (still NOT validated, NOT a signal)

An unverified probability never raises a decision: model scores only select or not, against a cut frozen before the forward study."""
import re

VERSION = "D1"
DECISIONS = ("RESEARCH_LONG", "RESEARCH_SHORT", "RESEARCH_WATCH", "NO_TRADE", "INSUFFICIENT_DATA", "INVALID_DATA", "CONFLICTED", "BLOCKED")
LIMITS = dict(max_bar_age_min=55, min_quote_volume_24h=2e7, max_spread=.002, max_atr_pct=8.0, max_downside=.12, max_open_same_direction=5,
              max_open_total=8, max_open_per_symbol=1, cost_round_trip=.002)
SYMBOL = re.compile(r"^[A-Z0-9]{1,20}USDT$")
REQUIRED = ("close", "atr14_pct", "quote_volume_24h")


def decide(c, limits=None):
    """c: dict with symbol, direction, now_ms, bar_close_ms, close, stop, atr14_pct, quote_volume_24h, spread (or None), features (snapshot),
    risk_flags [{flag, severity}], confirmation (confirm.assess output), selected (bool, frozen model rule), score, calibration ('VERIFIED' or not),
    opposite_candidate (bool), duplicate (bool), open_positions [{symbol, direction}], emergency_stop ({'on':..} / {'unknown': True} / None),
    data_unavailable [names], history_bars, min_history.
    Returns dict(decision, hard_blockers, uncertainty, reasons, version). Never raises on bad input: bad input is INVALID_DATA."""
    L = {**LIMITS, **(limits or {})}; hard, unsure, invalid, insufficient = [], [], [], []
    sym, direction = c.get("symbol"), c.get("direction")
    if not isinstance(sym, str) or not SYMBOL.match(sym): invalid.append(f"invalid symbol {sym!r}")
    if direction not in ("long", "short"): invalid.append(f"direction {direction!r} is not long or short")
    close, stop = c.get("close"), c.get("stop")
    if not _pos(close): invalid.append("close price missing or not positive")
    if c.get("now_ms") is None or c.get("bar_close_ms") is None: invalid.append("timestamps missing")
    elif c["bar_close_ms"] > c["now_ms"]: invalid.append("bar not closed at decision time (future data)")
    if invalid: return _out("INVALID_DATA", invalid, [], invalid)
    es = c.get("emergency_stop")
    if es is None or es.get("unknown"): hard.append("emergency stop state unreadable: fail closed")
    elif es.get("on"): hard.append("owner's emergency stop is on")
    age = (c["now_ms"] - c["bar_close_ms"]) / 60000
    if age > L["max_bar_age_min"]: hard.append(f"stale: bar closed {age:.0f} min before the decision (limit {L['max_bar_age_min']})")
    q = c.get("quote_volume_24h")
    if q is not None and q < L["min_quote_volume_24h"]: hard.append(f"illiquid: 24 h quote volume {q:,.0f} below {L['min_quote_volume_24h']:,.0f}")
    sp = c.get("spread")
    if sp is not None and sp > L["max_spread"]: hard.append(f"spread {sp:.2%} above {L['max_spread']:.2%}")
    a = c.get("atr14_pct")
    if a is not None and a > L["max_atr_pct"]: hard.append(f"volatility: ATR {a:.1f}% of price above {L['max_atr_pct']}%")
    if _pos(stop):
        if (direction == "long" and stop >= close) or (direction == "short" and stop <= close): hard.append("setup invalidated: price already beyond the invalidation level")
        else:
            down = abs(close - stop) / close + L["cost_round_trip"]
            if down > L["max_downside"]: hard.append(f"estimated downside {down:.1%} (stop distance plus costs) above {L['max_downside']:.0%}")
    if c.get("duplicate"): hard.append("duplicate candidate (same setup already recorded)")
    opens = c.get("open_positions") or []
    if sum(p["symbol"] == sym for p in opens) >= L["max_open_per_symbol"]: hard.append("overlapping position: this symbol already has an open shadow position")
    if sum(p["direction"] == direction for p in opens) >= L["max_open_same_direction"]: hard.append(f"correlated exposure: {L['max_open_same_direction']} open shadow positions in the same direction")
    if len(opens) >= L["max_open_total"]: hard.append(f"portfolio limit: {L['max_open_total']} open shadow positions")
    if any(f.get("severity") == "block" for f in c.get("risk_flags") or []): hard.append("brain risk blocker: " + ", ".join(f["flag"] for f in c["risk_flags"] if f.get("severity") == "block"))
    if not _pos(stop): insufficient.append("no invalidation level")
    snap = c.get("features") or {}
    for k in REQUIRED:
        if c.get(k) is None and snap.get(k) is None: insufficient.append(f"required value {k} missing")
    if c.get("history_bars") is not None and c.get("min_history") and c["history_bars"] < c["min_history"]: insufficient.append(f"{c['history_bars']} bars of history, {c['min_history']} needed")
    if sp is None: unsure.append("spread unknown at decision time")
    conf = c.get("confirmation") or {}
    if conf.get("conflict"): unsure.append("independent evidence on both sides")
    if c.get("opposite_candidate"): unsure.append("an opposite-direction candidate on the same symbol and bar")
    if conf.get("context_against"): unsure.append("market context against the direction")
    if any(f.get("severity") == "high" for f in c.get("risk_flags") or []): unsure.append("high risk flags: " + ", ".join(f["flag"] for f in c["risk_flags"] if f.get("severity") == "high"))
    if c.get("calibration") != "VERIFIED": unsure.append("PROBABILITY_NOT_VERIFIED: score is a rank, not a probability")
    if hard: return _out("BLOCKED", hard, unsure, hard)
    if insufficient: return _out("INSUFFICIENT_DATA", hard, unsure, insufficient)
    if c.get("opposite_candidate") or (conf.get("conflict") and conf.get("opposing_groups", 0) >= conf.get("supporting_groups", 0)):
        return _out("CONFLICTED", hard, unsure, ["contradictory directional evidence: abstain"])
    if not c.get("selected"): return _out("NO_TRADE", hard, unsure, ["the frozen model did not select this candidate"])
    if conf and conf.get("supporting_groups", 0) == 0: return _out("NO_TRADE", hard, unsure, ["no independent evidence group supports the direction"])
    watch = [u for u in unsure if not u.startswith(("PROBABILITY_NOT_VERIFIED", "spread unknown"))]
    if watch: return _out("RESEARCH_WATCH", hard, unsure, ["selected, with research uncertainty: " + "; ".join(watch)])
    return _out("RESEARCH_LONG" if direction == "long" else "RESEARCH_SHORT", hard, unsure, ["selected by the frozen model; no blocker; research only, not validated"])


def _pos(x):
    try: return x is not None and float(x) > 0 and float(x) == float(x)
    except (TypeError, ValueError): return False


def _out(decision, hard, unsure, reasons):
    assert decision in DECISIONS
    return dict(decision=decision, hard_blockers=list(hard), uncertainty=list(unsure), reasons=list(reasons), version=VERSION,
                actionable=False, note="research decision on paper; never sent to a phone, never an order")
