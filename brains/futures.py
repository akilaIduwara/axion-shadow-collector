"""Futures research brain: long and short candidates on USDT perpetuals, with funding, basis and liquidation controls. Research and watch only.

Missing history is never filled: open interest, liquidations, long/short ratios, mark and index prices and the exchange's margin tiers are not on this
machine, so the families that need them are BLOCKED and the controls that would use them say which assumption replaced them."""
import numpy as np
from . import common as cm
from .base import Brain, flag, level, num

F = lambda *t, needs=(): dict(techniques=list(t), needs=list(needs))
PRICE = {"trend_continuation": ("QNT-009", "SMC-008"), "structural_reversal": ("SMC-009",), "breakout_retest": ("PA-006", "SMC-008"),
         "liquidity_sweep_reversal": ("SMC-025",), "order_block": None, "fvg_entry": ("ICT-028", "SMC-016"), "mean_reversion": ("QNT-003", "IND-007"),
         "momentum": ("QNT-001",), "volume_breakout": ("PA-005", "VOF-001", "IND-035")}


def _families():
    out = {}
    for name, tids in PRICE.items():
        for side in ("long", "short"):
            t = tids or (("SMC-011", "SMC-029", "SMC-008") if side == "long" else ("SMC-012", "SMC-029", "SMC-008"))
            out[f"{name}.{side}"] = F(*t)
    for side in ("long", "short"):
        out[f"funding_extreme.{side}"] = F("DER-003", "DER-004", needs=("funding",))
        out[f"basis_divergence.{side}"] = F("DER-005", "DER-015", needs=("spot_price",))
        out[f"spot_futures_divergence.{side}"] = F("DER-015", needs=("spot_price",))
    out["open_interest_divergence"] = F("DER-001", "DER-002", needs=("open_interest",))
    out["liquidation_cascade"] = F("DER-009", "DER-010", needs=("liquidations",))
    out["leverage_crowding"] = F("DER-011", needs=("open_interest",))
    return out


class FuturesBrain(Brain):
    market = "Futures"
    DEFAULTS = dict(min_quote_volume_24h=2e7, leverage=3, max_leverage=5, maintenance_margin=.005, max_risk_per_candidate=.01, hold_hours=72,
                    funding_interval_hours=8, funding_long_extreme=-.0005, funding_short_extreme=.001, funding_cost_high=.005, basis_extreme=.005, divergence_24h=.02)
    FAMILIES = _families()

    def eligible(self, s):
        if not s.symbol.endswith("USDT"): return False, "not a USDT perpetual"
        if s.static.get("not_a_coin"): return False, "not a coin contract (coins.outsiders)"
        return True, ""

    def families(self, ctx):
        e = ctx.s.extra; out = {}; cfg = self.config
        for side, up in (("long", True), ("short", False)):
            out[f"trend_continuation.{side}"] = (side, cm.trend(ctx, up))
            out[f"structural_reversal.{side}"] = (side, cm.events(ctx, "choch", up, f"structural_reversal.{side}"))
            out[f"breakout_retest.{side}"] = (side, cm.retest(ctx, up, f"breakout_retest.{side}"))
            out[f"liquidity_sweep_reversal.{side}"] = (side, cm.events(ctx, "sweep", up, f"liquidity_sweep_reversal.{side}"))
            out[f"order_block.{side}"] = (side, cm.order_block(ctx, up, f"order_block.{side}"))
            out[f"fvg_entry.{side}"] = (side, cm.fvg_entry(ctx, up, f"fvg_entry.{side}"))
            out[f"mean_reversion.{side}"] = (side, cm.mean_reversion(ctx, up))
            out[f"momentum.{side}"] = (side, cm.momentum(ctx, up))
            out[f"volume_breakout.{side}"] = (side, cm.breakout(ctx, up, f"volume_breakout.{side}"))
        with np.errstate(invalid="ignore"):
            if "funding" in e:
                out["funding_extreme.long"] = ("long", e["funding"] <= cfg["funding_long_extreme"])
                out["funding_extreme.short"] = ("short", e["funding"] >= cfg["funding_short_extreme"])
            if "spot_close" in e:
                basis = ctx.c / e["spot_close"] - 1
                out["basis_divergence.long"] = ("long", basis <= -cfg["basis_extreme"]); out["basis_divergence.short"] = ("short", basis >= cfg["basis_extreme"])
                sr = np.full(ctx.n, np.nan); sp = e["spot_close"]; sr[24:] = sp[24:] / sp[:-24] - 1; div = ctx.ret(24) - sr
                out["spot_futures_divergence.long"] = ("long", div <= -cfg["divergence_24h"]); out["spot_futures_divergence.short"] = ("short", div >= cfg["divergence_24h"])
        return out

    def invalidation(self, ctx, sid, direction, i):
        return cm.invalidation(ctx, sid, direction, i, level)

    def risk(self, ctx, sid, direction, i):
        cfg, e, f = self.config, ctx.s.extra, []
        q = ctx.qv24[i]
        if not (np.isfinite(q) and q >= cfg["min_quote_volume_24h"]): f.append(flag("contract_illiquid", "block", "24 h quote volume below the contract minimum (DER-018)", q))
        f.append(flag("mark_price_unavailable", "info", "history has last prices only: mark and index prices are not available; liquidation uses the last price"))
        f.append(flag("margin_tiers_assumed", "info", f"maintenance margin assumed {cfg['maintenance_margin']:.2%}: the exchange's tiers are not stored"))
        inv = self.invalidation(ctx, sid, direction, i)
        if inv and inv[0]["level"] is not None:
            dist = abs(ctx.c[i] - inv[0]["level"]) / ctx.c[i]; liq = 1 / cfg["leverage"] - cfg["maintenance_margin"]
            if dist >= .8 * liq: f.append(flag("invalidation_beyond_liquidation", "block", f"invalidation {dist:.1%} away, liquidation about {liq:.1%} at {cfg['leverage']}x (DER-017)", dist))
            need = cfg["max_risk_per_candidate"] / dist if dist > 0 else np.inf
            if need > cfg["max_leverage"]: f.append(flag("leverage_above_limit", "high", f"{cfg['max_risk_per_candidate']:.0%} risk at this invalidation needs {need:.1f}x notional (DER-022)", need))
        if "funding" in e and np.isfinite(e["funding"][i]):
            cost = e["funding"][i] * cfg["hold_hours"] / cfg["funding_interval_hours"] * (1 if direction == "long" else -1)
            if cost >= cfg["funding_cost_high"]: f.append(flag("funding_cost", "high", f"funding over {cfg['hold_hours']} h would cost about {cost:.2%} (DER-023)", cost))
        else: f.append(flag("funding_unavailable", "info", "no settled funding rate known at this hour"))
        if "regime" in e and e["regime_crash"][i] == 1 and direction == "long": f.append(flag("crash_regime", "high", "long into a market-wide crash"))
        return f

    def features(self, ctx, i):
        e, cfg = ctx.s.extra, self.config
        fund = num(e["funding"][i], 7) if "funding" in e else None
        basis = num(ctx.c[i] / e["spot_close"][i] - 1, 6) if "spot_close" in e else None
        return dict(funding_rate=fund, basis_vs_spot=basis, liquidation_distance=num(1 / cfg["leverage"] - cfg["maintenance_margin"], 4), leverage_assumed=cfg["leverage"],
                    open_interest=None, liquidations=None, mark_price=None)
