"""Price-action setups shared by the brains. Each returns a boolean array (True on bars where the setup is present, using data up to that bar)
and stores the structural levels it relied on in ctx.levels[(strategy_id, bar)] for the invalidation evidence."""
import numpy as np


def _side(up): return "bullish" if up else "bearish"


def trend(ctx, up):
    e50, e200 = ctx.ema50, ctx.ema200; bos = ctx.at_bars(ctx.bos, _side(up))
    with np.errstate(invalid="ignore"):
        return (e50 > e200) & (ctx.c > e50) & bos if up else (e50 < e200) & (ctx.c < e50) & bos


def momentum(ctx, up, rank=None, min_ret=.15):
    r = ctx.ret(72)
    with np.errstate(invalid="ignore"):
        x = (r >= min_ret) & (ctx.c > ctx.ema20) & (ctx.rsi >= 55) & (ctx.rsi <= 80) if up else (r <= -min_ret) & (ctx.c < ctx.ema20) & (ctx.rsi <= 45) & (ctx.rsi >= 20)
    if rank is not None:
        with np.errstate(invalid="ignore"): x &= (rank >= .9) if up else (rank <= .1)
    return x


def mean_reversion(ctx, up):
    with np.errstate(invalid="ignore"):
        return (ctx.rsi <= 25) & (ctx.c < ctx.vwap - 2 * ctx.atr) if up else (ctx.rsi >= 75) & (ctx.c > ctx.vwap + 2 * ctx.atr)


def pullback(ctx, up):
    with np.errstate(invalid="ignore"):
        if up: return (ctx.ema50 > ctx.ema200) & (ctx.l <= ctx.ema20 + .25 * ctx.atr) & (ctx.c > ctx.ema20) & (ctx.rsi >= 40) & (ctx.rsi <= 60)
        return (ctx.ema50 < ctx.ema200) & (ctx.h >= ctx.ema20 - .25 * ctx.atr) & (ctx.c < ctx.ema20) & (ctx.rsi >= 40) & (ctx.rsi <= 60)


def breakout(ctx, up, sid, n=24, rvol=3.):
    x = np.zeros(ctx.n, bool)
    for i in range(n, ctx.n):
        if not (np.isfinite(ctx.rvol[i]) and ctx.rvol[i] >= rvol): continue
        prior = ctx.h[i - n:i] if up else ctx.l[i - n:i]
        if not np.isfinite(prior).all(): continue
        lvl = prior.max() if up else prior.min()
        if (ctx.c[i] > lvl) if up else (ctx.c[i] < lvl):
            x[i] = True; ctx.levels[(sid, i)] = [("PA-005", f"broken {n}-bar {'high' if up else 'low'}", lvl)]
    return x


def retest(ctx, up, sid, window=24, tol=.3):
    """First return to a level broken by a BOS (SMC-008), closing on the right side of it."""
    x = np.zeros(ctx.n, bool)
    for e in ctx.bos:
        if e.direction != _side(up): continue
        L = e.levels["broken"]
        for i in range(e.at + 1, min(ctx.n, e.at + 1 + window)):
            a = ctx.atr[i]
            if not np.isfinite(a): continue
            touched = ctx.l[i] <= L + tol * a if up else ctx.h[i] >= L - tol * a
            if touched:
                if (ctx.c[i] > L) if up else (ctx.c[i] < L): x[i] = True; ctx.levels[(sid, i)] = [("PA-006", "retested broken swing level", L)]
                break
    return x


def events(ctx, name, up, sid, level_key=None, tid=None):
    """Structural reversal (CHoCH) or liquidity sweep on this bar."""
    x = np.zeros(ctx.n, bool)
    for e in getattr(ctx, name):
        if e.direction == _side(up):
            x[e.at] = True
            if name == "sweep": ctx.levels[(sid, e.at)] = [("SMC-025", "extreme of the sweep candle", ctx.l[e.at] if up else ctx.h[e.at])]
    return x


def order_block(ctx, up, sid, look=10, life=48):
    """Last opposite candle before a displacement (SMC-029) that led to a BOS (SMC-008); setup = first return into that candle's range."""
    x = np.zeros(ctx.n, bool); disp = ctx.at_bars(ctx.disp, _side(up))
    for e in ctx.bos:
        if e.direction != _side(up): continue
        j = e.at; ks = [k for k in range(max(0, j - 3), j + 1) if disp[k]]
        if not ks: continue
        k = ks[0]; ob = next((m for m in range(k - 1, max(-1, k - 1 - look), -1) if ((ctx.c[m] < ctx.o[m]) if up else (ctx.c[m] > ctx.o[m]))), None)
        if ob is None: continue
        lo, hi = ctx.l[ob], ctx.h[ob]
        for i in range(j + 1, min(ctx.n, j + 1 + life)):
            if (ctx.l[i] <= hi) if up else (ctx.h[i] >= lo):
                if (ctx.c[i] > lo) if up else (ctx.c[i] < hi):
                    x[i] = True; ctx.levels[(sid, i)] = [("SMC-011" if up else "SMC-012", "far side of the order block", lo if up else hi)]
                break
    return x


def fvg_entry(ctx, up, sid, life=24):
    x = np.zeros(ctx.n, bool)
    for e in ctx.fvg:
        if e.direction != _side(up): continue
        top, bot = e.levels["top"], e.levels["bottom"]
        for i in range(e.at + 1, min(ctx.n, e.at + 1 + life)):
            if (ctx.l[i] <= top) if up else (ctx.h[i] >= bot):
                if (ctx.c[i] >= bot) if up else (ctx.c[i] <= top):
                    x[i] = True; ctx.levels[(sid, i)] = [("ICT-028", "far side of the fair value gap", bot if up else top)]
                break
    return x


def four_hour_trend(ctx, up):
    """Completed 4-hour bars only: EMA20 against EMA50 of 4 h closes, carried until the next 4 h bar completes."""
    def calc():
        from knowledge.detectors import ema
        done = np.nonzero(((ctx.b.t + 3600000) % 14400000) == 0)[0]; out = np.full(ctx.n, np.nan)
        if len(done) < 60: return out
        c4 = ctx.c[done]; diff = ema(c4, 20) - ema(c4, 50)
        for a, b, v in zip(done, np.r_[done[1:], ctx.n], diff): out[a:b] = v
        return out
    d4 = ctx.memo("4h", calc)
    with np.errstate(invalid="ignore"): return d4 > 0 if up else d4 < 0


def mtf(ctx, up):
    return four_hour_trend(ctx, up) & ctx.at_bars(ctx.bos, _side(up))


def invalidation(ctx, sid, direction, i, level_fn):
    """Structural level of the setup when it lies on the right side of the close, else the last confirmed swing, else 2 ATR."""
    up = direction in ("long", "watch"); c, a = ctx.c[i], ctx.atr[i]; out = []
    for tid, detail, p in ctx.levels.get((sid, i), []):
        if np.isfinite(p) and ((p < c) if up else (p > c)): out.append(level_fn(ctx, tid, i, f"close {'below' if up else 'above'} {detail}", p))
    if not out:
        sw = ctx.last_low[i] if up else ctx.last_high[i]
        if np.isfinite(sw) and ((sw < c) if up else (sw > c)): out.append(level_fn(ctx, "SMC-036", i, f"close {'below the last swing low' if up else 'above the last swing high'}", sw))
        elif np.isfinite(a): out.append(level_fn(ctx, "IND-012", i, f"close {'2 ATR below' if up else '2 ATR above'} the entry", c - 2 * a if up else c + 2 * a))
    return out
