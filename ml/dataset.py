"""Point-in-time training dataset (Phase 5): the Phase 4 candidates of the development data (research/data/brains/*_candidates.jsonl.gz, made from
commit db9882b) joined with versioned outcome labels. Features are only what the candidate record held at its decision time (its feature snapshot,
confirmations, risk flags, regime) plus counts of other candidates of the SAME closed hour. Labels use later candles by design and are never
features. The 2017-2019 holdout is not read.   usage: python -m ml.dataset [Spot Futures Alpha]"""
import gzip, hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from brains import adapters                                   # noqa: E402
from . import labels as lb                                    # noqa: E402

FEATURE_VERSION = "F1"; H = 3600000
IN = ROOT / "data" / "brains"; OUT = ROOT / "data" / "ml"
CONFIRM = ("IND-002", "IND-005", "IND-035", "SMC-008", "SMC-025", "SMC-029", "IND-007")
REGIMES = ("CRASH", "RECOVERY", "LIQUIDITY_CONTRACTION", "MOMENTUM_EXPANSION", "BULL_TREND", "BEAR_TREND", "SIDEWAYS", "UNAVAILABLE")
LABEL_DIRECTION = dict(long="long", short="short", watch="long", avoid="long")     # avoid/watch are scored by what a buyer would have got


def read(market):
    with gzip.open(IN / f"{market.lower()}_candidates.jsonl.gz", "rt", encoding="utf-8") as f: return [json.loads(x) for x in f]


def file_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def features(r):
    """Flat numeric features known at the decision time."""
    f = {f"x_{k}": (np.nan if v is None else float(v)) for k, v in r["feature_snapshot"].items() if k != "close" and (v is None or isinstance(v, (int, float)))}
    conf = {e["technique_id"] for e in r["confirmation_evidence"] if e["detail"] != f"{r['strategy_id']} trigger"}
    f.update({f"c_{t}": float(t in conf) for t in CONFIRM}); f["n_confirm"] = float(len(conf))
    for fl in r["risk_flags"]: f[f"r_{fl['flag']}"] = 1.
    reg = r["market_regime"]; f.update({f"g_{x}": float(reg.get("primary") == x) for x in REGIMES})
    labels = reg.get("labels", []); f["g_high_vol"] = float("HIGH_VOLATILITY" in labels); f["g_low_vol"] = float("LOW_VOLATILITY" in labels)
    f["g_median24"] = np.nan if reg.get("median_move_24h") is None else reg["median_move_24h"]; f["g_breadth"] = np.nan if reg.get("breadth_above_ema50") is None else reg["breadth_above_ema50"]
    inv = r["invalidation_evidence"]; close = r["feature_snapshot"].get("close")
    f["stop_dist"] = abs(close - inv[0]["level"]) / close if inv and inv[0].get("level") and close else np.nan
    f["hour_utc"] = float((r["timestamp"] // H) % 24)
    return f


def build(market):
    t0 = time.time(); recs = [r for r in read(market) if r["strategy_id"] != "data_gate" and r["research_status"] not in ("BLOCKED", "INVALID_DATA", "INSUFFICIENT_DATA")]
    symbols = sorted({r["symbol"] for r in recs}); series, info = adapters.load(market, symbols=symbols); S = {s.symbol: s for s in series}
    fund = None
    if market == "Futures":
        fp = pd.read_parquet(ROOT / "data" / "funding.parquet"); fund = {k: (g.t.to_numpy(), g.fund.to_numpy()) for k, g in fp[fp.s.isin(symbols)].groupby("s")}
    last_hour = info["last"]; rows = []
    same_hour = pd.Series([(r["timestamp"], r["direction"]) for r in recs]).value_counts().to_dict()
    for r in recs:
        s = S[r["symbol"]]; b = s.bars; i = int(np.searchsorted(b.t, r["timestamp"] - H))
        if i >= len(b.t) or b.t[i] != r["timestamp"] - H: continue

        qv24 = _qv24(s); d = LABEL_DIRECTION.get(r["direction"]); inv = r["invalidation_evidence"]
        stop = inv[0]["level"] if inv else None; data_end = int(b.t[-1]) == last_hour; fsym = fund.get(r["symbol"]) if fund else None
        row = dict(candidate_id=r["candidate_id"], market=market, symbol=r["symbol"], timestamp=r["timestamp"], family=r["strategy_id"].split(".")[0], strategy_id=r["strategy_id"],
                   direction=r["direction"], label_direction=d, phase4_status=r["research_status"], regime=r["market_regime"].get("primary"),
                   technique_ids=",".join(r["technique_ids"]), unavailable=",".join(sorted(r["data_quality"].get("unavailable", {}))),
                   same_hour_same_direction=float(same_hour.get((r["timestamp"], r["direction"]), 0)), dataset_version=None, feature_version=FEATURE_VERSION, label_version=lb.LABEL_VERSION)
        row.update(features(r))
        for tag, adv in (("", False), ("adv_", True)):
            L = lb.label(b.o, b.h, b.l, b.c, qv24, i, d, stop, market, data_end, t=b.t, funding=fsym, adverse=adv)
            row[tag + "status"] = L["status"]
            for k in ("net_return", "gross_return", "net_r", "mfe", "mae", "bars_held", "exit_reason", "ambiguous", "delisted", "funding", "time_to_target", "time_to_stop", "fixed_horizon_return", "risk_pct"):
                row[tag + k] = L.get(k)
            row[tag + "window_end"] = r["timestamp"] + (L.get("bars_held") or L["horizon"]) * H + (H if adv else 0)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["timestamp", "symbol", "strategy_id"]).reset_index(drop=True)
    sources = dict(candidates=file_hash(IN / f"{market.lower()}_candidates.jsonl.gz"), cube=adapters.CUBE[market], cube_hours=info["hours"], cube_last=info["last"])
    if market == "Futures": sources["funding"] = file_hash(ROOT / "data" / "funding.parquet")
    version = hashlib.sha256(json.dumps(dict(sources=sources, feature=FEATURE_VERSION, label=lb.LABEL_VERSION, labels=lb.DEFAULT, fees=lb.FEES), sort_keys=True).encode()).hexdigest()[:16]
    df["dataset_version"] = version; df["source_manifest_hash"] = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:16]
    OUT.mkdir(parents=True, exist_ok=True); df.to_parquet(OUT / f"dataset_{market.lower()}.parquet")
    meta = dict(market=market, version=version, sources=sources, rows=len(df), status=df.status.value_counts().to_dict(), adverse_status=df.adv_status.value_counts().to_dict(),
                seconds=round(time.time() - t0, 1), first=int(df.timestamp.min()), last=int(df.timestamp.max()))
    (OUT / f"dataset_{market.lower()}.json").write_text(json.dumps(meta, indent=1)); return df, meta


def _qv24(s):
    if not hasattr(s, "_qv24"):
        v = np.where(np.isfinite(s.bars.v), s.bars.v, 0.); cs = np.cumsum(np.r_[0, v]); i = np.arange(len(v)); x = cs[i + 1] - cs[np.maximum(0, i - 23)]; x[:23] = np.nan; s._qv24 = x
    return s._qv24


if __name__ == "__main__":
    import warnings; warnings.simplefilter("ignore")
    for m in sys.argv[1:] or ("Spot", "Futures", "Alpha"): print(json.dumps(build(m)[1]), flush=True)
