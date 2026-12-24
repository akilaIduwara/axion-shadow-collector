"""Candidate flood control (Phase 5): duplicates, setups (several families on one symbol-bar), repeated-symbol cooldown, market events (for clustered
uncertainty), correlated candidates and redundant confirmations. Every rule uses the candidate's own time or earlier; nothing here looks at outcomes,
except `redundancy`, which is fitted on a training fold only."""
import numpy as np, pandas as pd
H = 3600000
FAMILY_ORDER = ("crash_recovery", "trend_continuation", "breakout_retest", "order_block", "fvg_entry", "liquidity_sweep_reversal", "structural_reversal",
                "pullback", "momentum", "relative_strength", "volume_breakout", "mtf_alignment", "mean_reversion", "funding_extreme", "basis_divergence",
                "spot_futures_divergence", "pump_continuation", "pump_exhaustion", "volume_spike", "liquidity_deterioration", "listing_event")


def annotate(df, cooldown_hours=24):
    """Adds: setup_id, n_families_same_bar, setup_first, cooldown_keep, event_day, n_symbols_same_hour. Input sorted or not; output sorted by time."""
    df = df.sort_values(["timestamp", "symbol", "strategy_id"]).reset_index(drop=True)
    rank = {f: k for k, f in enumerate(FAMILY_ORDER)}; df["_fr"] = df.family.map(rank).fillna(99)
    key = df.symbol + "|" + df.timestamp.astype(str) + "|" + df.label_direction.astype(str)
    df["setup_id"] = pd.util.hash_pandas_object(key, index=False).astype("uint64").astype(str)
    df["n_families_same_bar"] = df.groupby("setup_id").family.transform("nunique")
    first = df.sort_values(["setup_id", "_fr", "strategy_id"]).drop_duplicates("setup_id").index
    df["setup_first"] = df.index.isin(first)
    keep = np.zeros(len(df), bool); last = {}
    for idx, sym, d, t, f in zip(df.index, df.symbol, df.label_direction, df.timestamp, df.setup_first):
        if not f: continue
        k = (sym, d)
        if k not in last or t - last[k] >= cooldown_hours * H: keep[idx] = True; last[k] = t
    df["cooldown_keep"] = keep
    df["event_day"] = df.market + ":" + (df.timestamp // (24 * H)).astype(str)
    df["n_symbols_same_hour"] = df.groupby(["timestamp", "label_direction"]).symbol.transform("nunique")
    return df.drop(columns="_fr")


def redundancy(train, threshold=.5):
    """Groups of confirmation flags that move together in the training fold (|phi| >= threshold): one group counts as one confirmation."""
    cols = [c for c in train.columns if c.startswith("c_")]; x = train[cols].fillna(0).to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"): r = np.corrcoef(x.T)
    r = np.nan_to_num(r); groups, used = [], set()
    for i, c in enumerate(cols):
        if c in used: continue
        g = [c] + [cols[j] for j in range(i + 1, len(cols)) if cols[j] not in used and abs(r[i, j]) >= threshold]; used |= set(g); groups.append(g)
    pairs = {f"{cols[i]}~{cols[j]}": round(float(r[i, j]), 3) for i in range(len(cols)) for j in range(i + 1, len(cols)) if abs(r[i, j]) >= .3}
    return groups, pairs


def independent_confirmations(df, groups):
    return sum((df[g].fillna(0).max(axis=1) > 0).astype(int) for g in groups) if groups else pd.Series(0, index=df.index)
