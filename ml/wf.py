"""Walk-forward folds with purging and embargo, and trading metrics with day-clustered uncertainty."""
import numpy as np, pandas as pd

H = 3600000; MONTH = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def folds(df, first_test, test_months=3, calib_months=2, embargo_hours=72, min_train=300, min_days=30):
    """[(fold dict, train, calib, test)] in time order. Train labels end before calibration starts minus the embargo; calibration labels end before
    the test starts minus the embargo; test = candidates made inside the test window. A fold without enough training data is marked INSUFFICIENT."""
    out = []; start = pd.Timestamp(first_test, tz="UTC"); end = pd.Timestamp(int(df.timestamp.max()), unit="ms", tz="UTC"); emb = embargo_hours * H
    while start <= end:
        ts, te = int(start.timestamp() * 1000), int((start + pd.DateOffset(months=test_months)).timestamp() * 1000)
        cs = int((start - pd.DateOffset(months=calib_months)).timestamp() * 1000)
        train = df[df.window_end < cs - emb]; calib = df[(df.timestamp >= cs) & (df.window_end < ts - emb)]; test = df[(df.timestamp >= ts) & (df.timestamp < te)]
        ok = len(train) >= min_train and train.event_day.nunique() >= min_days and len(calib) > 0
        info = dict(test_start=str(start.date()), test_end=str((start + pd.DateOffset(months=test_months)).date()), calib_start=str(pd.Timestamp(cs, unit="ms").date()),
                    train_rows=len(train), calib_rows=len(calib), test_rows=len(test), status="OK" if ok else "INSUFFICIENT",
                    train_last_label_end=int(train.window_end.max()) if len(train) else None)
        assert not len(train) or train.window_end.max() < cs - emb and train.timestamp.max() < ts       # purge holds
        out.append((info, train, calib, test)); start += pd.DateOffset(months=test_months)
    return out


def clustered(values, clusters, n=4000, seed=3, alpha=.05):
    """Mean and its bootstrap interval resampling whole clusters (event days)."""
    v = pd.Series(np.asarray(values, float)); g = pd.Series(np.asarray(clusters)).values
    if not len(v): return dict(n=0, clusters=0, mean=None, low=None, high=None)
    sums = v.groupby(g).sum(); cnt = v.groupby(g).size(); k = len(sums); rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, (n, k)); s, c = sums.to_numpy()[idx].sum(1), cnt.to_numpy()[idx].sum(1); m = s / c
    return dict(n=int(len(v)), clusters=int(k), mean=float(v.mean()), low=float(np.quantile(m, alpha / 2)), high=float(np.quantile(m, 1 - alpha / 2)))


def trading(sel, fee_extra=0., adverse=False, bonferroni_k=1):
    """Metrics of selected, resolved candidates (rows of the dataset)."""
    col = "adv_" if adverse else ""; d = sel[sel[col + "status"] == "RESOLVED"].sort_values("timestamp")
    if not len(d): return dict(n=0)
    x = d[col + "net_return"].to_numpy(float) - fee_extra; ci = clustered(x, d.event_day); ci_b = clustered(x, d.event_day, alpha=.05 / bonferroni_k) if bonferroni_k > 1 else ci
    day = pd.Series(x).groupby(d.event_day.to_numpy()).mean(); order = sorted(day.index, key=lambda e: int(e.split(":")[1])); curve = np.cumsum(day.loc[order].to_numpy())
    dd = float((curve - np.maximum.accumulate(np.r_[0, curve])[1:]).min()) if len(curve) else 0.
    wins, losses = x[x > 0].sum(), -x[x < 0].sum(); months = max(1, (d.timestamp.max() - d.timestamp.min()) / (30.4 * 24 * H))
    return dict(n=int(len(d)), events=int(d.event_day.nunique()), win_rate=round(float((x > 0).mean()), 4), mean=round(ci["mean"], 5), median=round(float(np.median(x)), 5),
                ci95=[round(ci["low"], 5), round(ci["high"], 5)], ci_bonferroni=[round(ci_b["low"], 5), round(ci_b["high"], 5)],
                profit_factor=round(float(wins / losses), 3) if losses > 0 else None, max_drawdown_daily_mean_sum=round(dd, 4), worst=round(float(x.min()), 5),
                p05=round(float(np.quantile(x, .05)), 5), p01=round(float(np.quantile(x, .01)), 5), mean_mae=round(float(d[col + "mae"].mean()), 5),
                mean_hours_held=round(float(d[col + "bars_held"].mean()), 1), per_month=round(len(d) / months, 1), ambiguous_share=round(float(d[col + "ambiguous"].astype(bool).mean()), 4))


def breakdown(sel, by):
    d = sel[sel.status == "RESOLVED"]
    if not len(d): return {}
    g = d.groupby(by).agg(n=("net_return", "size"), events=("event_day", "nunique"), mean=("net_return", "mean"), win=("net_return", lambda s: (s > 0).mean()))
    return {str(k): {c: (round(float(v), 5) if isinstance(v, float) else int(v)) for c, v in row.items()} for k, row in g.iterrows()}
