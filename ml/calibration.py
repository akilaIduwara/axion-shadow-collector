"""Probability calibration and its checks. A probability may be shown only when VERIFIED by the rule of spec5.json; otherwise PROBABILITY_NOT_VERIFIED."""
import numpy as np

NOT_VERIFIED = "PROBABILITY_NOT_VERIFIED"


def fit(scores, y, method):
    """Calibrator fitted on the calibration period only."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    s = np.asarray(scores, float).reshape(-1, 1); y = np.asarray(y, int)
    if method == "isotonic": m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s.ravel(), y); return lambda x: m.predict(np.asarray(x, float).ravel())
    m = LogisticRegression(C=1e6, max_iter=1000).fit(s, y); return lambda x: m.predict_proba(np.asarray(x, float).reshape(-1, 1))[:, 1]


def metrics(p, y, bins=10):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); y = np.asarray(y, int)
    if not len(y): return dict(n=0)
    brier = float(np.mean((p - y) ** 2)); ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1); ece = 0.; diagram = []
    for b in range(bins):
        m = idx == b
        if m.any(): ece += m.mean() * abs(p[m].mean() - y[m].mean()); diagram.append([round(float(edges[b]), 2), int(m.sum()), round(float(p[m].mean()), 4), round(float(y[m].mean()), 4)])
    return dict(n=int(len(y)), base_rate=round(float(y.mean()), 4), brier=round(brier, 5), log_loss=round(ll, 5), ece=round(float(ece), 4), reliability=diagram)


def verdict(pooled, folds, base_rates):
    """VERIFIED only by the pre-registered rule; else PROBABILITY_NOT_VERIFIED with the reasons."""
    why = []
    if pooled.get("n", 0) < 1000: why.append(f"only {pooled.get('n', 0)} test labels (1000 needed)")
    if pooled.get("ece", 1) > .05: why.append(f"ECE {pooled.get('ece')} > 0.05")
    skill = [1 - f["brier"] / (b * (1 - b)) for f, b in zip(folds, base_rates) if f.get("n") and 0 < b < 1]
    if not skill or sum(s > 0 for s in skill) < 2 / 3 * len(skill): why.append(f"Brier skill positive in {sum(s > 0 for s in skill)} of {len(skill)} folds")
    return ("VERIFIED" if not why else NOT_VERIFIED), why, [round(s, 4) for s in skill]
