"""Frozen linear shadow models (Phase 6). The Phase 5 Futures logistic and ridge models are linear, so their fitted pipelines (median imputer,
standard scaler, coefficients) are exported to JSON and scored here with numpy only. That keeps the forward collector independent of scikit-learn
versions (pickles do not survive version changes reliably). freeze.py proves the JSON scores equal the registered pickles' scores on every
development row before the JSON is frozen; `load` refuses a file whose hash differs from the frozen specification."""
import hashlib, json
from pathlib import Path
import numpy as np

FROZEN = Path(__file__).parent / "frozen"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(model, model_id, artifact_sha256):
    """JSON description of a fitted ml.models.Model (logreg or ridge)."""
    assert model.name in ("logreg", "ridge"), model.name
    imp, sc = model.est.named_steps["simpleimputer"], model.est.named_steps["standardscaler"]
    lin = model.est.named_steps["logisticregression" if model.name == "logreg" else "ridge"]
    coef = np.ravel(lin.coef_); icpt = float(np.ravel(lin.intercept_)[0]) if np.ndim(lin.intercept_) else float(lin.intercept_)
    columns = list(model.cols) + [f"f_{f}" for f in model.families] + [f"d_{d}" for d in model.directions]
    assert len(columns) == len(coef) == len(imp.statistics_) == len(sc.mean_)
    return dict(model_id=model_id, kind=model.name, output="score in (0,1): logistic of a linear score; NOT a verified probability" if model.name == "logreg" else "predicted net R (clipped training target); a rank, not a return forecast",
                source_artifact_sha256=artifact_sha256, base_columns=list(model.cols), families=list(model.families), directions=list(model.directions), columns=columns,
                impute=[float(x) for x in imp.statistics_], mean=[float(x) for x in sc.mean_], scale=[float(x) for x in sc.scale_], coef=[float(x) for x in coef], intercept=icpt)


class Linear:
    def __init__(self, spec):
        self.spec = spec; self.id = spec["model_id"]; self.kind = spec["kind"]; self.columns = spec["columns"]
        self.base, self.families, self.directions = spec["base_columns"], spec["families"], spec["directions"]
        self._imp, self._mean, self._scale = (np.array(spec[k], float) for k in ("impute", "mean", "scale"))
        self._coef, self._b = np.array(spec["coef"], float), float(spec["intercept"])

    def vector(self, feats, family, direction):
        """Feature dict (ml.dataset.features + base columns) -> model columns. Unknown keys are ignored, missing ones are imputed (as in training)."""
        x = [feats.get(c, np.nan) for c in self.base] + [float(family == f) for f in self.families] + [float(direction == d) for d in self.directions]
        return np.array([np.nan if v is None else float(v) for v in x])

    def score_matrix(self, X):
        X = np.where(np.isfinite(X), X, self._imp[None, :]); z = ((X - self._mean) / self._scale) @ self._coef + self._b
        return 1 / (1 + np.exp(-z)) if self.kind == "logreg" else z

    def score(self, feats, family, direction):
        return float(self.score_matrix(self.vector(feats, family, direction)[None, :])[0])


def load(name, expected_sha=None, folder=FROZEN):
    p = Path(folder) / f"{name}.json"
    if expected_sha is not None and sha(p) != expected_sha: raise ValueError(f"{p.name} differs from its frozen hash: refused")
    return Linear(json.loads(p.read_text(encoding="utf-8")))
