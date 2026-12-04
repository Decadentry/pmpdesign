"""Data-driven tooth rankings for partial-mouth protocols.

Three families, all derived on development data only:

- ``severity``: population ranking of tooth-level clinical severity (in the spirit of Alshihayb et al.,
  J Clin Periodontol 2022; their exact metric is not known to us): survey-weighted mean of the tooth's
  maximum interproximal CAL (or PD, or the prevalence of a threshold) among people who have that tooth.
  Conditioning on presence ignores tooth loss, so molar-heavy sets examine no tooth in more people.
- ``shap``: mean |SHAP| of a gradient-boosted classifier that predicts the full-mouth CDC/AAP level from
  the 56 tooth features (max interproximal PD and CAL per tooth), summed over a tooth's two features and
  over classes (in the spirit of Lin et al., J Dent Res 2026; our target is the 4-level CDC/AAP level, the
  fit is unweighted and the hyperparameters are ours, so rankings need not match theirs). Uses the
  libraries' own exact TreeSHAP (``pred_contribs`` / ``pred_contrib``); needs xgboost or lightgbm (extra ``[ml]``).
- ``greedy``: forward selection that directly maximises agreement (QWK) with the full-mouth level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .casedef import cdc_aap
from .evaluate import quadratic_weighted_kappa
from .exam import Exam, partial
from .teeth import ALL_SITES, INTERPROXIMAL_SITES, TEETH_FDI, Protocol

_IP = [ALL_SITES.index(s) for s in INTERPROXIMAL_SITES]


def _weights(exam: Exam) -> np.ndarray:
    return exam.info["weight"].to_numpy(dtype=float) if "weight" in exam.info else np.ones(exam.n)


def severity_scores(exam: Exam, metric: str = "mean_cal") -> pd.Series:
    """Tooth scores for the severity ranking (higher = examined first).

    metric: ``mean_cal`` | ``mean_pd`` (weighted mean of the tooth's max interproximal value) or
    ``prev_cal4`` | ``prev_pd5`` (weighted share of people with that tooth reaching the threshold).
    """
    feats = exam.tooth_features()
    w = _weights(exam)
    kind, thr = {"mean_cal": ("cal", None), "mean_pd": ("pd", None),
                 "prev_cal4": ("cal", 4.0), "prev_pd5": ("pd", 5.0)}.get(metric, (None, None))
    if kind is None:
        raise ValueError(f"unknown severity metric {metric!r}")
    scores = {}
    for t in TEETH_FDI:
        v = feats[f"{kind}_{t}"].to_numpy()
        ok = ~np.isnan(v)
        x = v[ok] if thr is None else (v[ok] >= thr).astype(float)
        scores[t] = float((w[ok] * x).sum() / w[ok].sum()) if ok.any() else float("-inf")
    return pd.Series(scores).sort_values(ascending=False, kind="stable")


def _fit_model(model: str, X: np.ndarray, y: np.ndarray, w: np.ndarray, seed: int):
    # relabel to 0..K-1 (xgboost needs contiguous labels when a level is absent)
    _, y = np.unique(y, return_inverse=True)
    n_class = int(y.max()) + 1
    if n_class < 2:
        raise ValueError("all people have the same full-mouth level; a SHAP ranking is not defined")
    if model == "xgb":
        import xgboost as xgb

        kw = {"objective": "multi:softprob", "num_class": n_class} if n_class > 2 else {"objective": "binary:logistic"}
        clf = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8,
                                colsample_bytree=0.8, tree_method="hist", random_state=seed, n_jobs=2, **kw)
        clf.fit(X, y, sample_weight=w)
        contrib = clf.get_booster().predict(xgb.DMatrix(X, missing=np.nan), pred_contribs=True)
        # shape (n, n_class, n_features + 1) for multiclass
        contrib = np.asarray(contrib)
        if contrib.ndim == 2:
            contrib = contrib[:, None, :]
        return clf, np.abs(contrib[:, :, :-1]).mean(axis=(0, 1))
    if model == "lgb":
        import lightgbm as lgb

        clf = lgb.LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=2,
                                 verbose=-1)
        clf.fit(X, y, sample_weight=w)
        contrib = np.asarray(clf.predict(X, pred_contrib=True))
        nf = X.shape[1]
        k = contrib.shape[1] // (nf + 1)
        contrib = contrib.reshape(len(X), k, nf + 1)
        return clf, np.abs(contrib[:, :, :-1]).mean(axis=(0, 1))
    raise ValueError(f"unknown model {model!r}; use 'xgb' or 'lgb'")


def shap_scores(exam: Exam, model: str = "xgb", seed: int = 0, use_weights: bool = False) -> pd.Series:
    """Tooth importance = mean |SHAP| summed over the tooth's PD and CAL features (higher first)."""
    feats = exam.tooth_features()
    y = cdc_aap(exam.pd, exam.cal)
    w = _weights(exam) if use_weights else np.ones(exam.n)
    _, imp = _fit_model(model, feats.to_numpy(), y, w / w.mean(), seed)
    s = pd.Series(imp, index=feats.columns)
    tooth = {t: float(s[f"pd_{t}"] + s[f"cal_{t}"]) for t in TEETH_FDI}
    return pd.Series(tooth).sort_values(ascending=False, kind="stable")


def greedy_order(exam: Exam, k: int = 28, use_weights: bool = False, objective: str = "qwk") -> list[int]:
    """Forward selection: add the tooth that most increases the objective.

    objective: ``qwk`` (agreement with the full-mouth CDC/AAP level) or ``sensitivity_severe``. Ties and
    undefined values (e.g. everyone at the same level) keep the fixed tooth order.
    """
    if objective not in ("qwk", "sensitivity_severe"):
        raise ValueError("objective must be 'qwk' or 'sensitivity_severe'")
    full = cdc_aap(exam.pd, exam.cal)
    w = _weights(exam) if use_weights else np.ones(exam.n)
    chosen: list[int] = []
    for _ in range(min(k, 28)):
        best, best_q = None, -np.inf
        for t in TEETH_FDI:
            if t in chosen:
                continue
            part = cdc_aap(*partial(exam, Protocol("g", [*chosen, t])))
            if objective == "qwk":
                q = quadratic_weighted_kappa(full, part, weights=w)
            else:
                sev = full == 3
                q = float((w[sev] * (part[sev] == 3)).sum() / w[sev].sum()) if sev.any() else float("nan")
            if best is None or (np.isfinite(q) and q > best_q + 1e-12):
                best, best_q = t, (q if np.isfinite(q) else -np.inf)
        chosen.append(int(best))  # type: ignore[arg-type]
    return chosen


def rank_teeth(exam: Exam, method: str = "severity", **kw) -> list[int]:
    """Full 28-tooth order for ``method`` in {'severity', 'xgb', 'lgb', 'greedy'}."""
    if method == "severity":
        return [int(t) for t in severity_scores(exam, kw.get("metric", "mean_cal")).index]
    if method in ("xgb", "lgb"):
        return [int(t) for t in shap_scores(exam, method, seed=kw.get("seed", 0)).index]
    if method == "greedy":
        return greedy_order(exam, 28, objective=kw.get("objective", "qwk"))
    raise ValueError(f"unknown ranking method {method!r}")


def top_k(order: list[int], k: int, name: str) -> Protocol:
    """Protocol made of the first ``k`` teeth of a ranking."""
    if not 1 <= k <= len(order):
        raise ValueError(f"k must be between 1 and {len(order)}")
    return Protocol(name, order[:k])


def random_protocols(k: int, n: int, seed: int = 0) -> list[Protocol]:
    """``n`` random k-tooth protocols (uniform over the 28 teeth)."""
    rng = np.random.default_rng(seed)
    return [Protocol(f"random-{i}", list(rng.choice(TEETH_FDI, size=k, replace=False))) for i in range(n)]


def jaccard(a: list[int], b: list[int]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


__all__ = ["greedy_order", "jaccard", "random_protocols", "rank_teeth", "severity_scores", "shap_scores",
           "top_k"]
