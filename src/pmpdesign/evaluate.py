"""Agreement and prevalence-bias metrics for partial-mouth protocols against the full-mouth reference.

All prevalence figures can be survey-weighted (NHANES MEC weights). Design-based standard errors use the
delete-one-PSU jackknife (JKn) within strata, which needs columns ``weight``, ``strata`` and ``psu``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

from .casedef import DEFINITIONS, classify
from .exam import Exam, partial, selected_teeth_mask
from .teeth import Protocol


def quadratic_weighted_kappa(a: np.ndarray, b: np.ndarray, n_levels: int = 4,
                             weights: np.ndarray | None = None) -> float:
    """Cohen's kappa with quadratic weights for ordinal labels 0..n_levels-1 (optionally case-weighted)."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    obs = np.zeros((n_levels, n_levels))
    np.add.at(obs, (a, b), w)
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    i, j = np.indices((n_levels, n_levels))
    d = (i - j) ** 2 / (n_levels - 1) ** 2
    den = (d * exp).sum()
    if den == 0:
        return float("nan")
    return float(1 - (d * obs).sum() / den)


def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    return float((w * x).sum() / w.sum()) if w.sum() > 0 else float("nan")


def protocol_stats(full: np.ndarray, part: np.ndarray, w: np.ndarray, n_levels: int = 4) -> dict[str, float]:
    """Point estimates comparing partial-mouth levels ``part`` with full-mouth levels ``full``.

    With 4 levels (CDC/AAP) positives are total (>=1), moderate_plus (>=2) and severe (3). With 3 levels
    (``lin3``) total is >=1 and severe is 2; moderate_plus is then the same as severe.
    """
    out: dict[str, float] = {
        # unweighted kappa over the people still in the sample (a jackknife replicate zeroes a PSU)
        "qwk": quadratic_weighted_kappa(full, part, n_levels, weights=(w > 0).astype(float)),
        "qwk_weighted": quadratic_weighted_kappa(full, part, n_levels, weights=w),
        "exact_agreement": _wmean((full == part).astype(float), w),
    }
    thresholds = (("total", 1), ("moderate_plus", 2), ("severe", 3)) if n_levels == 4 else \
        (("total", 1), ("moderate_plus", n_levels - 1), ("severe", n_levels - 1))
    for name, thr in thresholds:
        f = (full >= thr).astype(float)
        p = (part >= thr).astype(float)
        pf, pp = _wmean(f, w), _wmean(p, w)
        out[f"prev_full_{name}"] = pf
        out[f"prev_partial_{name}"] = pp
        out[f"sensitivity_{name}"] = _wmean(p[f == 1], w[f == 1]) if f.any() else float("nan")
        out[f"specificity_{name}"] = _wmean(1 - p[f == 0], w[f == 0]) if (f == 0).any() else float("nan")
        out[f"inflation_factor_{name}"] = 100 * pf / pp if pp > 0 else float("inf")
        out[f"relative_bias_{name}"] = 100 * (pp - pf) / pf if pf > 0 else float("nan")
    return out


def jackknife(stat: Callable[[np.ndarray], dict[str, float]], info: pd.DataFrame) -> dict[str, float]:
    """Delete-one-PSU jackknife (JKn) standard errors for every key of ``stat(weights)``.

    ``stat`` receives a weight vector; for each replicate the PSU's weights are zeroed and the other PSUs
    in its stratum are scaled by n_h / (n_h - 1).
    """
    w = info["weight"].to_numpy(dtype=float)
    full = stat(w)
    var = {k: 0.0 for k in full}
    bad: set[str] = set()
    used = 0
    for h, g in info.groupby("strata"):
        psus = np.unique(g["psu"])
        nh = len(psus)
        if nh < 2:
            warnings.warn(f"stratum {h} has a single PSU; it contributes no variance (SEs may be too small)",
                          RuntimeWarning, stacklevel=2)
            continue
        used += 1
        in_h = (info["strata"] == h).to_numpy()
        for p in psus:
            wr = w.copy()
            drop = in_h & (info["psu"] == p).to_numpy()
            wr[drop] = 0.0
            wr[in_h & ~drop] *= nh / (nh - 1)
            rep = stat(wr)
            for k in full:
                if np.isfinite(rep[k]) and np.isfinite(full[k]):
                    var[k] += (nh - 1) / nh * (rep[k] - full[k]) ** 2
                else:
                    bad.add(k)
    # undefined when no stratum has 2+ PSUs or when any replicate (or the estimate) is not finite
    return {k: float("nan") if (k in bad or used == 0) else float(np.sqrt(v)) for k, v in var.items()}


def design_df(info: pd.DataFrame) -> int:
    """Design degrees of freedom: number of PSUs minus number of strata (strata with 2+ PSUs)."""
    if not {"strata", "psu"} <= set(info.columns):
        return 0
    counts = info.groupby("strata")["psu"].nunique()
    counts = counts[counts >= 2]
    return int(counts.sum() - len(counts))


def t_quantile(df: int, q: float = 0.975) -> float:
    """Student t quantile (normal if df <= 0 or scipy is missing)."""
    if df <= 0:
        return 1.959963984540054
    from scipy import stats

    return float(stats.t.ppf(q, df))


def evaluate(exam: Exam, protocol: Protocol, design_se: bool = True, definition: str = "cdc_aap") -> dict:
    """Evaluate one protocol on an :class:`Exam`; returns estimates, SEs and descriptive counts."""
    nl = DEFINITIONS[definition][1] if definition in DEFINITIONS else 0
    full = classify(exam.pd, exam.cal, definition)
    part = classify(*partial(exam, protocol), definition)
    w = exam.info["weight"].to_numpy(dtype=float) if "weight" in exam.info else np.ones(exam.n)
    est = protocol_stats(full, part, w, nl)
    res: dict = {
        "protocol": protocol.name,
        "definition": definition,
        "teeth": list(protocol.teeth),
        "k": protocol.k,
        "n": exam.n,
        "mean_teeth_examined": float(selected_teeth_mask(exam, protocol).sum(1).mean()),
        "no_tooth_examined": int((selected_teeth_mask(exam, protocol).sum(1) == 0).sum()),
        "estimates": est,
    }
    if design_se and {"weight", "strata", "psu"} <= set(exam.info.columns):
        res["jackknife_se"] = jackknife(lambda ww: protocol_stats(full, part, ww, nl), exam.info)
        res["design_df"] = design_df(exam.info)
    return res


def paired_difference(exam: Exam, a: Protocol, b: Protocol, key: str, definition: str = "cdc_aap") -> dict:
    """Design-based difference ``key(a) - key(b)`` with jackknife SE and a two-sided t p-value.

    Degrees of freedom = PSUs - strata (about 15 for one NHANES cycle).
    """
    from scipy import stats

    if not {"weight", "strata", "psu"} <= set(exam.info.columns):
        raise ValueError("paired_difference needs weight, strata and psu columns (survey design)")
    nl = DEFINITIONS[definition][1] if definition in DEFINITIONS else 0
    full = classify(exam.pd, exam.cal, definition)
    pa = classify(*partial(exam, a), definition)
    pb = classify(*partial(exam, b), definition)

    def stat(w: np.ndarray) -> dict[str, float]:
        return {"diff": protocol_stats(full, pa, w, nl)[key] - protocol_stats(full, pb, w, nl)[key]}

    w = exam.info["weight"].to_numpy(dtype=float)
    d = stat(w)["diff"]
    se = jackknife(stat, exam.info)["diff"]
    df = design_df(exam.info)
    t = d / se if (np.isfinite(se) and se > 0) else float("nan")
    p = float(2 * stats.t.sf(abs(t), df)) if (np.isfinite(t) and df > 0) else float("nan")
    tq = t_quantile(df)
    return {"key": key, "definition": definition, "a": a.name, "b": b.name, "difference": float(d), "se": float(se),
            "df": df, "t": float(t), "p_value": p, "ci_low": float(d - tq * se), "ci_high": float(d + tq * se)}


__all__ = ["design_df", "evaluate", "jackknife", "paired_difference", "protocol_stats", "quadratic_weighted_kappa",
           "t_quantile"]
