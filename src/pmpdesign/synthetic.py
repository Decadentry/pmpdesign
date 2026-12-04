"""Synthetic full-mouth exams for tests and the offline demo (no real people)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .exam import Exam
from .teeth import TEETH_FDI

# Molars and lower incisors carry more disease in the generator, as commonly reported.
_TOOTH_RISK = np.array([1.6 if t % 10 in (6, 7) else 1.3 if t in (31, 32, 41, 42) else 1.0 for t in TEETH_FDI])


def make_exams(n: int = 500, seed: int = 0, n_strata: int = 4, psu_per_stratum: int = 2) -> Exam:
    """Random exams with person-level disease propensity, tooth-level risk and missing teeth."""
    rng = np.random.default_rng(seed)
    person = rng.gamma(shape=1.2, scale=0.45, size=n)
    lam = person[:, None] * _TOOTH_RISK[None, :]
    base_cal = rng.poisson(lam[:, :, None] * np.ones(6)[None, None, :]) + rng.integers(0, 2, (n, 28, 6))
    recession = rng.integers(0, 2, (n, 28, 6))
    pdv = np.clip(base_cal - recession + 1 + rng.integers(0, 2, (n, 28, 6)), 1, 12).astype(float)
    cal = np.clip(base_cal, 0, 15).astype(float)
    missing = rng.random((n, 28)) < np.clip(0.03 * _TOOTH_RISK * (1 + person[:, None]), 0, 0.6)
    pdv[missing] = np.nan
    cal[missing] = np.nan
    all_missing = missing.all(axis=1)
    pdv[all_missing, 0, :] = 2.0
    cal[all_missing, 0, :] = 1.0
    strata = rng.integers(1, n_strata + 1, n)
    info = pd.DataFrame({
        "id": np.arange(1, n + 1),
        "age": rng.integers(35, 81, n),
        "sex": rng.choice(["male", "female"], n),
        "weight": rng.uniform(0.5, 2.0, n),
        "strata": strata,
        "psu": rng.integers(1, psu_per_stratum + 1, n),
    })
    return Exam(pdv, cal, info)


__all__ = ["make_exams"]
