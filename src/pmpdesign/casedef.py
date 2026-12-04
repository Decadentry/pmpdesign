"""CDC/AAP periodontitis case definitions (Eke et al. 2012) on full- or partial-mouth data.

Levels: 0 none, 1 mild, 2 moderate, 3 severe. Only interproximal sites count. "Not on the same tooth"
is implemented as: the threshold must be met on at least two different teeth.

- Severe: >=2 interproximal sites with CAL >= 6 mm (not on the same tooth) and >=1 interproximal site
  with PD >= 5 mm.
- Moderate: >=2 interproximal sites with CAL >= 4 mm (not on the same tooth), or >=2 interproximal sites
  with PD >= 5 mm (not on the same tooth).
- Mild: >=2 interproximal sites with CAL >= 3 mm (not on the same tooth) and either >=2 interproximal sites
  with PD >= 4 mm (not on the same tooth) or one interproximal site with PD >= 5 mm. (This is the common
  reading of Eke et al. 2012, also used in the Lin et al. 2026 code; a single PD >= 5 mm site without
  attachment loss is not periodontitis.)

People with a single tooth can never meet a ">= 2 teeth" criterion; they stay in the denominator, as in the
surveillance definitions.
"""

from __future__ import annotations

import numpy as np

from .teeth import ALL_SITES, INTERPROXIMAL_SITES

LEVELS: tuple[str, ...] = ("none", "mild", "moderate", "severe")
_IP = [ALL_SITES.index(s) for s in INTERPROXIMAL_SITES]


def _teeth_with(a: np.ndarray, thr: float) -> np.ndarray:
    """Number of teeth with at least one site >= thr (NaN never counts)."""
    with np.errstate(invalid="ignore"):
        hit = np.nan_to_num(a, nan=-np.inf) >= thr
    return hit.any(axis=2).sum(axis=1)


def _sites_with(a: np.ndarray, thr: float) -> np.ndarray:
    hit = np.nan_to_num(a, nan=-np.inf) >= thr
    return hit.sum(axis=(1, 2))


def cdc_aap(pd_mm: np.ndarray, cal_mm: np.ndarray) -> np.ndarray:
    """CDC/AAP level (0-3) per person from (n, 28, 6) PD/CAL arrays (NaN = not examined)."""
    pdv = np.asarray(pd_mm, dtype=float)[:, :, _IP]
    cal = np.asarray(cal_mm, dtype=float)[:, :, _IP]
    severe = (_teeth_with(cal, 6) >= 2) & (_sites_with(pdv, 5) >= 1)
    moderate = (_teeth_with(cal, 4) >= 2) | (_teeth_with(pdv, 5) >= 2)
    mild = (_teeth_with(cal, 3) >= 2) & ((_teeth_with(pdv, 4) >= 2) | (_sites_with(pdv, 5) >= 1))
    out = np.zeros(pdv.shape[0], dtype=int)
    out[mild] = 1
    out[moderate] = 2
    out[severe] = 3
    return out


def lin3(pd_mm: np.ndarray, cal_mm: np.ndarray) -> np.ndarray:
    """Three-level rule used in the reproduction code of Lin et al. (J Dent Res 2026), MIT licence:
    0 healthy, 1 other (non-severe), 2 severe.

    Severe as in CDC/AAP. "Other" = not severe and CAL >= 3 mm on >= 2 teeth and (PD >= 4 mm on >= 2 teeth
    or PD >= 5 mm at >= 1 site), counted on interproximal sites. Unlike the full CDC/AAP definition, a person
    with CAL >= 4 mm on two teeth but no PD >= 4 mm is "healthy" here. Re-implemented from the published
    rule, not copied.
    """
    pdv = np.asarray(pd_mm, dtype=float)[:, :, _IP]
    cal = np.asarray(cal_mm, dtype=float)[:, :, _IP]
    severe = (_teeth_with(cal, 6) >= 2) & (_teeth_with(pdv, 5) >= 1)
    other = ~severe & (_teeth_with(cal, 3) >= 2) & ((_teeth_with(pdv, 4) >= 2) | (_teeth_with(pdv, 5) >= 1))
    return np.where(severe, 2, np.where(other, 1, 0)).astype(int)


DEFINITIONS = {"cdc_aap": (cdc_aap, 4), "lin3": (lin3, 3)}


def classify(pd_mm: np.ndarray, cal_mm: np.ndarray, definition: str = "cdc_aap") -> np.ndarray:
    """Dispatch to a case definition by name ('cdc_aap' 4 levels or 'lin3' 3 levels)."""
    if definition not in DEFINITIONS:
        raise ValueError(f"unknown case definition {definition!r}; use one of {sorted(DEFINITIONS)}")
    return DEFINITIONS[definition][0](pd_mm, cal_mm)


__all__ = ["DEFINITIONS", "LEVELS", "cdc_aap", "classify", "lin3"]
