"""Full-mouth periodontal exam data container and partial-mouth sub-sampling."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .teeth import ALL_SITES, INTERPROXIMAL_SITES, TEETH_FDI, Protocol, tooth_index


@dataclass
class Exam:
    """Full-mouth probing data for n people.

    Attributes
    ----------
    pd, cal: float arrays of shape (n, 28, 6), probing depth and clinical attachment loss in mm, teeth in
        :data:`pmpdesign.teeth.TEETH_FDI` order and sites in :data:`pmpdesign.teeth.ALL_SITES` order.
        NaN = not recorded (missing tooth or site not assessable).
    info: per-person table (same row order) with at least an ``id`` column; NHANES adds age, sex, weight,
        strata, psu and cycle.
    """

    pd: np.ndarray
    cal: np.ndarray
    info: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __post_init__(self) -> None:
        self.pd = np.asarray(self.pd, dtype=float)
        self.cal = np.asarray(self.cal, dtype=float)
        if self.pd.ndim != 3 or self.pd.shape[1:] != (28, 6):
            raise ValueError(f"pd must have shape (n, 28, 6), got {self.pd.shape}")
        if self.cal.shape != self.pd.shape:
            raise ValueError("pd and cal must have the same shape")
        if self.info is None or (len(self.info) == 0 and len(self.info.columns) == 0):
            self.info = pd.DataFrame({"id": np.arange(self.n)})
        if len(self.info) != self.n:
            raise ValueError("info must have one row per person")
        self.info = self.info.reset_index(drop=True)

    @property
    def n(self) -> int:
        return int(self.pd.shape[0])

    @property
    def present(self) -> np.ndarray:
        """(n, 28) bool: tooth has at least one recorded interproximal PD or CAL value."""
        ip = [ALL_SITES.index(s) for s in INTERPROXIMAL_SITES]
        return ~(np.isnan(self.pd[:, :, ip]).all(axis=2) & np.isnan(self.cal[:, :, ip]).all(axis=2))

    def subset(self, rows: np.ndarray | pd.Series | list) -> Exam:
        """Exam restricted to the given rows (boolean mask or integer positions)."""
        idx = np.asarray(rows)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        return Exam(self.pd[idx], self.cal[idx], self.info.iloc[idx].reset_index(drop=True))

    def tooth_features(self) -> pd.DataFrame:
        """Max interproximal PD and CAL per tooth (56 columns, NaN for missing teeth)."""
        ip = [ALL_SITES.index(s) for s in INTERPROXIMAL_SITES]
        with np.errstate(all="ignore"):
            mpd = _nanmax(self.pd[:, :, ip], axis=2)
            mcal = _nanmax(self.cal[:, :, ip], axis=2)
        cols = {}
        for j, t in enumerate(TEETH_FDI):
            cols[f"pd_{t}"] = mpd[:, j]
        for j, t in enumerate(TEETH_FDI):
            cols[f"cal_{t}"] = mcal[:, j]
        return pd.DataFrame(cols)

    @classmethod
    def from_long(cls, df: pd.DataFrame, max_mm: float = 20.0) -> Exam:
        """Build from a long table with columns id, tooth (FDI), site (D/M/S/P/L/A), pd, cal.

        Site letters follow NHANES: D disto-facial, M mid-facial, S mesio-facial, P disto-lingual,
        L mid-lingual, A mesio-lingual. Empty pd/cal cells mean "not recorded". ValueError is raised for third
        molars, unknown sites, blank ids, duplicate (id, tooth, site) rows, non-numeric or out-of-range values
        (outside 0..max_mm; CAL may be negative down to -5 mm for gingival overgrowth), and when no
        person has any recorded value. People without any recorded value are dropped with a warning.
        """
        need = {"id", "tooth", "site", "pd", "cal"}
        missing = need - set(df.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)} (need id, tooth, site, pd, cal)")
        if df["id"].isna().any() or (df["id"].astype(str).str.strip() == "").any():
            raise ValueError("blank id in some rows")
        key = df[["id", "tooth", "site"]].astype(str).apply(lambda c: c.str.upper())
        if key.duplicated().any():
            first = key[key.duplicated()].iloc[0].tolist()
            raise ValueError(f"duplicate (id, tooth, site) row, e.g. {first}")
        ids = pd.unique(df["id"])
        pos = {v: i for i, v in enumerate(ids)}
        pdv = np.full((len(ids), 28, 6), np.nan)
        cal = np.full_like(pdv, np.nan)
        for row in df.itertuples(index=False):
            site = str(row.site).upper()
            if site not in ALL_SITES:
                raise ValueError(f"unknown site {row.site!r}; use one of {ALL_SITES}")
            tooth = _num(row.tooth)
            if not np.isfinite(tooth) or tooth != int(tooth):
                raise ValueError(f"tooth {row.tooth!r} is not an integer FDI number")
            i, j, s = pos[row.id], tooth_index(int(tooth)), ALL_SITES.index(site)
            for arr, val, name, lo in ((pdv, row.pd, "pd", 0.0), (cal, row.cal, "cal", -5.0)):
                v = _num(val)
                if np.isnan(v) and not _blank(val):
                    raise ValueError(f"non-numeric {name} value {val!r} (id {row.id}, tooth {tooth:.0f}, site {site})")
                if np.isfinite(v) and not lo <= v <= max_mm:
                    raise ValueError(f"{name} value {v} out of range {lo}..{max_mm} mm (id {row.id})")
                arr[i, j, s] = v
        exam = cls(pdv, cal, pd.DataFrame({"id": ids}))
        keep = exam.present.any(axis=1)
        if not keep.any():
            raise ValueError("no recorded interproximal PD or CAL values")
        if not keep.all():
            warnings.warn(f"dropped {int((~keep).sum())} people without any recorded interproximal value",
                          UserWarning, stacklevel=2)
            exam = exam.subset(keep)
        return exam


def _blank(x: object) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x)) or (isinstance(x, str) and x.strip() == "")


def _num(x: object) -> float:
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    return v


def _nanmax(a: np.ndarray, axis: int) -> np.ndarray:
    allnan = np.isnan(a).all(axis=axis)
    out = np.where(allnan, -np.inf, np.nanmax(np.where(np.isnan(a), -np.inf, a), axis=axis))
    return np.where(allnan, np.nan, out)


def selected_teeth_mask(exam: Exam, protocol: Protocol) -> np.ndarray:
    """(n, 28) bool mask of teeth examined under ``protocol`` for each person.

    An index tooth is examined if present; if it is missing and has a substitute that is present and not
    itself an index tooth, the substitute is examined instead.
    """
    present = exam.present
    mask = np.zeros_like(present)
    for t in protocol.teeth:
        j = tooth_index(t)
        mask[:, j] = present[:, j]
        sub = protocol.substitutes.get(t)
        if sub is not None and sub not in protocol.teeth:
            js = tooth_index(sub)
            mask[:, js] |= ~present[:, j] & present[:, js]
    return mask


def partial(exam: Exam, protocol: Protocol) -> tuple[np.ndarray, np.ndarray]:
    """PD and CAL arrays with everything outside the protocol's teeth/sites set to NaN."""
    mask = selected_teeth_mask(exam, protocol)
    site_keep = np.array([s in protocol.sites for s in ALL_SITES])
    keep = mask[:, :, None] & site_keep[None, None, :]
    return np.where(keep, exam.pd, np.nan), np.where(keep, exam.cal, np.nan)


__all__ = ["Exam", "partial", "selected_teeth_mask"]
