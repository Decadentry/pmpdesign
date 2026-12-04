"""Load NHANES 2009-2014 full-mouth periodontal exams (OHXPER) with demographics and survey design.

NHANES files are produced by the US National Center for Health Statistics (CDC/NCHS) and are in the
public domain. They are downloaded by ``scripts/download_nhanes.py`` and never redistributed here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .exam import Exam
from .teeth import ALL_SITES, TEETH_UNIVERSAL

CYCLES: dict[str, str] = {"F": "2009-2010", "G": "2011-2012", "H": "2013-2014"}
MISSING_CODES = (99.0,)


def _site_array(per: pd.DataFrame, kind: str) -> np.ndarray:
    """(n, 28, 6) array for kind 'PC' (pocket depth) or 'LA' (loss of attachment)."""
    out = np.full((len(per), 28, 6), np.nan)
    for j, u in enumerate(TEETH_UNIVERSAL):
        for s, site in enumerate(ALL_SITES):
            col = f"OHX{u:02d}{kind}{site}"
            if col in per.columns:
                v = per[col].to_numpy(dtype=float).round(0)
                v[np.isin(v, MISSING_CODES)] = np.nan
                out[:, j, s] = v
    return out


def load_cycle(raw_dir: str | Path, letter: str, min_age: int = 30) -> Exam:
    """One NHANES cycle: complete periodontal exam (OHDPDSTS == 1), age >= ``min_age``, >= 1 tooth probed."""
    raw = Path(raw_dir)
    per = pd.read_sas(raw / f"OHXPER_{letter}.xpt")
    demo = pd.read_sas(raw / f"DEMO_{letter}.xpt")
    per = per[per["OHDPDSTS"].round(0) == 1].copy()
    demo = demo[["SEQN", "RIDAGEYR", "RIAGENDR", "WTMEC2YR", "SDMVSTRA", "SDMVPSU"]].copy()
    m = per.merge(demo, on="SEQN", how="inner")
    m = m[m["RIDAGEYR"] >= min_age].reset_index(drop=True)
    exam = Exam(
        _site_array(m, "PC"),
        _site_array(m, "LA"),
        pd.DataFrame(
            {
                "id": m["SEQN"].astype(int).to_numpy(),
                "cycle": CYCLES[letter],
                "age": m["RIDAGEYR"].round(0).astype(int).to_numpy(),
                "sex": m["RIAGENDR"].round(0).map({1.0: "male", 2.0: "female"}).to_numpy(),
                "weight": m["WTMEC2YR"].to_numpy(dtype=float),
                "strata": m["SDMVSTRA"].round(0).astype(int).to_numpy(),
                "psu": m["SDMVPSU"].round(0).astype(int).to_numpy(),
            }
        ),
    )
    keep = exam.present.any(axis=1)
    return exam.subset(keep)


def check_cycles(letters: str) -> str:
    """Normalise and validate cycle letters ('fgh' -> 'FGH'); raises ValueError."""
    up = str(letters).strip().upper()
    if not up or any(c not in CYCLES for c in up) or len(set(up)) != len(up):
        raise ValueError(f"cycles must be distinct letters from {''.join(CYCLES)} (got {letters!r})")
    return up


def load(raw_dir: str | Path, letters: str = "FGH", min_age: int = 30) -> Exam:
    """Concatenate cycles. Survey weights are divided by the number of cycles (NCHS guidance)."""
    letters = check_cycles(letters)
    raw = Path(raw_dir)
    missing = [f"{n}_{c}.xpt" for c in letters for n in ("OHXPER", "DEMO") if not (raw / f"{n}_{c}.xpt").exists()]
    if missing:
        raise FileNotFoundError(f"missing NHANES files in {raw}: {', '.join(missing)}")
    parts = [load_cycle(raw_dir, c, min_age) for c in letters]
    pdv = np.concatenate([p.pd for p in parts])
    cal = np.concatenate([p.cal for p in parts])
    info = pd.concat([p.info for p in parts], ignore_index=True)
    info["weight"] = info["weight"] / len(letters)
    return Exam(pdv, cal, info)


def flow(raw_dir: str | Path, letter: str, min_age: int = 30) -> dict:
    """Participant counts at each inclusion step for one cycle."""
    raw = Path(raw_dir)
    per = pd.read_sas(raw / f"OHXPER_{letter}.xpt")
    demo = pd.read_sas(raw / f"DEMO_{letter}.xpt")
    ages = demo.set_index(demo["SEQN"].astype(int))["RIDAGEYR"]
    complete = per[per["OHDPDSTS"].round(0) == 1]
    seqs = complete["SEQN"].astype(int)
    adult = seqs[ages.reindex(seqs).to_numpy() >= min_age]
    final = load_cycle(raw, letter, min_age).n
    return {
        "cycle": CYCLES[letter],
        "ohxper_records": int(len(per)),
        "exam_complete": int(len(complete)),
        f"age_{min_age}_plus": int(len(adult)),
        "with_probed_tooth": int(final),
    }


__all__ = ["CYCLES", "check_cycles", "flow", "load", "load_cycle"]
