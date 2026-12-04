"""Check: hold-out QWK with mild merged into none (3 levels: none+mild / moderate / severe).

Writes results/mild_merged.json. Usage: python experiments/run_mild_merged.py [data/raw]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from pmpdesign import nhanes
from pmpdesign.casedef import cdc_aap
from pmpdesign.evaluate import jackknife, quadratic_weighted_kappa
from pmpdesign.exam import partial
from pmpdesign.teeth import CPI, LIN2026, RAMFJORD, Protocol

ROOT = Path(__file__).resolve().parents[1]


def merged(levels: np.ndarray) -> np.ndarray:
    return np.maximum(levels - 1, 0)


def main(raw: str = "data/raw") -> int:
    raw = str(ROOT / raw) if not Path(raw).is_absolute() else raw
    ho = nhanes.load(raw, "H", 35)
    ranks = json.loads((ROOT / "results" / "rankings.json").read_text())["top10"]
    protos = [Protocol(f"{m} top-10", ranks[m]) for m in ("greedy", "xgb", "severity")] + [LIN2026, CPI, RAMFJORD]
    full = merged(cdc_aap(ho.pd, ho.cal))
    rows = []
    for p in protos:
        part = merged(cdc_aap(*partial(ho, p)))

        def stat(w, part=part):
            return {"qwk": quadratic_weighted_kappa(full, part, 3, weights=(w > 0).astype(float))}

        rows.append({"protocol": p.name, "qwk": stat(np.ones(ho.n))["qwk"],
                     "se": jackknife(stat, ho.info)["qwk"]})
        print(rows[-1])
    (ROOT / "results" / "mild_merged.json").write_text(json.dumps(
        {"definition": "CDC/AAP with mild merged into none (3 levels)", "n": ho.n, "protocols": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
