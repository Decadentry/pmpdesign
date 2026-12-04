"""Reproduction check against the published external-validation values of Lin et al. (J Dent Res 2026).

Uses the authors' three-level rule (``lin3``), survey-weighted QWK, NHANES 2013-2014 adults 35+, and the four
fixed protocols released with their MIT reproduction code (XGB10, LGB10, CPI, 10-tooth modified Ramfjord).
Writes results/reproduction.json. Usage: python experiments/run_reproduction.py [data/raw]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pmpdesign import nhanes
from pmpdesign.evaluate import evaluate, paired_difference
from pmpdesign.teeth import CPI, LIN2026, LIN2026_LGB, RAMFJORD10

ROOT = Path(__file__).resolve().parents[1]
#: Values stated in the authors' repository README / docs (branch 4.5, read 4 Dec 2026) and the abstract.
PUBLISHED = {
    "n_external": 3103,
    "XGB10": {"qwk_weighted": 0.84537, "inflation_factor_total": 127.294, "sensitivity_total": 0.7856,
              "sensitivity_severe": 0.6360, "p_if_vs_cpi": 0.0035},
    "LGB10": {"qwk_weighted": 0.82553, "sensitivity_total": 0.7732, "sensitivity_severe": 0.6020},
}
KEYS = ("qwk", "qwk_weighted", "sensitivity_total", "sensitivity_severe", "prev_full_total",
        "prev_partial_total", "inflation_factor_total", "prev_full_severe", "inflation_factor_severe")


def main(raw: str = "data/raw") -> int:
    raw = str(ROOT / raw) if not Path(raw).is_absolute() else raw
    ho = nhanes.load(raw, "H", 35)
    rows = []
    for p in (LIN2026, LIN2026_LGB, CPI, RAMFJORD10):
        r = evaluate(ho, p, definition="lin3")
        rows.append({"protocol": p.name, "teeth": list(p.teeth),
                     "estimates": {k: r["estimates"][k] for k in KEYS},
                     "se": {k: r["jackknife_se"][k] for k in KEYS}, "design_df": r["design_df"]})
    pairs = [paired_difference(ho, LIN2026, CPI, k, definition="lin3")
             for k in ("inflation_factor_total", "qwk_weighted", "sensitivity_severe")]
    out = {"definition": "lin3 (healthy / other / severe)", "cohort": "NHANES 2013-2014, age 35+",
           "n": ho.n, "published": PUBLISHED, "protocols": rows, "paired_xgb10_vs_cpi": pairs,
           "note": f"Our cohort is n = {ho.n} vs 3,103 in the paper (inclusion steps differ slightly; see README)."}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "reproduction.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(r["protocol"], {k: round(v, 4) for k, v in r["estimates"].items()})
    for p in pairs:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
