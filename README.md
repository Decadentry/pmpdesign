# pmpdesign

[![tests](https://github.com/Decadentry/pmpdesign/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/pmpdesign/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24843912.svg)](https://doi.org/10.5281/zenodo.24843912)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](pyproject.toml)

**Design and evaluate partial-mouth periodontal examination protocols** against the full-mouth CDC/AAP
reference. `pmpdesign` ranks teeth (by clinical severity, by XGBoost/LightGBM SHAP importance, or by direct
agreement maximisation), applies any tooth list to full-mouth data, and reports agreement (QWK), sensitivity,
survey-weighted prevalence and the inflation factor with design-based (jackknife) standard errors.
It ships an independent reproduction of the published external-validation values of Lin et al. (J Dent Res
2026), a temporal hold-out extension on NHANES, and a comparison with the severity-ranked protocols of
Alshihayb et al. (J Clin Periodontol 2022).

> **Research and education use only. Not a medical device.** It does not diagnose individual patients.

## Quickstart

```bash
pip install "pmpdesign[ml,figures] @ git+https://github.com/Decadentry/pmpdesign"
pmpdesign protocols                     # built-in reference protocols
pmpdesign demo                          # offline demo on synthetic exams

python scripts/download_nhanes.py data/raw     # NHANES 2009-2014 OHXPER + DEMO (public domain, ~70 MB)
pmpdesign evaluate lin2026 cpi 16,26,36,46 --nhanes data/raw --cycles H     # 2013-2014, adults 35+
pmpdesign rank --method severity --k 10 --nhanes data/raw --cycles FG
```

Your own full-mouth data: a long CSV with columns `id, tooth, site, pd, cal` (FDI teeth 11-47 without third
molars; NHANES site letters D, M, S = disto-, mid-, mesio-facial; P, L, A = disto-, mid-, mesio-lingual):

```bash
pmpdesign evaluate cpi 17,16,27,26,37,36,47,46 --csv my_exams.csv --json results.json
```

The download script and experiments live in the repository (clone it to use them); `pip install` gives the
package and CLI. Jackknife SEs need survey design columns (NHANES); for your own CSV use `--no-se` or read the
SEs from `--json` when design columns are absent.

Python:

```python
from pmpdesign import nhanes, evaluate, CPI, Protocol
exam = nhanes.load("data/raw", "H", min_age=35)
r = evaluate(exam, Protocol("molars", [16, 17, 26, 27, 36, 37, 46, 47]))
print(r["estimates"]["qwk"], r["estimates"]["inflation_factor_total"], r["jackknife_se"]["qwk"])
```

## What it does

| Part | Details |
|---|---|
| Case definitions | CDC/AAP (Eke et al. 2012), 4 levels, interproximal sites only, "not on the same tooth" = threshold met on >= 2 teeth, mild = CAL >= 3 mm on 2 teeth and (PD >= 4 mm on 2 teeth or one PD >= 5 mm site); plus the 3-level rule of the Lin et al. 2026 reproduction code (`definition="lin3"`) |
| Protocols | any FDI tooth list, optional substitutes and site restriction; built-in CPI index teeth, Ramfjord teeth with substitutes, the published Lin et al. XGB10/LGB10 lists and their 10-tooth modified Ramfjord |
| Rankings | `severity` (weighted mean tooth max interproximal CAL or PD), `xgb` / `lgb` (exact TreeSHAP from the libraries, summed over PD and CAL features and classes), `greedy` (forward selection maximising QWK) |
| Metrics | QWK (unweighted and survey-weighted), sensitivity for total / moderate+ / severe, survey-weighted prevalence, inflation factor IF = 100 x full-mouth / partial-mouth prevalence, relative bias |
| Uncertainty | delete-one-PSU jackknife (JKn) within NHANES strata; t-based CIs and p-values with design df (PSUs - strata); paired design-based differences between protocols |
| Data | NHANES 2009-2014 loader (complete periodontal exam, >= 1 tooth probed, MEC weights / number of cycles); long-CSV import |

## Method

1. **Cohort.** NHANES 2009-2010, 2011-2012 and 2013-2014 full-mouth periodontal exams (6 sites on all teeth
   except third molars), complete exam status, at least one tooth probed, adults 35+ (as in Lin et al.);
   sensitivity analysis 30+.
2. **Split.** Rankings are derived on 2009-2012 only and evaluated on the 2013-2014 temporal hold-out
   (the same split as the authors' released code).
3. **Reference.** The full-mouth CDC/AAP level from all interproximal sites of the 28 teeth. A partial-mouth
   protocol applies the same rule to the selected teeth only, so it can miss disease but never adds it
   (specificity is 1 by construction).
4. **Analysis plan** written before the hold-out evaluation: [docs/SPEC.md](docs/SPEC.md). Scripts:
   `experiments/run_nhanes.py`, `experiments/run_reproduction.py`, `experiments/make_tables.py`.

## Results

All numbers come from [`results/`](results) and are tabulated, with all CIs and tests, in
[docs/results_tables.md](docs/results_tables.md). n = 6,220 development and 3,165 hold-out adults (35+).
95% CIs and p-values use t with 15 design degrees of freedom (2013-2014: 15 strata x 2 PSUs).

**Prevalence check.** Full-mouth weighted prevalence for adults 30+ in 2009-2014 is 42.2% total and 7.8%
severe periodontitis, the same as the published national estimate (Eke et al. 2018: 42%, 7.8%).

**Reproduction of Lin et al. (2026): their 3-level rule, NHANES 2013-2014, adults 35+.**

| Protocol | weighted QWK (95% CI) | IF, any periodontitis % (95% CI) | sens. any | sens. severe |
|---|---|---|---|---|
| Published XGB10 list, **our run** | 0.841 (0.797-0.884) | 128.4 (118.9-137.9) | 77.9% | 63.1% |
| Published XGB10 list, **as reported** | 0.845 | 127.3 | 78.6% | 63.6% |
| Published LGB10 list, our run / as reported | 0.821 / 0.826 | 130.3 / - | 76.7% / 77.3% | 59.7% / 60.2% |
| CPI index teeth, our run | 0.822 (0.781-0.862) | 133.1 (122.4-143.9) | 75.1% | 63.7% |

Our values agree with the published ones within sampling error (our SE: QWK 0.020, IF 4.5); our cohort has
62 more people (3,165 vs 3,103) because inclusion steps differ slightly. In our design-based analysis the IF
difference between the published list and CPI was -4.7 points (SE 2.4; p = 0.065 with 15 df), weaker
evidence than the published P = 0.0035 (PSU bootstrap).

**Hold-out, full CDC/AAP 4-level definition, 10 teeth.** QWK is unweighted (persons).

| Protocol (FDI teeth) | QWK (95% CI) | sens. total | sens. severe | IF total % (95% CI) |
|---|---|---|---|---|
| Greedy QWK selection (17, 27, 26, 16, 43, 33, 45, 47, 37, 41) | 0.838 (0.825-0.852) | 78.8% | 64.2% | 126.9 (120.6-133.3) |
| Lin et al. 2026 published list (47, 27, 17, 26, 37, 16, 42, 46, 36, 41) | 0.807 (0.787-0.827) | 77.3% | 63.1% | 129.4 (119.8-139.0) |
| XGBoost-SHAP and LightGBM-SHAP rankings (same set: 27, 26, 47, 16, 17, 42, 46, 37, 41, 31) | 0.805 (0.784-0.826) | 76.5% | 61.5% | 130.8 (121.4-140.1) |
| Severity ranking, mean CAL (26, 47, 16, 46, 27, 17, 37, 36, 45, 35) | 0.798 (0.778-0.818) | 76.9% | 59.0% | 130.0 (122.6-137.5) |
| CPI index teeth (17, 16, 11, 26, 27, 36, 37, 31, 46, 47) | 0.762 (0.739-0.786) | 71.8% | 63.7% | 139.3 (126.7-152.0) |
| Ramfjord teeth with substitutes (6 teeth) | 0.602 (0.576-0.627) | 47.9% | 35.2% | 208.6 (190.3-227.0) |
| 500 random 10-tooth sets, mean (2.5-97.5 pct) | 0.702 (0.615-0.779) | 60.3% | 47.2% | 167.5 (141.3-205.3) |

![QWK and inflation factor against number of teeth](docs/figures/curves_holdout.png)

What this shows:

- **Data-driven 10-tooth sets beat CPI** on agreement and prevalence bias in the hold-out (published list vs
  CPI: IF -10.0 points, 95% CI -15.7 to -4.2; QWK +0.045, 0.030 to 0.059), and all of them beat random
  10-tooth sets.
- **SHAP rankings add little over a simple severity ranking** (XGBoost-SHAP vs severity: QWK +0.007, p = 0.49;
  IF +0.8, p = 0.74). **Direct greedy selection did better** (QWK +0.033 over the SHAP set, 95% CI 0.016 to
  0.050; IF difference not significant). It picks canines and premolars (43, 33, 45), so only 14 hold-out
  people had no selected tooth present, against 71-73 for the SHAP sets and CPI and 145 for the severity set.
- **The last places of SHAP rankings are unstable.** Our XGBoost-SHAP set (4-level target, unweighted fit, our
  hyperparameters) shares 9 of 10 teeth with the published list; the published tooth 36 ranked 14th for us and
  was never in our XGBoost top 10 over 30 bootstrap replicates (31 instead). Eight teeth were always selected;
  41 (63%), 43 (60%) and 31 (47%) competed for the last two places, and the same set came back in 20% of
  replicates. The authors' own documentation also notes that the tenth tooth is sensitive.
- **Severe disease is the weak point.** Every data-driven 10-tooth set and CPI missed 36-41% of severe cases
  (IF for severe 156-170%), and 23-24 of 28 teeth were needed for 90% sensitivity for severe periodontitis.
  Alshihayb et al. (2022) reported 70.1-79.4% with 8 and 90% with 14 severity-ranked teeth (adults 30+,
  2009-2014). In that same population and in-sample, our severity rankings reached 51.7% with 8 teeth and
  67.3-76.3% with 14, and even the best 14-tooth set chosen on the data itself (a greedy "oracle") reached
  80.4% (8 teeth: 58.6%). The gap must therefore come from definitions (case definition, sites, or how
  sensitivity is computed), not from the ranking; we could not check this without their full text or code.
- **Subgroup protocols were not consistently better.** Stratum-specific XGBoost-SHAP sets (4 age bands x sex,
  derived on 2009-2012) gained in men 55-64 (QWK +0.076, SE 0.022) but lost in women 35-44 (-0.087, SE 0.017)
  and women 65+ (-0.059, SE 0.028); no multiplicity adjustment. Agreement was lowest in men 55-64 and in
  adults 65+ (unified QWK about 0.70).

## Comparison with the source papers

| | Lin et al. 2026 | pmpdesign |
|---|---|---|
| Data / split | NHANES 2009-2012 development, 2013-2014 external | same cycles and split; cohort n differs by ~2% |
| Case definition | 3 levels (healthy / other / severe) | both their 3-level rule and the full 4-level CDC/AAP |
| Published XGB10, external | weighted QWK 0.845, IF 127.3% | 0.841, 128.4% (within sampling error) |
| XGB10 vs CPI, IF | P = 0.0035 (PSU bootstrap) | 3-level: p = 0.065; 4-level: p = 0.002 (jackknife, t with 15 df) |
| Extensions | - | severity and greedy baselines, random sets, k-curves, bootstrap stability, design-based CIs, 4-level definition, 30+ analysis, Alshihayb-setting check |

The code is an **independent implementation**; no code was copied from either study. Definitions were checked
against the MIT-licensed reproduction code released by Lin et al.
([LinNanzhen/Data-Driven-Tooth-Selection-Enhances-Partial-Mouth-Periodontal-Screening](https://github.com/LinNanzhen/Data-Driven-Tooth-Selection-Enhances-Partial-Mouth-Periodontal-Screening),
branch 4.5, read 4 Dec 2026), which this project gratefully acknowledges. That code was found after
[docs/SPEC.md](docs/SPEC.md) was written; the amendments are listed there. The authors did not review or endorse
this tool.

## Limitations

- NHANES 2009-2014 is a US survey without third molars; protocols may behave differently elsewhere and with
  other case definitions (for example the 2018 AAP/EFP classification, not implemented).
- Mild periodontitis fell from 8.6% (2009-2010) to 0.7% (2013-2014) of adults 35+, and total prevalence from
  50.4% to 36.4%; the 4-level hold-out QWK therefore mostly reflects none / moderate / severe agreement, and
  results may partly reflect a between-cycle shift in measurement or population. With mild merged into none
  the order of protocols was unchanged ([results/mild_merged.json](results/mild_merged.json)).
- The partial-mouth exam is simulated by sub-sampling full-mouth data; a real partial exam may differ.
- Missing index teeth count as examined-negative (no substitution) in data-driven protocols, as in the source
  code; only the Ramfjord protocol uses substitutes. People with one tooth can never meet ">= 2 teeth" rules.
- "One site with PD >= 5 mm" is applied to interproximal sites only.
- Our cohort is 2% larger than the published one; the cause was not traced. Our severity ranking only
  approximates Alshihayb et al.'s method (their exact metric is not known to us).
- The jackknife has 15 design df per hold-out; IF CIs are symmetric (not log-scale); no multiplicity
  adjustment. The stability bootstrap resamples persons, not PSUs, and changes the model seed per replicate.
- One hold-out period; no data outside the US.

## Data

NHANES files are produced by CDC/NCHS and are in the public domain; they are downloaded by
`scripts/download_nhanes.py` and never redistributed here. Please cite NCHS and follow the NCHS data-use
restrictions (no attempt to identify participants).

## Development

```bash
pip install -e ".[dev,ml,figures]"
python -m pytest -q && ruff check src tests experiments scripts conftest.py
python scripts/download_nhanes.py data/raw
python experiments/run_nhanes.py && python experiments/run_reproduction.py
python experiments/run_mild_merged.py && python experiments/make_tables.py
```

The full analysis takes about 15 minutes on two CPU cores.

## How to cite

Please cite this software and the source papers:

- Boustani Hezarani H. pmpdesign: design and evaluation of partial-mouth periodontal examination protocols
  (version 1.0.0). Decadentry; 2026. Zenodo. doi:10.5281/zenodo.24843914 (all versions: doi:10.5281/zenodo.24843912). See [CITATION.cff](CITATION.cff).
  Technical note: [docs/technical_note.pdf](docs/technical_note.pdf), on Zenodo doi:10.5281/zenodo.24843993.

- Lin N, Wang C, Shan Y, Wu Z. Data-Driven Tooth Selection Enhances Partial-Mouth Periodontal Screening.
  J Dent Res. 2026;105(13):1712-1720. doi:10.1177/00220345261432570
- Alshihayb TS, Sharma P, Dietrich T, Heaton B. Exploring periodontitis misclassification mechanisms under
  partial-mouth protocols. J Clin Periodontol. 2022;49(5):448-457. doi:10.1111/jcpe.13611
- Eke PI, Page RC, Wei L, Thornton-Evans G, Genco RJ. Update of the case definitions for population-based
  surveillance of periodontitis. J Periodontol. 2012;83(12):1449-1454. doi:10.1902/jop.2012.110664

## Licence

MIT, (c) 2026 Hossein Boustani Hezarani / Decadentry. Part of [Decadentry](https://github.com/Decadentry):
open, tested tools built from published oral-health research.
