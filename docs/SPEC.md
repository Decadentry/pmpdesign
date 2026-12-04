# pmpdesign — specification (written before the hold-out analysis, 4 Dec 2026)

## Problem
Epidemiological surveys often probe only some teeth (partial-mouth periodontal examination, PMPE) to save
time. PMPE misses disease and biases prevalence downwards. Lin et al. (J Dent Res 2026,
doi:10.1177/00220345261432570) ranked teeth by mean |SHAP| of gradient-boosted models trained on NHANES
2009-2014 tooth features and proposed a 10-tooth protocol (FDI 47, 27, 17, 26, 37, 16, 42, 46, 36, 41;
QWK 0.85 and inflation factor 127.29% in their external validation set; lower IF than CPI, P = 0.003).
Alshihayb et al. (J Clin Periodontol 2022, doi:10.1111/jcpe.13611) ranked teeth by population clinical
severity in NHANES and reported sensitivity for severe periodontitis of 70.1-79.4% with 8 teeth and 90%
with 14 teeth. Neither paper released code (searched GitHub and the web, 4 Dec 2026).

## What we build (independent implementation; no code from either paper)
- `pmpdesign` Python package: CDC/AAP case definitions (Eke 2012) on full- or partial-mouth data, protocol
  objects (CPI, Ramfjord with substitutes, Lin 2026 list, any custom list, site restriction), NHANES
  2009-2014 loader, survey-weighted prevalence, sensitivity, QWK, inflation factor, delete-one-PSU
  jackknife standard errors and paired design-based comparisons.
- Rankings: severity (weighted mean tooth max interproximal CAL; also PD), XGBoost-SHAP and LightGBM-SHAP
  (exact TreeSHAP from the libraries), and greedy forward selection maximising QWK (a direct benchmark).
- CLI: `pmpdesign protocols | evaluate | rank | demo`; own data as long CSV.

## Data and licence
NHANES 2009-2010, 2011-2012, 2013-2014 OHXPER + DEMO (CDC/NCHS, public domain), downloaded by
`scripts/download_nhanes.py`, never redistributed. Complete periodontal exam (OHDPDSTS = 1), >= 1 tooth
probed, third molars excluded (not examined in NHANES 2009-2014).

## Pre-specified analysis
- Population: adults 35+ (as Lin et al.); sensitivity analysis 30+.
- Split: rankings derived on 2009-2012 only; temporal hold-out 2013-2014. (Lin et al.'s external set is not
  described in the abstract; the full text was not accessible to us, so we do not claim to copy their split.)
- Reference: full-mouth CDC/AAP level (none/mild/moderate/severe) from all interproximal sites of 28 teeth.
- Primary metrics on the hold-out for k = 10 teeth: QWK (unweighted persons) with full-mouth level; inflation
  factor IF = 100 x full-mouth prevalence / partial-mouth prevalence of total periodontitis (survey-weighted);
  sensitivity for total and severe periodontitis. Secondary: survey-weighted QWK, IF for moderate+ and severe,
  curves for k = 1..28, teeth needed for 90% sensitivity, 500 random 10-tooth protocols.
- Comparisons: Lin 2026 list vs CPI (IF, QWK); XGB-SHAP vs severity, greedy, LightGBM; jackknife SEs.
- Stability: bootstrap of the development set (severity 100, XGB 30, LightGBM 30 replicates): Jaccard of
  top-10 sets and per-tooth selection frequency.
- Strata: 4 age bands x sex; stratum-specific XGB-SHAP top-10 (derived on the development stratum) vs the
  unified top-10, on the hold-out stratum.

## Acceptance criteria
Tests pass on Python 3.10-3.12; ruff clean; full-mouth weighted prevalence for adults 30+ in 2009-2014
close to the published national estimate (Eke et al. 2018: 42.2% total, 7.8% severe); every number in the
README and technical note comes from `results/*.json`.

## Repository
Name `pmpdesign`. One line: "Design and evaluate partial-mouth periodontal examination protocols against
the full-mouth CDC/AAP reference on NHANES (data-driven tooth selection, survey-weighted bias,
design-based SEs)". Topics: dental-ai, oral-health, periodontitis, epidemiology, nhanes, shap,
survey-statistics, open-science, python.

Research and education use only; not a medical device.

## Amendments after the specification (4 Dec 2026, same day; recorded, not hidden)
1. The authors' reproduction code was found after this specification was written
   (github.com/LinNanzhen/Data-Driven-Tooth-Selection-Enhances-Partial-Mouth-Periodontal-Screening, MIT, branch 4.5).
   The statements above that "neither paper released code" and that Lin et al. trained on 2009-2014 are
   superseded: their tooth ranking was derived on 2009-2012 (development) and evaluated on 2013-2014 (external),
   the same split as ours. No code was copied; definitions were checked against it.
2. Added after reading that code (not pre-specified): reproduction of the published external values with the
   authors' 3-level rule (`lin3`) and survey-weighted QWK (`experiments/run_reproduction.py`); the published LGB10
   list and the 10-tooth modified Ramfjord set as extra reference protocols.
3. Changed after independent review: the CDC/AAP mild rule now requires CAL >= 3 mm on two teeth in both branches
   (common reading of Eke 2012); p-values and CIs use t with design df (PSUs - strata) instead of the normal
   distribution; an Alshihayb-setting analysis (adults 30+, 2009-2014 pooled, in-sample, including a greedy
   "oracle" that maximises severe sensitivity) was added to explain the difference from the published 14-teeth
   figure. All results were regenerated after these changes.
4. The prevalence benchmark is 42% total / 7.8% severe (Eke et al. 2018 abstract).
