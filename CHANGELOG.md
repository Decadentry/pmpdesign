# Changelog

## Unreleased
- README, CITATION.cff and technical note: Zenodo DOIs added (software 10.5281/zenodo.24843912, version 1.0.0 10.5281/zenodo.24843914; technical note 10.5281/zenodo.24843993).

## 1.0.0 - 2026-12-04
- First public release: CDC/AAP and 3-level case definitions on full- or partial-mouth data, protocol objects
  (CPI, Ramfjord, published Lin et al. 2026 lists, custom lists, substitutes, site restriction), NHANES
  2009-2014 loader, survey-weighted metrics, delete-one-PSU jackknife and paired comparisons.
- Tooth rankings: severity, XGBoost-SHAP, LightGBM-SHAP, greedy QWK; CLI `protocols`, `evaluate`, `rank`, `demo`.
- Reproduction of the published external values of Lin et al. (J Dent Res 2026) and a temporal hold-out
  analysis (2009-2012 -> 2013-2014) with k-curves, random sets, bootstrap stability, strata and a 30+ analysis.
