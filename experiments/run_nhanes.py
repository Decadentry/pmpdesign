"""Pre-specified NHANES 2009-2014 analysis (docs/SPEC.md). Writes results/*.json and docs/figures/*.png.

Development data: 2009-2010 + 2011-2012. Temporal hold-out: 2013-2014. Adults aged 35+ (as in Lin et al.
2026); a 30+ sensitivity analysis follows the CDC/AAP surveillance convention.

Usage: python experiments/run_nhanes.py [data/raw]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from pmpdesign import nhanes
from pmpdesign.casedef import cdc_aap
from pmpdesign.evaluate import evaluate, paired_difference, protocol_stats
from pmpdesign.exam import Exam, partial
from pmpdesign.rank import jaccard, random_protocols, rank_teeth
from pmpdesign.teeth import CPI, LIN2026, RAMFJORD, Protocol

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
K = 10
SEED = 20261204
METHODS = ("severity", "xgb", "lgb", "greedy")
LABEL = {"severity": "Severity ranking (mean CAL)", "xgb": "XGBoost-SHAP ranking",
         "lgb": "LightGBM-SHAP ranking", "greedy": "Greedy QWK selection"}
KEYS = ("qwk", "qwk_weighted", "sensitivity_total", "sensitivity_moderate_plus", "sensitivity_severe",
        "prev_full_total", "prev_partial_total", "inflation_factor_total", "prev_full_severe",
        "prev_partial_severe", "inflation_factor_severe", "inflation_factor_moderate_plus")


def dump(name: str, obj) -> None:
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=1, default=float))
    print("wrote", name, flush=True)


def split(e: Exam) -> tuple[Exam, Exam]:
    ho = (e.info["cycle"] == "2013-2014").to_numpy()
    return e.subset(~ho), e.subset(ho)


def weighted_prev(e: Exam) -> dict:
    lv = cdc_aap(e.pd, e.cal)
    w = e.info["weight"].to_numpy()
    return {name: float((w * (lv >= t)).sum() / w.sum()) for name, t in
            (("total", 1), ("mild_only", 1), ("moderate_plus", 2), ("severe", 3))} | {
        "mild_only": float((w * (lv == 1)).sum() / w.sum()), "moderate_only": float((w * (lv == 2)).sum() / w.sum())}


def short(r: dict) -> dict:
    out = {"protocol": r["protocol"], "teeth": r["teeth"], "k": r["k"], "n": r["n"],
           "mean_teeth_examined": r["mean_teeth_examined"], "no_tooth_examined": r["no_tooth_examined"]}
    out["estimates"] = {k: r["estimates"][k] for k in KEYS}
    if "jackknife_se" in r:
        out["se"] = {k: r["jackknife_se"][k] for k in KEYS}
        out["design_df"] = r["design_df"]
    return out


def main(raw: str = "data/raw") -> int:
    t0 = time.time()
    raw = str(ROOT / raw) if not Path(raw).is_absolute() else raw
    # ---- cohort and prevalence check ---------------------------------------------------------
    e35 = nhanes.load(raw, "FGH", 35)
    e30 = nhanes.load(raw, "FGH", 30)
    dev, ho = split(e35)
    cohort = {
        "flow_35": [nhanes.flow(raw, c, 35) for c in "FGH"],
        "flow_30": [nhanes.flow(raw, c, 30) for c in "FGH"],
        "n_35": e35.n, "n_dev": dev.n, "n_holdout": ho.n, "n_30": e30.n,
        "weighted_prevalence_30_plus_2009_2014": weighted_prev(e30),
        "weighted_prevalence_35_plus_dev": weighted_prev(dev),
        "weighted_prevalence_35_plus_holdout": weighted_prev(ho),
        "mean_teeth_present_holdout": float(ho.present.sum(1).mean()),
        "unweighted_level_counts_holdout": np.bincount(cdc_aap(ho.pd, ho.cal), minlength=4).tolist(),
        "weighted_prevalence_35_plus_by_cycle": {c: weighted_prev(e35.subset((e35.info.cycle == c).to_numpy()))
                                                 for c in ("2009-2010", "2011-2012", "2013-2014")},
    }
    dump("cohort.json", cohort)

    # ---- rankings on development data ---------------------------------------------------------
    orders = {m: rank_teeth(dev, m, seed=SEED) for m in METHODS}
    orders["severity_pd"] = rank_teeth(dev, "severity", metric="mean_pd")
    dump("rankings.json", {"development_cycles": "2009-2012", "orders": orders,
                           "top10": {m: o[:K] for m, o in orders.items()},
                           "lin2026_published": list(LIN2026.teeth),
                           "jaccard_top10_vs_lin2026": {m: jaccard(o[:K], list(LIN2026.teeth))
                                                       for m, o in orders.items()}})

    # ---- bootstrap stability of the top-10 sets (development data) ------------------------------
    # persons are resampled (not PSUs) and the model seed changes per replicate, so this mixes sampling and
    # model randomness and ignores clustering (instability is, if anything, understated).
    rng = np.random.default_rng(SEED)
    stab = {}
    for m, reps in (("severity", 100), ("xgb", 30), ("lgb", 30)):
        sets = []
        for b in range(reps):
            idx = rng.integers(0, dev.n, dev.n)
            sets.append(rank_teeth(dev.subset(idx), m, seed=SEED + b)[:K])
        freq = {}
        for s in sets:
            for t in s:
                freq[t] = freq.get(t, 0) + 1
        stab[m] = {"replicates": reps,
                   "mean_jaccard_to_full_data_top10": float(np.mean([jaccard(s, orders[m][:K]) for s in sets])),
                   "share_identical_set": float(np.mean([set(s) == set(orders[m][:K]) for s in sets])),
                   "selection_frequency": {int(t): c / reps for t, c in sorted(freq.items(), key=lambda x: -x[1])}}
        print("stability", m, stab[m]["mean_jaccard_to_full_data_top10"], round(time.time() - t0), flush=True)
    dump("stability.json", stab)

    # ---- hold-out evaluation of 10-tooth protocols ---------------------------------------------
    protos = [Protocol(f"{LABEL[m]} top-{K}", orders[m][:K]) for m in METHODS]
    protos += [LIN2026, CPI, RAMFJORD]
    main_rows = [short(evaluate(ho, p)) for p in protos]
    full_ho = cdc_aap(ho.pd, ho.cal)
    w_ho = ho.info["weight"].to_numpy()
    rnd = [protocol_stats(full_ho, cdc_aap(*partial(ho, p)), w_ho) for p in random_protocols(K, 500, SEED)]
    random_summary = {k: {"mean": float(np.mean([r[k] for r in rnd])),
                          "p2.5": float(np.percentile([r[k] for r in rnd], 2.5)),
                          "p97.5": float(np.percentile([r[k] for r in rnd], 97.5))} for k in KEYS}
    dump("holdout_k10.json", {"holdout": "2013-2014", "n": ho.n, "k": K, "protocols": main_rows,
                              "random_10_tooth_500_draws": random_summary,
                              "note": "The Lin 2026 list was derived by its authors on 2009-2012 only (per their "
                                      "released code documentation), so 2013-2014 is an external test for it too."})

    # ---- paired design-based comparisons on the hold-out -------------------------------------
    pairs = []
    for a, b in ((LIN2026, CPI), (protos[1], CPI), (protos[0], CPI), (protos[1], protos[0]),
                 (protos[3], protos[1]), (protos[2], protos[1])):
        for key in ("inflation_factor_total", "qwk"):
            pairs.append(paired_difference(ho, a, b, key))
    dump("paired.json", {"method": "delete-one-PSU jackknife (JKn), normal two-sided p", "comparisons": pairs})

    # ---- curves k = 1..28 on hold-out ---------------------------------------------------------
    curves = {}
    for m in METHODS:
        curves[m] = []
        for k in range(1, 29):
            s = protocol_stats(full_ho, cdc_aap(*partial(ho, Protocol("c", orders[m][:k]))), w_ho)
            curves[m].append({"k": k, **{kk: s[kk] for kk in ("qwk", "sensitivity_total", "sensitivity_severe",
                                                                "inflation_factor_total")}})
    need = {}
    for m in METHODS:
        for key, thr in (("sensitivity_severe", 0.9), ("sensitivity_total", 0.9), ("qwk", 0.9)):
            ks = [c["k"] for c in curves[m] if c[key] >= thr]
            need.setdefault(m, {})[f"min_k_{key}_ge_{thr}"] = min(ks) if ks else None
    dump("curves.json", {"holdout": "2013-2014", "curves": curves, "teeth_needed": need})

    # ---- age x sex strata: stratum-specific vs unified XGB-SHAP protocol ------------------------
    bands = [(35, 44), (45, 54), (55, 64), (65, 200)]
    strata_rows = []
    unified = Protocol("unified", orders["xgb"][:K])
    for lo, hi in bands:
        for sex in ("male", "female"):
            sd = dev.subset(((dev.info.age >= lo) & (dev.info.age <= hi) & (dev.info.sex == sex)).to_numpy())
            sh = ho.subset(((ho.info.age >= lo) & (ho.info.age <= hi) & (ho.info.sex == sex)).to_numpy())
            spec = Protocol("stratum", rank_teeth(sd, "xgb", seed=SEED)[:K])
            ru = evaluate(sh, unified)
            rs = evaluate(sh, spec)
            d = paired_difference(sh, spec, unified, "qwk")
            strata_rows.append({"age": f"{lo}-{hi if hi < 200 else '+'}", "sex": sex, "n_dev": sd.n, "n_holdout": sh.n,
                                "stratum_teeth": list(spec.teeth),
                                "unified": {k: ru["estimates"][k] for k in ("qwk", "inflation_factor_total")},
                                "stratum_specific": {k: rs["estimates"][k] for k in ("qwk", "inflation_factor_total")},
                                "qwk_difference": d})
            print("stratum", lo, sex, round(time.time() - t0), flush=True)
    dump("strata.json", {"model": "xgb", "k": K, "rows": strata_rows})

    # ---- sensitivity: adults 30+ ------------------------------------------------------------
    dev30, ho30 = split(e30)
    o30 = {m: rank_teeth(dev30, m, seed=SEED) for m in ("severity", "xgb")}
    rows30 = [short(evaluate(ho30, p)) for p in (Protocol(f"{LABEL[m]} top-{K}", o30[m][:K]) for m in o30)]
    rows30 += [short(evaluate(ho30, p)) for p in (LIN2026, CPI, RAMFJORD)]
    dump("sensitivity_age30.json", {"n_dev": dev30.n, "n_holdout": ho30.n, "orders": o30, "protocols": rows30})

    # ---- Alshihayb et al. 2022 setting: adults 30+, 2009-2014 pooled, in-sample, severe sensitivity -----------
    from pmpdesign.rank import greedy_order

    full30 = cdc_aap(e30.pd, e30.cal)
    w30 = e30.info["weight"].to_numpy()
    orders_a = {"severity_mean_cal": rank_teeth(e30, "severity"),
                "severity_prev_cal4": rank_teeth(e30, "severity", metric="prev_cal4"),
                "greedy_severe_sensitivity_oracle": greedy_order(e30, 14, use_weights=True,
                                                                 objective="sensitivity_severe")}
    alsh = {"population": "adults 30+, NHANES 2009-2014 pooled, rankings and evaluation on the same data",
            "n": e30.n, "published": {"sensitivity_severe_8_teeth": "70.1-79.4%", "teeth_for_90pct": 14},
            "results": {}}
    for name, order in orders_a.items():
        alsh["results"][name] = {"order": order[:14]}
        for k in (8, 14):
            st_ = protocol_stats(full30, cdc_aap(*partial(e30, Protocol("a", order[:k]))), w30)
            alsh["results"][name][f"k{k}"] = {"sensitivity_severe": st_["sensitivity_severe"],
                                              "sensitivity_total": st_["sensitivity_total"]}
    dump("alshihayb_setting.json", alsh)

    figures(curves, main_rows, random_summary)
    print("done in", round(time.time() - t0), "s")
    return 0


def figures(curves: dict, rows: list[dict], rnd: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    colors = {"severity": "#1b7f79", "xgb": "#d1495b", "lgb": "#edae49", "greedy": "#30638e"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, c in curves.items():
        ks = [r["k"] for r in c]
        axes[0].plot(ks, [r["qwk"] for r in c], color=colors[m], label=LABEL[m])
        axes[1].plot(ks, [r["inflation_factor_total"] for r in c], color=colors[m], label=LABEL[m])
    for ax, key in ((axes[0], "qwk"), (axes[1], "inflation_factor_total")):
        for r, mk in zip(rows[-3:], ("*", "s", "^"), strict=True):
            ax.scatter([r["k"]], [r["estimates"][key]], marker=mk, color="black", zorder=3, label=r["protocol"])
        ax.errorbar([10], [rnd[key]["mean"]], yerr=[[rnd[key]["mean"] - rnd[key]["p2.5"]],
                    [rnd[key]["p97.5"] - rnd[key]["mean"]]], fmt="o", color="grey", capsize=3,
                    label="random 10 teeth (95% range)")
        ax.set_xlabel("teeth examined (k)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("QWK vs full-mouth CDC/AAP")
    axes[1].set_ylabel("inflation factor, total periodontitis (%)")
    axes[1].set_ylim(95, 260)
    axes[1].axhline(100, color="k", lw=0.6)
    axes[0].legend(fontsize=6.5, loc="lower right")
    fig.suptitle("NHANES 2013-2014 hold-out (rankings derived on 2009-2012), adults 35+", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "curves_holdout.png", dpi=160)
    print("wrote figure")


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
