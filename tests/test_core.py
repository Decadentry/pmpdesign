import numpy as np
import pandas as pd
import pytest

from pmpdesign.casedef import cdc_aap
from pmpdesign.evaluate import evaluate, jackknife, paired_difference, protocol_stats, quadratic_weighted_kappa
from pmpdesign.exam import Exam, partial, selected_teeth_mask
from pmpdesign.synthetic import make_exams
from pmpdesign.teeth import (
    CPI,
    FDI_TO_UNIVERSAL,
    LIN2026,
    RAMFJORD,
    TEETH_FDI,
    UNIVERSAL_TO_FDI,
    Protocol,
    parse_teeth,
    tooth_index,
)

SITES = "DMSPLA"


def blank(n=1):
    pdv = np.full((n, 28, 6), 2.0)
    cal = np.full((n, 28, 6), 1.0)
    return pdv, cal


def setv(a, person, tooth, site, value):
    a[person, tooth_index(tooth), SITES.index(site)] = value


# ---- numbering -------------------------------------------------------------------------------
def test_universal_fdi_map():
    assert UNIVERSAL_TO_FDI[2] == 17 and UNIVERSAL_TO_FDI[8] == 11 and UNIVERSAL_TO_FDI[9] == 21
    assert UNIVERSAL_TO_FDI[15] == 27 and UNIVERSAL_TO_FDI[18] == 37 and UNIVERSAL_TO_FDI[24] == 31
    assert UNIVERSAL_TO_FDI[25] == 41 and UNIVERSAL_TO_FDI[31] == 47
    assert FDI_TO_UNIVERSAL[36] == 19 and len(TEETH_FDI) == 28


@pytest.mark.parametrize("bad", ["18", "48", "11,11", "", "a,b", "16;99"])
def test_parse_teeth_rejects(bad):
    with pytest.raises(ValueError):
        parse_teeth(bad)


def test_parse_teeth_ok():
    assert parse_teeth("16, 26;36 46") == (16, 26, 36, 46)


def test_protocol_validation():
    with pytest.raises(ValueError):
        Protocol("x", [16], substitutes={26: 27})
    with pytest.raises(ValueError):
        Protocol("x", [16], sites=["Q"])
    assert LIN2026.k == 10 and CPI.k == 10 and RAMFJORD.k == 6


# ---- case definition ---------------------------------------------------------------------------
def test_none():
    pdv, cal = blank()
    assert cdc_aap(pdv, cal)[0] == 0


def test_severe_requires_two_teeth():
    pdv, cal = blank(2)
    # person 0: two CAL>=6 sites on the SAME tooth + PD 5 -> not severe (moderate via CAL>=4? same tooth -> no)
    setv(cal, 0, 16, "D", 6)
    setv(cal, 0, 16, "S", 6)
    setv(pdv, 0, 16, "D", 5)
    # person 1: CAL>=6 on two teeth + PD 5 -> severe
    setv(cal, 1, 16, "D", 6)
    setv(cal, 1, 26, "D", 6)
    setv(pdv, 1, 26, "D", 5)
    lv = cdc_aap(pdv, cal)
    assert lv[0] == 0  # CAL >= 3 on one tooth only -> not even mild
    assert lv[1] == 3


def test_moderate_and_mild():
    pdv, cal = blank(3)
    setv(cal, 0, 16, "D", 4)
    setv(cal, 0, 36, "A", 4)  # CAL>=4 on two teeth -> moderate
    setv(pdv, 1, 16, "P", 4)
    setv(pdv, 1, 46, "P", 4)
    setv(cal, 1, 16, "P", 3)
    setv(cal, 1, 46, "P", 3)  # mild
    setv(pdv, 2, 16, "M", 6)  # mid-facial site is not interproximal -> ignored
    setv(cal, 2, 16, "M", 7)
    assert list(cdc_aap(pdv, cal)) == [2, 1, 0]


def test_nan_never_counts():
    pdv, cal = blank()
    pdv[:] = np.nan
    cal[:] = np.nan
    assert cdc_aap(pdv, cal)[0] == 0


# ---- partial mouth -----------------------------------------------------------------------------
def test_partial_never_exceeds_full():
    ex = make_exams(300, seed=1)
    full = cdc_aap(ex.pd, ex.cal)
    for p in (CPI, RAMFJORD, LIN2026, Protocol("one", [31])):
        assert (cdc_aap(*partial(ex, p)) <= full).all()


def test_full_mouth_protocol_is_identity():
    ex = make_exams(200, seed=2)
    p = Protocol("all", TEETH_FDI)
    assert (cdc_aap(*partial(ex, p)) == cdc_aap(ex.pd, ex.cal)).all()
    r = evaluate(ex, p, design_se=False)["estimates"]
    assert r["qwk"] == pytest.approx(1.0) and r["inflation_factor_total"] == pytest.approx(100.0)


def test_substitution():
    pdv, cal = blank(2)
    pdv[0, tooth_index(16)] = np.nan
    cal[0, tooth_index(16)] = np.nan
    ex = Exam(pdv, cal)
    m = selected_teeth_mask(ex, RAMFJORD)
    assert m[0, tooth_index(17)] and not m[0, tooth_index(16)]
    assert m[1, tooth_index(16)] and not m[1, tooth_index(17)]


def test_site_restriction():
    pdv, cal = blank()
    setv(cal, 0, 16, "P", 6)
    setv(cal, 0, 26, "P", 6)
    setv(pdv, 0, 26, "P", 5)
    ex = Exam(pdv, cal)
    facial_only = Protocol("facial", [16, 26], sites=["D", "S"])
    assert cdc_aap(*partial(ex, facial_only))[0] == 0
    assert cdc_aap(*partial(ex, Protocol("ip", [16, 26])))[0] == 3


# ---- metrics -------------------------------------------------------------------------------
def test_qwk_matches_sklearn():
    skm = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 400)
    b = np.clip(a + rng.integers(-1, 2, 400), 0, 3)
    assert quadratic_weighted_kappa(a, b) == pytest.approx(skm.cohen_kappa_score(a, b, weights="quadratic"))
    w = rng.uniform(0.2, 3, 400)
    assert quadratic_weighted_kappa(a, b, weights=w) == pytest.approx(
        skm.cohen_kappa_score(a, b, weights="quadratic", sample_weight=w))


def test_protocol_stats_hand_example():
    full = np.array([0, 1, 2, 3, 3, 0])
    part = np.array([0, 0, 2, 2, 3, 0])
    s = protocol_stats(full, part, np.ones(6))
    assert s["prev_full_total"] == pytest.approx(4 / 6)
    assert s["prev_partial_total"] == pytest.approx(3 / 6)
    assert s["inflation_factor_total"] == pytest.approx(100 * 4 / 3)
    assert s["sensitivity_severe"] == pytest.approx(0.5)
    assert s["specificity_total"] == pytest.approx(1.0)


def test_jackknife_mean_matches_formula():
    rng = np.random.default_rng(3)
    n = 400
    info = pd.DataFrame({"weight": np.ones(n), "strata": np.repeat([1, 2], n // 2),
                         "psu": np.tile([1, 2, 3, 4], n // 4)})
    x = rng.normal(size=n)
    se = jackknife(lambda w: {"m": float((w * x).sum() / w.sum())}, info)["m"]
    # JKn SE should be finite and of the order of the PSU-level standard error
    assert 0 < se < 0.2


def test_evaluate_and_paired():
    ex = make_exams(400, seed=4)
    r = evaluate(ex, CPI)
    assert "jackknife_se" in r and r["jackknife_se"]["qwk"] >= 0
    d = paired_difference(ex, CPI, RAMFJORD, "inflation_factor_total")
    assert d["difference"] < 0 and 0 <= d["p_value"] <= 1


def test_from_long_roundtrip():
    rows = [{"id": "a", "tooth": 16, "site": "D", "pd": 5, "cal": 6},
            {"id": "a", "tooth": 26, "site": "s", "pd": 4, "cal": 6},
            {"id": "b", "tooth": 31, "site": "A", "pd": "", "cal": 2}]
    ex = Exam.from_long(pd.DataFrame(rows))
    assert ex.n == 2 and ex.present[0].sum() == 2 and ex.present[1].sum() == 1
    assert cdc_aap(ex.pd, ex.cal)[0] == 3
    with pytest.raises(ValueError):
        Exam.from_long(pd.DataFrame([{"id": 1, "tooth": 18, "site": "D", "pd": 2, "cal": 1}]))
    with pytest.raises(ValueError):
        Exam.from_long(pd.DataFrame([{"id": 1, "tooth": 16, "site": "X", "pd": 2, "cal": 1}]))
    with pytest.raises(ValueError):
        Exam.from_long(pd.DataFrame([{"id": 1, "tooth": 16}]))


def test_exam_shape_checks():
    with pytest.raises(ValueError):
        Exam(np.zeros((2, 32, 6)), np.zeros((2, 32, 6)))
    with pytest.raises(ValueError):
        Exam(np.zeros((2, 28, 6)), np.zeros((3, 28, 6)))


def test_unweighted_qwk_has_jackknife_se():
    ex = make_exams(400, seed=6)
    r = evaluate(ex, CPI)
    assert r["jackknife_se"]["qwk"] > 0
    d = paired_difference(ex, CPI, RAMFJORD, "qwk")
    assert np.isfinite(d["p_value"])


def test_lin3_rule():
    from pmpdesign.casedef import classify, lin3

    pdv, cal = blank(2)
    setv(cal, 0, 16, "D", 4)
    setv(cal, 0, 36, "A", 4)  # CDC/AAP moderate, but no PD >= 4 -> healthy under lin3
    setv(cal, 1, 16, "D", 6)
    setv(cal, 1, 26, "D", 6)
    setv(pdv, 1, 26, "D", 5)
    assert list(lin3(pdv, cal)) == [0, 2]
    assert list(classify(pdv, cal, "cdc_aap")) == [2, 3]
    with pytest.raises(ValueError):
        classify(pdv, cal, "nope")


def test_mild_needs_attachment_loss():
    pdv, cal = blank(2)
    setv(pdv, 0, 16, "D", 5)  # one deep pocket, no CAL >= 3 on two teeth -> none
    setv(pdv, 1, 16, "D", 5)
    setv(cal, 1, 16, "D", 3)
    setv(cal, 1, 26, "D", 3)  # CAL >= 3 on two teeth + one PD >= 5 site -> mild
    assert list(cdc_aap(pdv, cal)) == [0, 1]


@pytest.mark.parametrize("rows, msg", [
    ([{"id": 1, "tooth": 16, "site": "D", "pd": "5mm", "cal": 6}], "non-numeric"),
    ([{"id": 1, "tooth": 16, "site": "D", "pd": 5, "cal": 6}, {"id": 1, "tooth": 16, "site": "d", "pd": 2, "cal": 1}],
     "duplicate"),
    ([{"id": None, "tooth": 16, "site": "D", "pd": 5, "cal": 6}], "blank id"),
    ([{"id": 1, "tooth": 16, "site": "D", "pd": 500, "cal": 6}], "out of range"),
    ([{"id": 1, "tooth": 16.7, "site": "D", "pd": 5, "cal": 6}], "integer"),
    ([{"id": 1, "tooth": 16, "site": "D", "pd": "", "cal": ""}], "no recorded"),
])
def test_from_long_validation(rows, msg):
    with pytest.raises(ValueError, match=msg):
        Exam.from_long(pd.DataFrame(rows))


def test_from_long_drops_empty_people():
    rows = [{"id": 1, "tooth": 16, "site": "D", "pd": 5, "cal": 6},
            {"id": 2, "tooth": 16, "site": "D", "pd": "", "cal": ""}]
    with pytest.warns(UserWarning, match="dropped 1"):
        ex = Exam.from_long(pd.DataFrame(rows))
    assert ex.n == 1


def test_jackknife_undefined_cases():
    ex = make_exams(200, seed=7, psu_per_stratum=1)
    with pytest.warns(RuntimeWarning, match="single PSU"):
        r = evaluate(ex, CPI)
    assert np.isnan(r["jackknife_se"]["qwk"])
    ex2 = make_exams(60, seed=8)
    r2 = evaluate(ex2, Protocol("one", [11]))
    if not np.isfinite(r2["estimates"]["inflation_factor_severe"]):
        assert np.isnan(r2["jackknife_se"]["inflation_factor_severe"])


def test_paired_difference_needs_design():
    ex = make_exams(100, seed=9)
    ex.info = ex.info.drop(columns=["psu"])
    with pytest.raises(ValueError):
        paired_difference(ex, CPI, RAMFJORD, "qwk")


def test_paired_difference_t_df():
    ex = make_exams(400, seed=10)
    d = paired_difference(ex, CPI, RAMFJORD, "qwk")
    assert d["df"] == 4 and d["ci_low"] < d["difference"] < d["ci_high"]
