import numpy as np
import pandas as pd
import pytest

from pmpdesign import cli, nhanes
from pmpdesign.casedef import cdc_aap
from pmpdesign.evaluate import quadratic_weighted_kappa
from pmpdesign.exam import partial
from pmpdesign.rank import greedy_order, jaccard, random_protocols, rank_teeth, severity_scores, shap_scores, top_k
from pmpdesign.synthetic import make_exams
from pmpdesign.teeth import TEETH_FDI, TEETH_UNIVERSAL, Protocol


@pytest.fixture(scope="module")
def ex():
    return make_exams(400, seed=5)


def test_severity_ranking_prefers_molars(ex):
    s = severity_scores(ex)
    assert len(s) == 28 and set(s.index) == set(TEETH_FDI)
    assert all(t % 10 in (6, 7) for t in list(s.index)[:4])
    with pytest.raises(ValueError):
        severity_scores(ex, "nonsense")
    for m in ("mean_pd", "prev_cal4", "prev_pd5"):
        assert len(severity_scores(ex, m)) == 28


@pytest.mark.parametrize("model", ["xgb", "lgb"])
def test_shap_ranking(ex, model):
    pytest.importorskip({"xgb": "xgboost", "lgb": "lightgbm"}[model])
    s = shap_scores(ex, model)
    assert len(s) == 28 and (s >= 0).all()


def test_greedy_is_monotone(ex):
    order = greedy_order(ex, 4)
    full = cdc_aap(ex.pd, ex.cal)
    qs = [quadratic_weighted_kappa(full, cdc_aap(*partial(ex, Protocol("g", order[:k])))) for k in range(1, 5)]
    assert all(b >= a - 1e-9 for a, b in zip(qs, qs[1:], strict=False))


def test_rank_dispatch_and_helpers(ex):
    order = rank_teeth(ex, "severity")
    assert len(order) == 28
    assert top_k(order, 5, "t").k == 5
    with pytest.raises(ValueError):
        top_k(order, 0, "t")
    with pytest.raises(ValueError):
        rank_teeth(ex, "magic")
    rp = random_protocols(10, 3, seed=1)
    assert len(rp) == 3 and all(p.k == 10 for p in rp)
    assert jaccard([1, 2], [2, 3]) == pytest.approx(1 / 3)


def test_site_array_from_columns():
    cols = {"SEQN": [1.0, 2.0]}
    for u in TEETH_UNIVERSAL:
        for s in "DMSPLA":
            cols[f"OHX{u:02d}PC{s}"] = [2.0, 99.0]
    a = nhanes._site_array(pd.DataFrame(cols), "PC")
    assert a.shape == (2, 28, 6) and np.all(a[0] == 2) and np.isnan(a[1]).all()


def test_cli_protocols_and_demo(capsys):
    assert cli.main(["protocols"]) == 0
    assert "lin2026" in capsys.readouterr().out
    assert cli.main(["demo", "--n", "150"]) == 0
    assert "Research and education use only" in capsys.readouterr().out


def test_cli_evaluate_synthetic_and_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert cli.main(["evaluate", "cpi", "16,26,36,46", "--n", "200", "--json", str(out)]) == 0
    assert out.exists() and "custom" in capsys.readouterr().out


def test_cli_evaluate_csv(tmp_path, capsys):
    p = tmp_path / "x.csv"
    pd.DataFrame([{"id": 1, "tooth": 16, "site": "D", "pd": 5, "cal": 6},
                  {"id": 1, "tooth": 26, "site": "D", "pd": 5, "cal": 6},
                  {"id": 2, "tooth": 16, "site": "D", "pd": 2, "cal": 1}]).to_csv(p, index=False)
    assert cli.main(["evaluate", "16", "--csv", str(p), "--no-se"]) == 0


@pytest.mark.parametrize("argv", [["evaluate", "18"], ["evaluate", "cpi", "--csv", "/nonexistent.csv"],
                                  ["evaluate", "cpi", "--nhanes", "/nonexistent_dir"],
                                  ["rank", "--k", "0", "--n", "100"]])
def test_cli_errors(argv):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code not in (0, None)


def test_cli_rank(capsys):
    assert cli.main(["rank", "--method", "severity", "--k", "6", "--n", "200"]) == 0
    assert "top-6" in capsys.readouterr().out


def test_greedy_and_shap_degenerate():
    ex = make_exams(50, seed=11)
    ex.pd[:] = 2.0
    ex.cal[:] = 1.0
    assert len(greedy_order(ex, 3)) == 3
    with pytest.raises(ValueError):
        shap_scores(ex, "xgb")


def test_xgb_with_missing_level():
    pytest.importorskip("xgboost")
    ex = make_exams(200, seed=12)
    assert len(shap_scores(ex, "xgb")) == 28  # labels relabelled even when a level is absent
    greedy = greedy_order(ex, 3, objective="sensitivity_severe")
    assert len(greedy) == 3
    with pytest.raises(ValueError):
        greedy_order(ex, 3, objective="x")


def test_cli_json_is_strict(tmp_path):
    import json

    p = tmp_path / "x.csv"
    pd.DataFrame([{"id": 1, "tooth": 16, "site": "D", "pd": 2, "cal": 1}]).to_csv(p, index=False)
    out = tmp_path / "o.json"
    assert cli.main(["evaluate", "ramfjord", "--csv", str(p), "--no-se", "--json", str(out)]) == 0
    json.loads(out.read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


@pytest.mark.parametrize("argv", [["evaluate", "cpi", "--nhanes", ".", "--cycles", "X"],
                                  ["evaluate", "cpi", "--nhanes", ".", "--cycles", ""]])
def test_cli_bad_cycles(argv):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code not in (0, None)
