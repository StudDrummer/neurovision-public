import pandas as pd
import pytest

from neurovision.pipeline.run_asymmetry_longitudinal import IED_CUTOFF_UM, inter_eye, n_for_halfwidth


def test_inter_eye_keeps_only_people_with_both_eyes():
    eyes = pd.DataFrame({"id": [1, 1, 2, 2, 3], "eye": [0, 1, 0, 1, 0], "v": [80.0, 75.5, 70.0, None, 60.0]})
    out = inter_eye(eyes, "id", "eye", "v")
    assert out["id"].tolist() == [1]
    assert out["ied"].iloc[0] == pytest.approx(4.5)
    assert bool(out["flag"].iloc[0]) is (4.5 >= IED_CUTOFF_UM)


def test_inter_eye_flag_is_inclusive_at_cutoff():
    eyes = pd.DataFrame({"id": [1, 1], "eye": ["OD", "OS"], "v": [70.0, 70.0 + IED_CUTOFF_UM]})
    assert bool(inter_eye(eyes, "id", "eye", "v")["flag"].iloc[0])


def test_inter_eye_rejects_more_than_two_eye_codes():
    eyes = pd.DataFrame({"id": [1, 1, 1], "eye": [0, 1, 2], "v": [1.0, 2.0, 3.0]})
    with pytest.raises(RuntimeError):
        inter_eye(eyes, "id", "eye", "v")


def test_n_for_halfwidth_shrinks_with_wider_tolerance():
    assert n_for_halfwidth(0.95, 0.05) > n_for_halfwidth(0.95, 0.10)
    assert n_for_halfwidth(0.5, 0.10) > n_for_halfwidth(0.9, 0.10)


def test_bootstrap_metrics_on_known_table():
    from neurovision.pipeline.run_asymmetry_bootstrap import metrics
    d = pd.DataFrame({"label": [1, 1, 1, 1, 0, 0],
                      "flag": [True, False, False, False, False, False],
                      "z_flag": [False, True, False, False, False, True],
                      "combined": [True, True, False, False, False, True]})
    m = metrics(d)
    assert m["IED sensitivity"] == pytest.approx(0.25)
    assert m["IED specificity"] == pytest.approx(1.0)
    assert m["sensitivity gain (combined - z)"] == pytest.approx(0.25)
    assert m["specificity change (combined - z)"] == pytest.approx(0.0)


def test_n_for_halfwidth_holds_for_larger_n():
    from statsmodels.stats.proportion import proportion_confint
    n = n_for_halfwidth(0.964, 0.05)
    for m in range(n, n + 11):
        lo, hi = proportion_confint(int(0.964 * m), m, method="wilson")
        assert (hi - lo) / 2 <= 0.05


def test_fisher_power_matches_exact_values():
    from neurovision.pipeline.run_asymmetry_longitudinal import fisher_power, n_for_fisher_power
    assert abs(fisher_power(20, 0.19, 0.0) - 0.327) < 0.005
    assert n_for_fisher_power(0.19, 0.0) == 41
