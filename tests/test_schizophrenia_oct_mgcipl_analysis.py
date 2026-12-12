import numpy as np
import pandas as pd
import pytest

from neurovision.pipeline.run_schizophrenia_oct_mgcipl_analysis import (
    mann_whitney_with_medians,
    mgcipl_confounder_check,
    mgcipl_cv_auroc,
    ols_mgcipl_on_illness_duration_age_sex,
    partial_spearman_mgcipl_illness_duration,
)


def _toy_df(n_control=30, n_patient=30, seed=0, missing_frac=0.0):
    """Synthetic participant-level table with a real mgcipl<->group signal
    (controls higher, patients lower - same direction as the real finding),
    plus confounders with enough independent variance to fit cleanly."""
    rng = np.random.default_rng(seed)
    n = n_control + n_patient
    group = np.array(["control"] * n_control + ["patient"] * n_patient)
    group_binary = (group == "patient").astype(int)
    mgcipl = np.r_[rng.normal(85, 5, n_control), rng.normal(78, 5, n_patient)]
    if missing_frac > 0:
        n_missing = int(round(n * missing_frac))
        missing_idx = rng.choice(n, size=n_missing, replace=False)
        mgcipl = mgcipl.astype(float)
        mgcipl[missing_idx] = np.nan

    df = pd.DataFrame({
        "id": [f"p{i}" for i in range(n)],
        "mgcipl": mgcipl,
        "group": group,
        "group_binary": group_binary,
        "age": rng.normal(40, 10, n),
        "is_female": rng.integers(0, 2, n).astype(float),
        "mac_signal_strength": rng.integers(6, 10, n).astype(float),
        "t1d": np.zeros(n),  # zero variance, like the real data
        "t2d": rng.integers(0, 2, n).astype(float),
        "hypertension": rng.integers(0, 2, n).astype(float),
        "smoking": rng.integers(0, 2, n).astype(float),
        "bmi": rng.normal(24, 3, n),
    })
    return df


def test_mann_whitney_with_medians_reports_correct_n_and_direction():
    df = _toy_df()
    r = mann_whitney_with_medians(df, "mgcipl")
    assert r["n_total"] == 60
    assert r["n_missing"] == 0
    assert r["n_control"] == 30 and r["n_patient"] == 30
    assert r["control_median"] > r["patient_median"]  # matches the constructed signal
    assert r["p_value"] < 0.01  # strong constructed effect should be significant


def test_mann_whitney_with_medians_reports_missingness():
    df = _toy_df(missing_frac=0.2)
    r = mann_whitney_with_medians(df, "mgcipl")
    assert r["n_total"] == 60
    assert r["n_missing"] == 12
    assert r["n_control"] + r["n_patient"] == 48


def test_mgcipl_cv_auroc_detects_signal_above_chance():
    df = _toy_df(n_control=25, n_patient=25, seed=1)
    r = mgcipl_cv_auroc(df, n_repeats=3, n_bootstrap=50, n_permutations=5)
    assert r["n_used"] == 50
    assert r["n_missing"] == 0
    assert 0.0 <= r["pooled_oof_auroc_mean"] <= 1.0
    assert r["pooled_oof_auroc_mean"] > 0.7  # strong constructed signal
    assert r["ci_low"] <= r["pooled_oof_auroc_mean"] <= r["ci_high"] or r["ci_low"] <= r["ci_high"]
    assert 0.0 <= r["p_value"] <= 1.0
    assert r["n_permutations"] == 5


def test_mgcipl_cv_auroc_excludes_missing_mgcipl_rows():
    df = _toy_df(n_control=25, n_patient=25, seed=2, missing_frac=0.1)
    r = mgcipl_cv_auroc(df, n_repeats=2, n_bootstrap=20, n_permutations=2)
    assert r["n_total"] == 50
    assert r["n_missing"] == 5
    assert r["n_used"] == 45


def test_mgcipl_confounder_check_reports_or_ci_p_and_n():
    df = _toy_df(n_control=40, n_patient=40, seed=3)
    r = mgcipl_confounder_check(df)
    assert r["n_total"] == 80
    assert r["n"] == 80  # no missing confounders in this synthetic table
    assert r["n_missing"] == 0
    assert r["odds_ratio"] > 0
    assert r["ci_low"] < r["odds_ratio"] < r["ci_high"]
    assert 0.0 <= r["p_value"] <= 1.0
    # t1d has zero variance by construction (matching the real data) -- must be
    # dropped, not crash the fit (see explainability/feature_association.py fix).
    assert "t1d" in r["dropped_constant_confounders"]


def test_mgcipl_confounder_check_excludes_missing_rows_and_reports_n():
    df = _toy_df(n_control=40, n_patient=40, seed=4, missing_frac=0.1)
    r = mgcipl_confounder_check(df)
    assert r["n_total"] == 80
    assert r["n"] < 80
    assert r["n_missing"] == 80 - r["n"]


def _toy_patients_df(n=60, seed=0, missing_frac=0.0):
    """Synthetic patients-only table with a known data-generating process:
    illness_duration correlates with age (the confound this test exists
    to isolate), and mgcipl depends on both illness_duration and age plus
    noise -- so an unadjusted and an age-adjusted correlation should
    genuinely differ, not just numerically jitter around the same value."""
    rng = np.random.default_rng(seed)
    age = rng.normal(40, 10, n)
    illness_duration = 0.5 * age + rng.normal(0, 5, n)
    mgcipl = 90 - 0.3 * illness_duration + 0.2 * age + rng.normal(0, 5, n)
    is_female = rng.integers(0, 2, n).astype(float)

    df = pd.DataFrame({"mgcipl": mgcipl, "illness_duration": illness_duration, "age": age, "is_female": is_female})
    if missing_frac > 0:
        n_missing = int(round(n * missing_frac))
        idx = rng.choice(n, size=n_missing, replace=False)
        df.loc[idx, "illness_duration"] = np.nan
    return df


def test_partial_spearman_matches_independent_residualized_rank_computation():
    """Cross-checks the closed-form partial-correlation formula against an
    entirely different computation path (OLS-residualize the RANKS of
    mgcipl and illness_duration on rank(age) via numpy lstsq, then
    Pearson-correlate the residuals) -- mathematically the same quantity,
    computed independently, so an implementation bug in either path would
    very likely show up as a mismatch here."""
    from scipy.stats import rankdata

    df = _toy_patients_df(n=80, seed=1)
    result = partial_spearman_mgcipl_illness_duration(df)
    assert result["n_used"] == 80

    rx, ry, rz = rankdata(df["mgcipl"]), rankdata(df["illness_duration"]), rankdata(df["age"])
    Z = np.column_stack([np.ones(len(df)), rz])
    resid_x = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    resid_y = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    expected_partial_rho = np.corrcoef(resid_x, resid_y)[0, 1]

    assert result["partial_rho"] == pytest.approx(expected_partial_rho, abs=1e-9)


def test_partial_spearman_differs_from_unadjusted_when_age_is_a_real_confound():
    df = _toy_patients_df(n=100, seed=2)
    result = partial_spearman_mgcipl_illness_duration(df)
    # By construction both correlations are negative, but age (correlated
    # with illness_duration AND independently affecting mgcipl) must pull
    # the partial correlation away from the raw unadjusted one.
    assert result["unadjusted_rho_mgcipl_illness_duration"] < 0
    assert result["partial_rho"] < 0
    assert result["partial_rho"] != pytest.approx(result["unadjusted_rho_mgcipl_illness_duration"], abs=1e-6)
    assert 0.0 <= result["p_value"] <= 1.0


def test_partial_spearman_reports_missingness():
    df = _toy_patients_df(n=60, seed=3, missing_frac=0.2)
    result = partial_spearman_mgcipl_illness_duration(df)
    assert result["n_total"] == 60
    assert result["n_missing"] == 12
    assert result["n_used"] == 48


def test_ols_mgcipl_recovers_known_coefficients_and_reports_n():
    rng = np.random.default_rng(5)
    n = 300
    illness_duration = rng.normal(10, 5, n)
    age = rng.normal(40, 10, n)
    is_female = rng.integers(0, 2, n).astype(float)
    mgcipl = 90 - 0.5 * illness_duration + 0.1 * age + 2.0 * is_female + rng.normal(0, 1, n)
    df = pd.DataFrame({"mgcipl": mgcipl, "illness_duration": illness_duration, "age": age, "is_female": is_female})

    result = ols_mgcipl_on_illness_duration_age_sex(df)
    assert result["n_used"] == n
    assert result["n_missing"] == 0
    assert result["coefficients"]["illness_duration"] == pytest.approx(-0.5, abs=0.1)
    assert result["coefficients"]["age"] == pytest.approx(0.1, abs=0.1)
    assert result["coefficients"]["is_female"] == pytest.approx(2.0, abs=0.3)
    assert result["p_values"]["illness_duration"] < 0.01
    assert 0.0 <= result["r_squared"] <= 1.0


def test_ols_mgcipl_excludes_missing_rows_and_reports_n():
    df = _toy_patients_df(n=60, seed=4, missing_frac=0.15)
    result = ols_mgcipl_on_illness_duration_age_sex(df)
    assert result["n_total"] == 60
    assert result["n_missing"] == 9
    assert result["n_used"] == 51
