import numpy as np
import pandas as pd
import pytest

from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    CENTER_COLUMN,
    DIAGNOSIS_COLUMN,
    EYE_SIDE_COLUMN,
    GCIPL_COLUMN,
    OCT_INCLUDED_COLUMN,
    PATIENT_ID_COLUMN,
    PRNFL_COLUMN,
    SEX_COLUMN,
    VISIT_COLUMN,
)
from neurovision.pipeline.run_ms_oct_large_gcipl_analysis import (
    CheckFailedError,
    gcipl_confounder_check,
    gcipl_cv_auroc,
    mann_whitney_with_medians,
    run_check1_compare_files,
    run_check2_value_counts,
    run_check3_center_by_diagnosis,
)

CHECK1_COLS = [DIAGNOSIS_COLUMN, SEX_COLUMN, AGE_COLUMN, CENTER_COLUMN, OCT_INCLUDED_COLUMN,
               GCIPL_COLUMN, "RNFL_new", PRNFL_COLUMN, "RBNinVergangenheit", "HistoryofON_GCIPL", "AnyHistoryOfON"]


def _minimal_df(n=10, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        PATIENT_ID_COLUMN: [f"p{i}" for i in range(n)],
        VISIT_COLUMN: 1,
        EYE_SIDE_COLUMN: 0,
        DIAGNOSIS_COLUMN: rng.integers(0, 4, n),
        SEX_COLUMN: rng.integers(0, 2, n),
        AGE_COLUMN: rng.normal(40, 10, n),
        CENTER_COLUMN: rng.integers(0, 3, n),
        OCT_INCLUDED_COLUMN: 1,
        GCIPL_COLUMN: rng.normal(65, 5, n),
        "RNFL_new": rng.normal(25, 3, n),
        PRNFL_COLUMN: rng.normal(95, 8, n),
        "RBNinVergangenheit": 0,
        "HistoryofON_GCIPL": 0,
        "AnyHistoryOfON": 0,
    })


# --- CHECK 1 ---

def test_run_check1_compare_files_passes_on_identical_data():
    df = _minimal_df()
    result = run_check1_compare_files(df, df.copy())
    assert (result["n_mismatched"] == 0).all()


def test_run_check1_compare_files_raises_on_real_mismatch():
    df = _minimal_df()
    other = df.copy()
    other.loc[0, GCIPL_COLUMN] = 999.0
    with pytest.raises(CheckFailedError, match="CHECK 1 FAILED"):
        run_check1_compare_files(df, other)


# --- CHECK 2 ---

def test_run_check2_value_counts_passes_when_coded_0_1():
    df = _minimal_df()
    run_check2_value_counts(df)  # must not raise


def test_run_check2_value_counts_raises_when_oct_included_has_bad_code():
    df = _minimal_df()
    df.loc[0, OCT_INCLUDED_COLUMN] = 2
    with pytest.raises(CheckFailedError, match="CHECK 2 FAILED"):
        run_check2_value_counts(df)


def test_run_check2_value_counts_raises_when_on_history_column_has_bad_code():
    df = _minimal_df()
    df.loc[0, "AnyHistoryOfON"] = 5
    with pytest.raises(CheckFailedError, match="CHECK 2 FAILED"):
        run_check2_value_counts(df)


def test_run_check2_value_counts_tolerates_nan_in_on_history_columns():
    df = _minimal_df()
    df.loc[0, "RBNinVergangenheit"] = np.nan  # missingness, not a bad code
    run_check2_value_counts(df)  # must not raise


# --- CHECK 3 ---

def test_run_check3_center_by_diagnosis_counts_participants_not_rows():
    df = pd.DataFrame({
        PATIENT_ID_COLUMN: ["p1", "p1", "p2", "p3"],  # p1 has 2 rows (e.g. both eyes)
        CENTER_COLUMN: [0, 0, 0, 1],
        DIAGNOSIS_COLUMN: [1, 1, 1, 0],
    })
    crosstab = run_check3_center_by_diagnosis(df)
    assert crosstab.loc[0, 1] == 2  # p1 and p2, not 3 rows
    assert crosstab.values.sum() == 3  # 3 patients total


# --- Mann-Whitney helper ---

def test_mann_whitney_with_medians_reports_correct_groups_and_missingness():
    df = pd.DataFrame({GCIPL_COLUMN: [60.0, 62.0, np.nan, 80.0, 82.0, 84.0]})
    mask_a = pd.Series([True, True, True, False, False, False])
    mask_b = ~mask_a
    r = mann_whitney_with_medians(df, GCIPL_COLUMN, mask_a, mask_b, "MS", "control")
    assert r["n_total"] == 6
    assert r["n_a"] == 2 and r["n_b"] == 3
    assert r["n_missing"] == 1
    assert r["median_a"] < r["median_b"]
    assert r["p_value"] <= 1.0


# --- gcipl_cv_auroc ---

def _toy_participant_df(n_control=25, n_ms=25, seed=0, missing_frac=0.0):
    rng = np.random.default_rng(seed)
    n = n_control + n_ms
    group_binary = np.r_[np.zeros(n_control, int), np.ones(n_ms, int)]
    gcipl = np.r_[rng.normal(70, 5, n_control), rng.normal(63, 5, n_ms)]
    if missing_frac > 0:
        n_missing = int(round(n * missing_frac))
        idx = rng.choice(n, size=n_missing, replace=False)
        gcipl = gcipl.astype(float)
        gcipl[idx] = np.nan
    df = pd.DataFrame({
        PATIENT_ID_COLUMN: [f"p{i}" for i in range(n)],
        GCIPL_COLUMN: gcipl,
        "group_binary": group_binary,
        AGE_COLUMN: rng.normal(40, 10, n),
        SEX_COLUMN: rng.integers(0, 2, n),
        CENTER_COLUMN: rng.integers(0, 3, n),
    })
    return df


def test_gcipl_cv_auroc_detects_signal_above_chance():
    df = _toy_participant_df(seed=1)
    r = gcipl_cv_auroc(df, n_repeats=3, n_bootstrap=50, n_permutations=5)
    assert r["n_used"] == 50
    assert r["n_missing"] == 0
    assert r["pooled_oof_auroc_mean"] > 0.7
    assert 0.0 <= r["p_value"] <= 1.0
    assert r["n_permutations"] == 5


def test_gcipl_cv_auroc_excludes_missing_rows():
    df = _toy_participant_df(seed=2, missing_frac=0.1)
    r = gcipl_cv_auroc(df, n_repeats=2, n_bootstrap=20, n_permutations=2)
    assert r["n_total"] == 50
    assert r["n_missing"] == 5
    assert r["n_used"] == 45


# --- gcipl_confounder_check ---

def test_gcipl_confounder_check_dummy_encodes_center_and_reports_n():
    df = _toy_participant_df(n_control=40, n_ms=40, seed=3)
    r = gcipl_confounder_check(df)
    assert r["n_total"] == 80
    assert r["n"] == 80
    assert r["n_missing"] == 0
    assert any(c.startswith(CENTER_COLUMN + "_") for c in r["confounders_adjusted"])
    assert r["odds_ratio"] > 0
    assert r["ci_low"] < r["odds_ratio"] < r["ci_high"]
    assert 0.0 <= r["p_value"] <= 1.0


def test_gcipl_confounder_check_excludes_missing_rows_and_reports_n():
    df = _toy_participant_df(n_control=40, n_ms=40, seed=4, missing_frac=0.1)
    r = gcipl_confounder_check(df)
    assert r["n_total"] == 80
    assert r["n"] < 80
    assert r["n_missing"] == 80 - r["n"]
