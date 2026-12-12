import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    CENTER_COLUMN,
    DIAGNOSIS_COLUMN,
    GCIPL_COLUMN,
    PATIENT_ID_COLUMN,
    SEX_COLUMN,
)
from neurovision.pipeline.run_ms_oct_large_subtype_descriptive import subtype_vs_control_descriptive


def _toy_participant_df(n_control=40, n_rrms=40, n_ppms=30, n_spms=20, seed=0):
    """Synthetic participant-level table spanning all 4 diagnosis codes
    (0=control, 1=RRMS, 2=PPMS, 3=SPMS), with a real GCIPL<->diagnosis
    signal (control highest, SPMS lowest) so the AUROC/OR direction is
    checkable against a known construction."""
    rng = np.random.default_rng(seed)
    rows = []
    group_sizes = {0: n_control, 1: n_rrms, 2: n_ppms, 3: n_spms}
    gcipl_means = {0: 70, 1: 66, 2: 63, 3: 60}
    pid = 0
    for code, n in group_sizes.items():
        for _ in range(n):
            rows.append({
                PATIENT_ID_COLUMN: f"p{pid}",
                DIAGNOSIS_COLUMN: code,
                "group": "control" if code == 0 else "MS",
                GCIPL_COLUMN: rng.normal(gcipl_means[code], 4),
                AGE_COLUMN: rng.normal(40, 10),
                SEX_COLUMN: rng.integers(0, 2),
                CENTER_COLUMN: rng.integers(0, 3),
            })
            pid += 1
    return pd.DataFrame(rows)


def test_subtype_vs_control_descriptive_reports_correct_n_per_group():
    df = _toy_participant_df(seed=1)
    r = subtype_vs_control_descriptive(df, "RRMS", 1, n_bootstrap=30)
    assert r["n_subtype"] == 40
    assert r["n_control"] == 40


def test_subtype_vs_control_descriptive_restricts_to_control_and_one_subtype_only():
    """PPMS/SPMS rows must never leak into the RRMS-vs-control comparison."""
    df = _toy_participant_df(seed=2)
    r = subtype_vs_control_descriptive(df, "RRMS", 1, n_bootstrap=30)
    assert r["n_subtype"] + r["n_control"] == 40 + 40  # RRMS + control only, not all 4 groups
    assert r["or_n"] == 80


def test_subtype_vs_control_descriptive_auroc_matches_sklearn_roc_auc_score():
    """Confirms the AUROC reported here is numerically identical to
    sklearn's roc_auc_score with label=1 for the subtype and 0 for
    control -- the same direction/convention used throughout this
    project's auroc() wrapper, computed independently here as a check."""
    df = _toy_participant_df(seed=3)
    r = subtype_vs_control_descriptive(df, "SPMS", 3, n_bootstrap=30)

    sub = df[(df[DIAGNOSIS_COLUMN] == 3) | (df[DIAGNOSIS_COLUMN] == 0)]
    labels = (sub[DIAGNOSIS_COLUMN] == 3).astype(int).values
    expected_auroc = roc_auc_score(labels, sub[GCIPL_COLUMN].values)
    assert r["mw_auroc"] == pytest.approx(expected_auroc, abs=1e-9)


def test_subtype_vs_control_descriptive_auroc_below_half_when_subtype_has_lower_gcipl():
    """By construction every subtype has LOWER mean GCIPL than control,
    so the AUROC (label=1 for subtype) should sit below 0.5, not above."""
    df = _toy_participant_df(seed=4)
    for label, code in [("RRMS", 1), ("PPMS", 2), ("SPMS", 3)]:
        r = subtype_vs_control_descriptive(df, label, code, n_bootstrap=30)
        assert r["mw_auroc"] < 0.5
        assert r["mw_auroc_ci_low"] <= r["mw_auroc"] <= r["mw_auroc_ci_high"]


def test_subtype_vs_control_descriptive_reports_medians_and_or():
    df = _toy_participant_df(seed=5)
    r = subtype_vs_control_descriptive(df, "PPMS", 2, n_bootstrap=30)
    assert r["median_gcipl_control"] > r["median_gcipl_subtype"]  # control higher, by construction
    assert r["or_per_sd"] > 0
    assert r["or_ci_low"] < r["or_per_sd"] < r["or_ci_high"]
    assert 0.0 <= r["or_p_value"] <= 1.0
    assert r["or_per_sd"] < 1.0  # lower GCIPL -> higher odds of MS, so OR per SD of GCIPL is < 1


def test_subtype_vs_control_descriptive_reports_median_age_per_group():
    df = _toy_participant_df(seed=6)
    r = subtype_vs_control_descriptive(df, "RRMS", 1, n_bootstrap=30)
    assert isinstance(r["median_age_subtype"], float)
    assert isinstance(r["median_age_control"], float)
