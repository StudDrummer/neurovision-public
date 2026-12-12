import datetime

import numpy as np
import pandas as pd
import pytest

from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    CENTER_COLUMN,
    DIAGNOSIS_COLUMN,
    DISEASE_DURATION_COLUMN,
    EDSS_COLUMN,
    EYE_SIDE_COLUMN,
    GCIPL_COLUMN,
    MRNFL_COLUMN,
    OCT_INCLUDED_COLUMN,
    ON_EXCLUSION_COLUMNS,
    PATIENT_ID_COLUMN,
    PRNFL_COLUMN,
    SEX_COLUMN,
    VISIT_COLUMN,
    VISIT_DATE_COLUMN,
)
from neurovision.pipeline.run_ms_oct_large_prognosis_test_revised import (
    CheckFailedError,
    build_prognosis_cohort,
    primary_analysis,
    resolve_full_confounders,
    run_check1,
    run_check2,
    run_check3,
    secondary_analysis,
)


def _visit_row(patient_id, seite, sequenz, edss, octdatum, diagnosis=1, age=40, sex=0, center=0,
                oct_included=1, gcipl=65.0, mrnfl=25.0, prnfl=95.0, disease_duration=5.0, on_flags=0):
    row = {
        PATIENT_ID_COLUMN: patient_id, VISIT_COLUMN: sequenz, EYE_SIDE_COLUMN: seite,
        DIAGNOSIS_COLUMN: diagnosis, AGE_COLUMN: age, SEX_COLUMN: sex, CENTER_COLUMN: center,
        OCT_INCLUDED_COLUMN: oct_included, EDSS_COLUMN: edss, VISIT_DATE_COLUMN: pd.Timestamp(octdatum),
        GCIPL_COLUMN: gcipl, MRNFL_COLUMN: mrnfl, PRNFL_COLUMN: prnfl,
        DISEASE_DURATION_COLUMN: disease_duration,
    }
    for c in ON_EXCLUSION_COLUMNS:
        row[c] = on_flags
    return row


def _cohort_rows(patient_id, baseline_edss, final_edss, diagnosis=1, gcipl_baseline=65.0,
                  baseline_date=datetime.date(2018, 1, 1), final_date=datetime.date(2019, 6, 1), **kwargs):
    """One patient's full 2-visit, 2-eye row set: a baseline visit
    (OCT_included=1, has GCIPL) and a final visit >=1 year later
    (OCT_included=0, EDSS only, matching the real pattern)."""
    rows = []
    for seite in (0, 1):
        rows.append(_visit_row(patient_id, seite, 1, baseline_edss, baseline_date, diagnosis=diagnosis,
                                gcipl=gcipl_baseline, oct_included=1, **kwargs))
        rows.append(_visit_row(patient_id, seite, 2, final_edss, final_date, diagnosis=diagnosis,
                                gcipl=np.nan, mrnfl=np.nan, prnfl=np.nan, oct_included=0, **kwargs))
    return rows


def _toy_df_ms(n_patients=60, seed=0, worsening_frac=0.4):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_patients):
        diag = [1, 2, 3][i % 3]
        baseline = float(rng.choice([1.0, 2.0, 3.0, 4.0]))
        worsens = rng.random() < worsening_frac
        final = baseline + (1.5 if worsens else 0.0)
        rows += _cohort_rows(
            f"p{i}", baseline, final, diagnosis=diag,
            gcipl_baseline=float(rng.normal(65, 5)), age=float(rng.normal(40, 10)),
            sex=int(rng.integers(0, 2)), center=int(rng.integers(0, 3)),
            disease_duration=float(rng.normal(8, 5)),
        )
    df = pd.DataFrame(rows)
    df[VISIT_DATE_COLUMN] = pd.to_datetime(df[VISIT_DATE_COLUMN])
    return df


# --- run_check1 / run_check2 / run_check3 ---

def test_run_check1_excludes_disagreeing_patient_instead_of_stopping():
    """Mirrors the REAL finding (patient 349, Sequenz 1, 3.5 vs 4.0): a
    single disagreeing patient must be EXCLUDED, not cause a stop, and
    every one of that patient's rows (not just the disagreeing visit)
    must be gone from the returned table."""
    df = pd.DataFrame([
        _visit_row("p1", 0, 1, 3.5, datetime.date(2020, 1, 1)),
        _visit_row("p1", 1, 1, 4.0, datetime.date(2020, 1, 1)),
        _visit_row("p1", 0, 2, 3.5, datetime.date(2021, 1, 1)),  # a later, consistent visit -- still excluded
        _visit_row("p1", 1, 2, 3.5, datetime.date(2021, 1, 1)),
        _visit_row("p2", 0, 1, 2.0, datetime.date(2020, 1, 1)),
        _visit_row("p2", 1, 1, 2.0, datetime.date(2020, 1, 1)),
    ])
    result = run_check1(df)
    assert set(result[PATIENT_ID_COLUMN]) == {"p2"}
    assert len(result) == 2


def test_run_check1_passes_through_unchanged_on_consistent_valid_data():
    df = pd.DataFrame([
        _visit_row("p1", 0, 1, 3.5, datetime.date(2020, 1, 1)),
        _visit_row("p1", 1, 1, 3.5, datetime.date(2020, 1, 1)),
    ])
    result = run_check1(df)
    pd.testing.assert_frame_equal(result, df)


def test_run_check1_raises_on_invalid_value_regardless_of_exclusion_count():
    df = pd.DataFrame([
        _visit_row("p1", 0, 1, 2.3, datetime.date(2020, 1, 1)),  # not a half-point value
        _visit_row("p1", 1, 1, 2.3, datetime.date(2020, 1, 1)),
    ])
    with pytest.raises(CheckFailedError, match="invalid EDSS value"):
        run_check1(df)


def test_run_check1_passes_at_exactly_the_exclusion_threshold():
    rows = []
    for i in range(4):  # == MAX_EDSS_DISAGREEMENT_EXCLUSIONS
        rows.append(_visit_row(f"p{i}", 0, 1, 3.0, datetime.date(2020, 1, 1)))
        rows.append(_visit_row(f"p{i}", 1, 1, 3.5, datetime.date(2020, 1, 1)))  # disagrees
    rows.append(_visit_row("ok", 0, 1, 2.0, datetime.date(2020, 1, 1)))
    rows.append(_visit_row("ok", 1, 1, 2.0, datetime.date(2020, 1, 1)))
    df = pd.DataFrame(rows)

    result = run_check1(df)
    assert set(result[PATIENT_ID_COLUMN]) == {"ok"}


def test_run_check1_stops_when_more_than_threshold_patients_excluded():
    rows = []
    for i in range(5):  # one more than MAX_EDSS_DISAGREEMENT_EXCLUSIONS
        rows.append(_visit_row(f"p{i}", 0, 1, 3.0, datetime.date(2020, 1, 1)))
        rows.append(_visit_row(f"p{i}", 1, 1, 3.5, datetime.date(2020, 1, 1)))  # disagrees
    df = pd.DataFrame(rows)

    with pytest.raises(CheckFailedError, match="CHECK 1 FAILED"):
        run_check1(df)


def test_run_check2_returns_baseline_and_final_edss():
    df = pd.DataFrame(_cohort_rows("p1", 2.0, 3.5))
    df[VISIT_DATE_COLUMN] = pd.to_datetime(df[VISIT_DATE_COLUMN])
    edss_df = run_check2(df).set_index(PATIENT_ID_COLUMN)
    assert edss_df.loc["p1", "baseline_edss"] == 2.0
    assert edss_df.loc["p1", "final_edss"] == 3.5


def test_run_check3_raises_when_fewer_than_30_events():
    df = _toy_df_ms(n_patients=20, seed=1, worsening_frac=0.1)  # far fewer than 30 events possible with n=20
    edss_df = run_check2(df)
    with pytest.raises(CheckFailedError, match="CHECK 3 FAILED"):
        run_check3(df, edss_df)


def test_run_check3_passes_and_counts_events_by_subtype():
    # 3 subtypes x 20 patients, all worsening -> 60 events, comfortably >= 30
    df = _toy_df_ms(n_patients=60, seed=2, worsening_frac=1.0)
    edss_df = run_check2(df)
    result = run_check3(df, edss_df)
    assert int(result["worsening"].sum()) == 60


# --- build_prognosis_cohort ---

def test_build_prognosis_cohort_merges_gcipl_duration_and_outcome():
    df = pd.DataFrame(_cohort_rows("p1", 2.0, 3.5, gcipl_baseline=70.0, disease_duration=9.0))
    df[VISIT_DATE_COLUMN] = pd.to_datetime(df[VISIT_DATE_COLUMN])
    edss_df = run_check2(df)
    from neurovision.data.ms_oct_large_reader import compute_edss_worsening_outcome
    edss_df = edss_df.copy()
    edss_df["worsening"] = compute_edss_worsening_outcome(edss_df["baseline_edss"], edss_df["final_edss"])

    cohort, excl_stats = build_prognosis_cohort(df, edss_df)
    row = cohort.set_index(PATIENT_ID_COLUMN).loc["p1"]
    assert row[GCIPL_COLUMN] == 70.0
    assert row[DISEASE_DURATION_COLUMN] == 9.0
    assert row["worsening"] == 1.0  # 2.0 -> 3.5 is a +1.5 jump, meets the >=1.0 threshold for baseline in [1,5.5]
    assert excl_stats["n_eyes_total"] == 2  # only the baseline visit's 2 eyes go through ON-exclusion


def test_build_prognosis_cohort_counts_patients_without_usable_gcipl():
    rows = _cohort_rows("p1", 2.0, 3.5)
    # Knock out GCIPL on BOTH baseline eyes -> no usable GCIPL for this patient.
    for r in rows:
        if r[VISIT_COLUMN] == 1:
            r[GCIPL_COLUMN] = np.nan
    df = pd.DataFrame(rows)
    df[VISIT_DATE_COLUMN] = pd.to_datetime(df[VISIT_DATE_COLUMN])
    edss_df = run_check2(df)
    from neurovision.data.ms_oct_large_reader import compute_edss_worsening_outcome
    edss_df = edss_df.copy()
    edss_df["worsening"] = compute_edss_worsening_outcome(edss_df["baseline_edss"], edss_df["final_edss"])

    cohort, _ = build_prognosis_cohort(df, edss_df)
    assert cohort.set_index(PATIENT_ID_COLUMN).loc["p1", GCIPL_COLUMN] is None or pd.isna(
        cohort.set_index(PATIENT_ID_COLUMN).loc["p1", GCIPL_COLUMN]
    )


# --- resolve_full_confounders ---

def test_resolve_full_confounders_drops_rrms_reference_and_keeps_ppms_spms_dummies():
    cohort = pd.DataFrame({
        PATIENT_ID_COLUMN: ["p1", "p2", "p3"],
        DIAGNOSIS_COLUMN: [1, 2, 3],
        CENTER_COLUMN: [0, 0, 1],
    })
    augmented, confounders = resolve_full_confounders(cohort)
    assert "subtype_1" not in confounders  # RRMS is the reference, dropped
    assert "subtype_2" in confounders
    assert "subtype_3" in confounders
    assert f"{CENTER_COLUMN}_1" in confounders
    assert f"{CENTER_COLUMN}_0" not in confounders  # center 0 is the reference, dropped


# --- primary_analysis: model selection ---

def test_primary_analysis_uses_reduced_model_when_epv_too_low():
    df = _toy_df_ms(n_patients=60, seed=3, worsening_frac=0.4)  # ~24 events, full model needs 10 covariates -> EPV too low
    edss_df = run_check2(df)
    from neurovision.data.ms_oct_large_reader import compute_edss_worsening_outcome
    edss_df = edss_df.copy()
    edss_df["worsening"] = compute_edss_worsening_outcome(edss_df["baseline_edss"], edss_df["final_edss"])
    cohort, _ = build_prognosis_cohort(df, edss_df)

    result, confounders, augmented = primary_analysis(cohort)
    assert result["model_used"] == "reduced"
    assert confounders == [AGE_COLUMN, SEX_COLUMN, "baseline_edss", "follow_up_years"]
    assert 0.0 <= result["p_value"] <= 1.0
    assert result["odds_ratio"] > 0


def test_primary_analysis_uses_full_model_when_epv_sufficient():
    # Large n and near-universal worsening -> plenty of events for the full model's 10 covariates.
    df = _toy_df_ms(n_patients=400, seed=4, worsening_frac=0.9)
    edss_df = run_check2(df)
    from neurovision.data.ms_oct_large_reader import compute_edss_worsening_outcome
    edss_df = edss_df.copy()
    edss_df["worsening"] = compute_edss_worsening_outcome(edss_df["baseline_edss"], edss_df["final_edss"])
    cohort, _ = build_prognosis_cohort(df, edss_df)

    result, confounders, augmented = primary_analysis(cohort)
    assert result["model_used"] == "full"
    assert len(confounders) == 9  # age, sex, 2 subtype dummies, 2 center dummies, baseline_edss, duration, follow_up_years


# --- secondary_analysis ---

def test_secondary_analysis_returns_expected_structure():
    df = _toy_df_ms(n_patients=80, seed=5, worsening_frac=0.4)
    edss_df = run_check2(df)
    from neurovision.data.ms_oct_large_reader import compute_edss_worsening_outcome
    edss_df = edss_df.copy()
    edss_df["worsening"] = compute_edss_worsening_outcome(edss_df["baseline_edss"], edss_df["final_edss"])
    cohort, _ = build_prognosis_cohort(df, edss_df)
    _, confounders, augmented = primary_analysis(cohort)

    result = secondary_analysis(augmented, confounders, n_repeats=3, n_bootstrap=30)
    assert result["n_used"] > 0
    assert 0.0 <= result["clinical_repeated"]["mean"] <= 1.0
    assert 0.0 <= result["full_repeated"]["mean"] <= 1.0
    assert "ci_low" in result["diff_ci"] and "ci_high" in result["diff_ci"]
    assert 0.0 <= result["delong"]["p_value"] <= 1.0
