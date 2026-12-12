import datetime

import numpy as np
import openpyxl
import pandas as pd
import pytest

from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    CENTER_COLUMN,
    DIAGNOSIS_COLUMN,
    DISEASE_DURATION_COLUMN,
    EDSS_WORSE_STABLE_COLUMNS,
    EYE_ID_COLUMN,
    EYE_SIDE_COLUMN,
    GCIPL_COLUMN,
    MRI_ACTIVITY_COLUMNS,
    MRI_ACTIVITY_DATE_COLUMNS,
    MRNFL_COLUMN,
    OCT_INCLUDED_COLUMN,
    ON_EXCLUSION_COLUMNS,
    ON_HISTORY_COLUMNS,
    PATIENT_ID_COLUMN,
    PRNFL_COLUMN,
    RELAPSE_COLUMNS,
    RELAPSE_DATE_COLUMNS,
    SEX_COLUMN,
    SchemaError,
    VISIT_COLUMN,
    VISIT_DATE_COLUMN,
    EDSS_COLUMN,
    SHEET_NAME,
    apply_on_history_eye_exclusion,
    assert_constant_per_patient,
    assign_ms_vs_control_group,
    average_eyes_to_participant,
    check_edss_consistency_and_validity,
    classify_edss_outcome_column,
    compare_main_and_reference,
    compute_baseline_and_final_edss,
    compute_edss_worsening_outcome,
    load_main_data,
    select_baseline_included_rows,
    summarize_diagnosis_groups,
    summarize_missingness,
    summarize_patients,
)

REQUIRED_COLUMNS = (
    [PATIENT_ID_COLUMN, EYE_SIDE_COLUMN, VISIT_COLUMN, EYE_ID_COLUMN, DIAGNOSIS_COLUMN,
     AGE_COLUMN, SEX_COLUMN, EDSS_COLUMN, VISIT_DATE_COLUMN, GCIPL_COLUMN, MRNFL_COLUMN, PRNFL_COLUMN,
     OCT_INCLUDED_COLUMN, CENTER_COLUMN, DISEASE_DURATION_COLUMN]
    + ON_HISTORY_COLUMNS + RELAPSE_COLUMNS + RELAPSE_DATE_COLUMNS
    + MRI_ACTIVITY_COLUMNS + MRI_ACTIVITY_DATE_COLUMNS + EDSS_WORSE_STABLE_COLUMNS
)


def _row(patient_id, seite, sequenz, diagnosis=1, age=40, sex=0, center=0, oct_included=1, **overrides):
    row = {
        PATIENT_ID_COLUMN: patient_id,
        EYE_SIDE_COLUMN: seite,
        VISIT_COLUMN: sequenz,
        EYE_ID_COLUMN: str(patient_id) if seite == 0 else f"{patient_id}_1",
        DIAGNOSIS_COLUMN: diagnosis,
        AGE_COLUMN: age,
        SEX_COLUMN: sex,
        CENTER_COLUMN: center,
        OCT_INCLUDED_COLUMN: oct_included,
        EDSS_COLUMN: 2.5,
        VISIT_DATE_COLUMN: datetime.date(2020, 1, 1),
        GCIPL_COLUMN: 65.0,
        MRNFL_COLUMN: 25.0,
        PRNFL_COLUMN: 95.0,
        DISEASE_DURATION_COLUMN: 5.0,
    }
    for col in ON_HISTORY_COLUMNS + RELAPSE_COLUMNS + MRI_ACTIVITY_COLUMNS + EDSS_WORSE_STABLE_COLUMNS:
        row[col] = overrides.get(col, None if col in EDSS_WORSE_STABLE_COLUMNS else 0)
    # Event-date columns default to absent (no relapse/MRI-activity date on
    # record), which is what a 0-flagged row looks like in the real file.
    for col in RELAPSE_DATE_COLUMNS + MRI_ACTIVITY_DATE_COLUMNS:
        row[col] = overrides.get(col, None)
    row.update(overrides)  # any remaining explicit override (e.g. EDSS_COLUMN: None) wins
    return row


def _write_main_xlsx(tmp_path, rows, sheet_name=SHEET_NAME):
    path = tmp_path / "data.xlsx"
    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    ws = wb.create_sheet(sheet_name)
    ws.append(list(df.columns))
    for _, row in df.iterrows():
        ws.append(list(row))
    wb.save(path)
    return path


def _patient_rows(patient_id, n_visits, **kwargs):
    rows = []
    for visit in range(1, n_visits + 1):
        rows.append(_row(patient_id, 0, visit, **kwargs))
        rows.append(_row(patient_id, 1, visit, **kwargs))
    return rows


def test_load_main_data_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_main_data(tmp_path / "does_not_exist.xlsx")


def test_load_main_data_raises_on_missing_expected_column(tmp_path):
    path = tmp_path / "data.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = SHEET_NAME
    ws.append(["ID", "Seite"])
    ws.append([1, 0])
    wb.save(path)
    with pytest.raises(SchemaError, match="expected column"):
        load_main_data(path)


def test_load_main_data_reads_all_rows_and_columns(tmp_path):
    rows = _patient_rows("p1", n_visits=2)  # 4 rows
    path = _write_main_xlsx(tmp_path, rows)
    df = load_main_data(path)
    assert len(df) == 4
    assert set(REQUIRED_COLUMNS).issubset(df.columns)


def test_summarize_patients_counts_rows_and_visits_correctly(tmp_path):
    rows = _patient_rows("p1", n_visits=2) + _patient_rows("p2", n_visits=3)  # 4 + 6 rows
    df = load_main_data(_write_main_xlsx(tmp_path, rows))

    summary = summarize_patients(df)
    assert summary["n_unique_patients"] == 2
    assert summary["rows_per_patient_counts"] == {4: 1, 6: 1}
    assert summary["visits_per_patient_counts"] == {2: 1, 3: 1}


def test_assert_constant_per_patient_passes_when_truly_constant(tmp_path):
    rows = _patient_rows("p1", n_visits=2, )  # diagnosis defaults to 1 for every row
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    assert_constant_per_patient(df, DIAGNOSIS_COLUMN)  # must not raise


def test_assert_constant_per_patient_raises_on_violation(tmp_path):
    rows = [_row("p1", 0, 1, diagnosis=1), _row("p1", 1, 1, diagnosis=2)]  # same patient, different diagnosis
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    with pytest.raises(SchemaError, match="more than one distinct"):
        assert_constant_per_patient(df, DIAGNOSIS_COLUMN)


def test_summarize_diagnosis_groups_is_participant_level_not_row_level(tmp_path):
    """A patient with 4 rows (2 visits x 2 eyes) must count ONCE toward
    their diagnosis group, not 4 times."""
    rows = (
        _patient_rows("p1", n_visits=2, diagnosis=0)
        + _patient_rows("p2", n_visits=2, diagnosis=0)
        + _patient_rows("p3", n_visits=3, diagnosis=1)
    )
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    counts = summarize_diagnosis_groups(df)
    assert counts.to_dict() == {0: 2, 1: 1}
    assert counts.sum() == 3  # 3 patients, not 4+4+6=14 rows


def test_summarize_missingness_reports_row_level_counts(tmp_path):
    rows = _patient_rows("p1", n_visits=2, **{EDSS_COLUMN: None})
    rows += _patient_rows("p2", n_visits=2)  # EDSS present
    df = load_main_data(_write_main_xlsx(tmp_path, rows))

    result = summarize_missingness(df, [EDSS_COLUMN]).set_index("column")
    assert result.loc[EDSS_COLUMN, "n_total"] == 8
    assert result.loc[EDSS_COLUMN, "n_missing"] == 4


def test_summarize_missingness_raises_on_unknown_column(tmp_path):
    rows = _patient_rows("p1", n_visits=2)
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    with pytest.raises(SchemaError, match="not found"):
        summarize_missingness(df, ["not_a_real_column"])


# --- compare_main_and_reference ---

def test_compare_main_and_reference_finds_zero_mismatches_on_identical_data(tmp_path):
    rows = _patient_rows("p1", n_visits=2)
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = compare_main_and_reference(df, df.copy(), key_cols=[PATIENT_ID_COLUMN, VISIT_COLUMN, EYE_SIDE_COLUMN],
                                         compare_cols=[DIAGNOSIS_COLUMN, GCIPL_COLUMN]).set_index("column")
    assert result.loc[DIAGNOSIS_COLUMN, "n_mismatched"] == 0
    assert result.loc[GCIPL_COLUMN, "n_mismatched"] == 0
    assert result.loc[DIAGNOSIS_COLUMN, "n_compared"] == 4


def test_compare_main_and_reference_detects_a_real_mismatch(tmp_path):
    rows = _patient_rows("p1", n_visits=2)
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    other = df.copy()
    other.loc[0, GCIPL_COLUMN] = 999.0  # inject a real discrepancy

    result = compare_main_and_reference(df, other, key_cols=[PATIENT_ID_COLUMN, VISIT_COLUMN, EYE_SIDE_COLUMN],
                                         compare_cols=[GCIPL_COLUMN]).set_index("column")
    assert result.loc[GCIPL_COLUMN, "n_mismatched"] == 1


def test_compare_main_and_reference_treats_shared_nan_as_a_match_not_a_mismatch(tmp_path):
    rows = _patient_rows("p1", n_visits=2, **{GCIPL_COLUMN: None})
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = compare_main_and_reference(df, df.copy(), key_cols=[PATIENT_ID_COLUMN, VISIT_COLUMN, EYE_SIDE_COLUMN],
                                         compare_cols=[GCIPL_COLUMN]).set_index("column")
    assert result.loc[GCIPL_COLUMN, "n_mismatched"] == 0


def test_compare_main_and_reference_raises_on_duplicate_key(tmp_path):
    rows = _patient_rows("p1", n_visits=2)
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    with pytest.raises(SchemaError, match="duplicate"):
        compare_main_and_reference(df, df.copy(), key_cols=[PATIENT_ID_COLUMN], compare_cols=[GCIPL_COLUMN])


def test_compare_main_and_reference_raises_on_unmatched_rows(tmp_path):
    rows = _patient_rows("p1", n_visits=2)
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    other = df.iloc[1:].reset_index(drop=True)  # missing one row vs. df
    with pytest.raises(SchemaError, match="only one of the two files"):
        compare_main_and_reference(df, other, key_cols=[PATIENT_ID_COLUMN, VISIT_COLUMN, EYE_SIDE_COLUMN],
                                    compare_cols=[GCIPL_COLUMN])


# --- baseline selection / ON-history exclusion / eye averaging ---

def test_select_baseline_included_rows_picks_lowest_included_sequenz(tmp_path):
    rows = [
        _row("p1", 0, 1, oct_included=0), _row("p1", 1, 1, oct_included=0),  # visit 1 fully excluded
        _row("p1", 0, 2, oct_included=1), _row("p1", 1, 2, oct_included=1),  # visit 2 is the real baseline
        _row("p1", 0, 3, oct_included=1), _row("p1", 1, 3, oct_included=1),
    ]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    baseline = select_baseline_included_rows(df)
    assert len(baseline) == 2
    assert set(baseline[VISIT_COLUMN]) == {2}


def test_select_baseline_included_rows_keeps_single_eye_when_only_one_included(tmp_path):
    rows = [
        _row("p1", 0, 1, oct_included=1),  # only this eye is included at visit 1
        _row("p1", 1, 1, oct_included=0),
        _row("p1", 0, 2, oct_included=1),
        _row("p1", 1, 2, oct_included=1),
    ]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    baseline = select_baseline_included_rows(df)
    assert len(baseline) == 1  # visit 1's one included eye, not visit 2
    assert baseline.iloc[0][VISIT_COLUMN] == 1
    assert baseline.iloc[0][EYE_SIDE_COLUMN] == 0


def test_apply_on_history_eye_exclusion_drops_positive_flags_and_all_missing(tmp_path):
    rows = [
        _row("p1", 0, 1, RBNinVergangenheit=1),  # excluded: positive flag
        _row("p1", 1, 1),  # kept: all 0
        _row("p2", 0, 1, **{c: None for c in ON_EXCLUSION_COLUMNS}),  # excluded: all 3 missing
        _row("p2", 1, 1, HistoryofON_GCIPL=1),  # excluded: positive flag
    ]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    kept, stats = apply_on_history_eye_exclusion(df)

    assert stats["n_eyes_total"] == 4
    assert stats["n_eyes_excluded"] == 3
    assert stats["n_eyes_excluded_by_positive_flag"] == 2
    assert stats["n_eyes_excluded_by_all_missing"] == 1
    assert stats["n_eyes_kept"] == 1
    assert stats["n_patients_before"] == 2
    assert stats["n_patients_after"] == 1
    assert stats["n_patients_fully_excluded"] == 1  # p2 loses both eyes
    assert len(kept) == 1
    assert kept.iloc[0][PATIENT_ID_COLUMN] == "p1"


def test_average_eyes_to_participant_averages_present_eyes_and_keeps_participant_fields(tmp_path):
    rows = [
        _row("p1", 0, 1, diagnosis=1, center=2, age=50, **{GCIPL_COLUMN: 60.0}),
        _row("p1", 1, 1, diagnosis=1, center=2, age=50, **{GCIPL_COLUMN: 70.0}),
        _row("p2", 0, 1, diagnosis=0, center=3, age=30, **{GCIPL_COLUMN: 80.0}),  # single eye
    ]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    participant = average_eyes_to_participant(df).set_index(PATIENT_ID_COLUMN)

    assert participant.loc["p1", GCIPL_COLUMN] == 65.0  # mean(60, 70)
    assert participant.loc["p1", "n_eyes_averaged"] == 2
    assert participant.loc["p1", DIAGNOSIS_COLUMN] == 1
    assert participant.loc["p1", CENTER_COLUMN] == 2
    assert participant.loc["p1", AGE_COLUMN] == 50

    assert participant.loc["p2", GCIPL_COLUMN] == 80.0
    assert participant.loc["p2", "n_eyes_averaged"] == 1


def test_average_eyes_to_participant_raises_if_age_varies_within_patient(tmp_path):
    """A real invariant this pipeline relies on: every row passed in here
    is from the SAME baseline visit, so Age must be identical across a
    patient's remaining eye-rows. A violation means something upstream
    (e.g. accidentally mixing visits) broke that invariant."""
    rows = [_row("p1", 0, 1, age=50), _row("p1", 1, 1, age=51)]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    with pytest.raises(SchemaError, match="more than one distinct"):
        average_eyes_to_participant(df)


def test_assign_ms_vs_control_group_maps_every_real_code():
    diagnosis = pd.Series([0, 1, 2, 3])
    groups = assign_ms_vs_control_group(diagnosis)
    assert groups.tolist() == ["control", "MS", "MS", "MS"]
    assert groups.isna().sum() == 0  # unlike schizophrenia-OCT, every code maps to a group


# --- classify_edss_outcome_column ---

def test_classify_edss_outcome_column_true_once_per_patient_column(tmp_path):
    """A column recorded on exactly ONE visit per patient (never
    repeated), with a consistent value there, must classify as
    is_defined_once_per_patient=True."""
    rows = [
        _row("p1", 0, 1, EDSS_WorseStable_Binary=1), _row("p1", 1, 1, EDSS_WorseStable_Binary=1),
        _row("p1", 0, 2, EDSS_WorseStable_Binary=None), _row("p1", 1, 2, EDSS_WorseStable_Binary=None),
        _row("p2", 0, 1, EDSS_WorseStable_Binary=0), _row("p2", 1, 1, EDSS_WorseStable_Binary=0),
    ]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = classify_edss_outcome_column(df, "EDSS_WorseStable_Binary")

    assert result["is_defined_once_per_patient"] is True
    assert result["n_patients_with_data"] == 2
    assert result["n_patients_recorded_at_multiple_visits"] == 0
    assert result["n_patients_with_inconsistent_value"] == 0


def test_classify_edss_outcome_column_false_when_recorded_at_multiple_visits(tmp_path):
    """Mirrors the REAL finding on EDSS_WorseStable_Binary/_NextOCT_/
    _LastOCT_: recorded across multiple visits per patient, with some
    patients' value actually changing between those visits."""
    rows = [
        _row("p1", 0, 1, EDSS_WorseStable_Binary=1), _row("p1", 1, 1, EDSS_WorseStable_Binary=1),
        _row("p1", 0, 2, EDSS_WorseStable_Binary=0), _row("p1", 1, 2, EDSS_WorseStable_Binary=0),  # value changed
    ]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = classify_edss_outcome_column(df, "EDSS_WorseStable_Binary")

    assert result["is_defined_once_per_patient"] is False
    assert result["n_patients_recorded_at_multiple_visits"] == 1
    assert result["n_patients_with_inconsistent_value"] == 1


def test_classify_edss_outcome_column_reports_value_counts_including_nan(tmp_path):
    rows = [
        _row("p1", 0, 1, EDSS_WorseStable_Binary=1), _row("p1", 1, 1, EDSS_WorseStable_Binary=1),
        _row("p2", 0, 1, EDSS_WorseStable_Binary=0), _row("p2", 1, 1, EDSS_WorseStable_Binary=None),
    ]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = classify_edss_outcome_column(df, "EDSS_WorseStable_Binary")
    counts = result["value_counts"]
    assert sum(counts.values()) == 4  # total rows, including the NaN entry
    assert counts.get(1.0) == 2
    assert counts.get(0.0) == 1


# --- check_edss_consistency_and_validity ---

def test_check_edss_consistency_and_validity_passes_on_clean_data(tmp_path):
    rows = [_row("p1", 0, 1, **{EDSS_COLUMN: 3.5}), _row("p1", 1, 1, **{EDSS_COLUMN: 3.5})]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = check_edss_consistency_and_validity(df)
    assert result["passed"] is True
    assert result["n_inconsistent_visits"] == 0
    assert result["n_invalid_values"] == 0


def test_check_edss_consistency_and_validity_detects_eye_disagreement(tmp_path):
    """Regression guard mirroring the REAL finding: patient 349, visit 1
    in the actual source-data file has EDSS=3.5 on one eye-row and
    EDSS=4.0 on the other."""
    rows = [_row("p1", 0, 1, **{EDSS_COLUMN: 3.5}), _row("p1", 1, 1, **{EDSS_COLUMN: 4.0})]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = check_edss_consistency_and_validity(df)
    assert result["passed"] is False
    assert result["n_inconsistent_visits"] == 1
    assert result["inconsistent_visits"][0]["patient_id"] == "p1"
    assert result["inconsistent_visits"][0]["sequenz"] == 1
    assert result["inconsistent_visits"][0]["values"] == [3.5, 4.0]


def test_check_edss_consistency_and_validity_detects_invalid_value(tmp_path):
    rows = [_row("p1", 0, 1, **{EDSS_COLUMN: 2.3}), _row("p1", 1, 1, **{EDSS_COLUMN: 2.3})]  # not a half-point value
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = check_edss_consistency_and_validity(df)
    assert result["passed"] is False
    assert result["n_invalid_values"] == 2  # both eye-rows carry the invalid value
    assert result["invalid_values"] == [2.3]


def test_check_edss_consistency_and_validity_ignores_missing_values(tmp_path):
    rows = [_row("p1", 0, 1, **{EDSS_COLUMN: None}), _row("p1", 1, 1, **{EDSS_COLUMN: None})]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = check_edss_consistency_and_validity(df)
    assert result["passed"] is True  # NaN on both eyes is not a disagreement, and not an invalid value


# --- compute_baseline_and_final_edss ---

def test_compute_baseline_and_final_edss_picks_latest_qualifying_visit(tmp_path):
    rows = [
        _row("p1", 0, 1, **{EDSS_COLUMN: 2.0, VISIT_DATE_COLUMN: datetime.date(2018, 1, 1)}),
        _row("p1", 1, 1, **{EDSS_COLUMN: 2.0, VISIT_DATE_COLUMN: datetime.date(2018, 1, 1)}),
        _row("p1", 0, 2, oct_included=0, **{EDSS_COLUMN: 2.5, VISIT_DATE_COLUMN: datetime.date(2018, 6, 1)}),  # too soon
        _row("p1", 1, 2, oct_included=0, **{EDSS_COLUMN: 2.5, VISIT_DATE_COLUMN: datetime.date(2018, 6, 1)}),
        _row("p1", 0, 3, oct_included=0, **{EDSS_COLUMN: 3.0, VISIT_DATE_COLUMN: datetime.date(2019, 2, 1)}),  # qualifies
        _row("p1", 1, 3, oct_included=0, **{EDSS_COLUMN: 3.0, VISIT_DATE_COLUMN: datetime.date(2019, 2, 1)}),
        _row("p1", 0, 4, oct_included=0, **{EDSS_COLUMN: None, VISIT_DATE_COLUMN: datetime.date(2020, 1, 1)}),  # no EDSS
        _row("p1", 1, 4, oct_included=0, **{EDSS_COLUMN: None, VISIT_DATE_COLUMN: datetime.date(2020, 1, 1)}),
    ]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = compute_baseline_and_final_edss(df).set_index(PATIENT_ID_COLUMN)

    assert result.loc["p1", "baseline_edss"] == 2.0
    assert result.loc["p1", "final_edss"] == 3.0  # visit 3, not visit 2 (too soon) or visit 4 (no EDSS)
    assert result.loc["p1", "follow_up_years"] == pytest.approx((datetime.date(2019, 2, 1) - datetime.date(2018, 1, 1)).days / 365.25)


def test_compute_baseline_and_final_edss_does_not_require_final_visit_to_be_oct_included(tmp_path):
    """The task restricts BASELINE to OCT_included==1, but not the final
    visit -- a qualifying final visit with OCT_included==0 must still
    be picked up."""
    rows = [
        _row("p1", 0, 1, **{EDSS_COLUMN: 2.0, VISIT_DATE_COLUMN: datetime.date(2018, 1, 1)}),
        _row("p1", 1, 1, **{EDSS_COLUMN: 2.0, VISIT_DATE_COLUMN: datetime.date(2018, 1, 1)}),
        _row("p1", 0, 2, oct_included=0, **{EDSS_COLUMN: 4.0, VISIT_DATE_COLUMN: datetime.date(2019, 6, 1)}),
        _row("p1", 1, 2, oct_included=0, **{EDSS_COLUMN: 4.0, VISIT_DATE_COLUMN: datetime.date(2019, 6, 1)}),
    ]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = compute_baseline_and_final_edss(df).set_index(PATIENT_ID_COLUMN)
    assert result.loc["p1", "final_edss"] == 4.0


def test_compute_baseline_and_final_edss_nan_when_no_qualifying_visit(tmp_path):
    rows = [
        _row("p1", 0, 1, **{EDSS_COLUMN: 2.0, VISIT_DATE_COLUMN: datetime.date(2018, 1, 1)}),
        _row("p1", 1, 1, **{EDSS_COLUMN: 2.0, VISIT_DATE_COLUMN: datetime.date(2018, 1, 1)}),
        _row("p1", 0, 2, oct_included=0, **{EDSS_COLUMN: 2.5, VISIT_DATE_COLUMN: datetime.date(2018, 6, 1)}),  # too soon
        _row("p1", 1, 2, oct_included=0, **{EDSS_COLUMN: 2.5, VISIT_DATE_COLUMN: datetime.date(2018, 6, 1)}),
    ]
    df = load_main_data(_write_main_xlsx(tmp_path, rows))
    result = compute_baseline_and_final_edss(df).set_index(PATIENT_ID_COLUMN)
    assert pd.isna(result.loc["p1", "final_edss"])
    assert pd.isna(result.loc["p1", "follow_up_years"])
    assert result.loc["p1", "baseline_edss"] == 2.0  # baseline itself is still reported


# --- compute_edss_worsening_outcome ---

def test_compute_edss_worsening_outcome_uses_correct_threshold_per_baseline_bin():
    baseline = pd.Series([0.0, 0.0, 3.0, 3.0, 6.0, 6.0])
    final = pd.Series([1.5, 1.4, 4.0, 3.9, 6.5, 6.4])  # alternating meets/just-misses each threshold
    outcome = compute_edss_worsening_outcome(baseline, final)
    assert outcome.tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]


def test_compute_edss_worsening_outcome_nan_for_undefined_baseline_bin():
    """baseline_edss == 0.5 falls into NONE of the task's three bins --
    a real gap in the literal wording, must become NaN, not a guess."""
    baseline = pd.Series([0.5])
    final = pd.Series([3.0])
    outcome = compute_edss_worsening_outcome(baseline, final)
    assert pd.isna(outcome.iloc[0])


def test_compute_edss_worsening_outcome_nan_when_baseline_or_final_missing():
    baseline = pd.Series([np.nan, 2.0])
    final = pd.Series([3.0, np.nan])
    outcome = compute_edss_worsening_outcome(baseline, final)
    assert outcome.isna().all()
