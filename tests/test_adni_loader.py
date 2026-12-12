import numpy as np
import pandas as pd
import pytest

from neurovision.data.adni_loader import (
    AdniSchemaError,
    build_conversion_outcome,
    load_adnimerge,
    merge_medical_history_and_vitals,
)


def _make_adnimerge_csv(tmp_path, rows):
    """rows: list of dicts using REAL ADNIMERGE column names, matching the
    documented schema in ADNIMERGE_COLUMN_MAP."""
    path = tmp_path / "ADNIMERGE.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _make_medhist_csv(tmp_path, rows):
    """rows: list of dicts using REAL MEDHIST column names, matching the
    documented schema in MEDHIST_COLUMN_MAP."""
    path = tmp_path / "MEDHIST.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _make_vitals_csv(tmp_path, rows):
    """rows: list of dicts using REAL VITALS column names, matching the
    documented schema in VITALS_COLUMN_MAP."""
    path = tmp_path / "VITALS.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_adnimerge_raises_file_not_found_with_actionable_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Download ADNIMERGE.csv"):
        load_adnimerge(tmp_path / "does_not_exist.csv")


def test_load_adnimerge_raises_schema_error_on_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"RID": [1, 2], "AGE": [70, 75]}).to_csv(path, index=False)  # missing most columns
    with pytest.raises(AdniSchemaError, match="ADNIMERGE_COLUMN_MAP"):
        load_adnimerge(path)


def test_load_adnimerge_renames_to_internal_schema(tmp_path):
    path = _make_adnimerge_csv(tmp_path, [
        {"RID": 1, "AGE": 72, "PTGENDER": "Female", "PTEDUCAT": 16, "MMSE": 28,
         "APOE4": 1, "DX_bl": "CN", "DX": "CN", "VISCODE": "bl", "EXAMDATE": "2020-01-01",
         "Hippocampus": 6800, "Ventricles": 30000, "WholeBrain": 1050000, "Entorhinal": 3500,
         "Fusiform": 17500, "MidTemp": 19500, "ICV": 1500000},
    ])
    df = load_adnimerge(path)
    assert list(df.columns) == ["patient_id", "age", "sex_raw", "education_years", "mmse",
                                 "apoe4_alleles", "diagnosis_baseline", "diagnosis_current",
                                 "visit_code", "exam_date", "hippocampus", "ventricles",
                                 "whole_brain", "entorhinal", "fusiform", "mid_temp", "icv"]
    assert df.iloc[0]["patient_id"] == 1
    assert df.iloc[0]["hippocampus"] == 6800
    assert df.iloc[0]["icv"] == 1500000


def test_load_adnimerge_raises_schema_error_on_missing_brain_volume_column(tmp_path):
    """Real ADNIMERGE carries Hippocampus/Ventricles/etc. directly (unlike
    diabetes/cardiovascular_history/smoking/bmi, which need a separate
    MEDHIST/VITALS merge) — a CSV missing just one of these must still be
    caught the same way any other missing ADNIMERGE column is."""
    path = _make_adnimerge_csv(tmp_path, [
        {"RID": 1, "AGE": 72, "PTGENDER": "Female", "PTEDUCAT": 16, "MMSE": 28,
         "APOE4": 1, "DX_bl": "CN", "DX": "CN", "VISCODE": "bl", "EXAMDATE": "2020-01-01",
         "Ventricles": 30000, "WholeBrain": 1050000, "Entorhinal": 3500,
         "Fusiform": 17500, "MidTemp": 19500, "ICV": 1500000},  # missing Hippocampus
    ])
    with pytest.raises(AdniSchemaError, match=r"\['Hippocampus'\]"):
        load_adnimerge(path)


_BRAIN_VOLUMES = {"hippocampus": 6800, "ventricles": 30000, "whole_brain": 1050000,
                   "entorhinal": 3500, "fusiform": 17500, "mid_temp": 19500, "icv": 1500000}


def test_build_conversion_outcome_detects_real_converter():
    """A patient who starts MCI and later shows 'Dementia' should be
    flagged converted=1, with time_to_event_years matching that visit."""
    df = pd.DataFrame([
        {"patient_id": 1, "age": 74, "sex_raw": "Male", "education_years": 14, "mmse": 27,
         "apoe4_alleles": 2, "diagnosis_baseline": "MCI", "diagnosis_current": "MCI", "visit_code": "bl",
         **_BRAIN_VOLUMES},
        {"patient_id": 1, "age": 74, "sex_raw": "Male", "education_years": 14, "mmse": 24,
         "apoe4_alleles": 2, "diagnosis_baseline": "MCI", "diagnosis_current": "MCI", "visit_code": "m12",
         **_BRAIN_VOLUMES},
        {"patient_id": 1, "age": 74, "sex_raw": "Male", "education_years": 14, "mmse": 19,
         "apoe4_alleles": 2, "diagnosis_baseline": "MCI", "diagnosis_current": "Dementia", "visit_code": "m24",
         **_BRAIN_VOLUMES},
    ])
    out = build_conversion_outcome(df)
    row = out[out["patient_id"] == 1].iloc[0]
    assert row["converted_to_ad"] == 1
    assert row["time_to_event_years"] == 2.0  # m24
    assert row["sex"] == 1  # Male -> 1
    assert row["hippocampus"] == 6800


def test_build_conversion_outcome_censors_non_converter_at_last_visit():
    df = pd.DataFrame([
        {"patient_id": 2, "age": 68, "sex_raw": "Female", "education_years": 18, "mmse": 29,
         "apoe4_alleles": 0, "diagnosis_baseline": "CN", "diagnosis_current": "CN", "visit_code": "bl",
         **_BRAIN_VOLUMES},
        {"patient_id": 2, "age": 68, "sex_raw": "Female", "education_years": 18, "mmse": 29,
         "apoe4_alleles": 0, "diagnosis_baseline": "CN", "diagnosis_current": "CN", "visit_code": "m36",
         **_BRAIN_VOLUMES},
    ])
    out = build_conversion_outcome(df)
    row = out[out["patient_id"] == 2].iloc[0]
    assert row["converted_to_ad"] == 0
    assert row["time_to_event_years"] == 3.0  # censored at last visit, m36
    assert row["sex"] == 0  # Female -> 0


def test_build_conversion_outcome_excludes_baseline_dementia_patients():
    """A patient who already has Dementia at baseline must be excluded
    entirely from the prediction cohort, per the locked SAP (this is a
    PREDICTION study, not a diagnosis study)."""
    df = pd.DataFrame([
        {"patient_id": 3, "age": 80, "sex_raw": "Male", "education_years": 12, "mmse": 15,
         "apoe4_alleles": 2, "diagnosis_baseline": "Dementia", "diagnosis_current": "Dementia", "visit_code": "bl",
         **_BRAIN_VOLUMES},
        {"patient_id": 4, "age": 70, "sex_raw": "Male", "education_years": 12, "mmse": 28,
         "apoe4_alleles": 0, "diagnosis_baseline": "CN", "diagnosis_current": "CN", "visit_code": "bl",
         **_BRAIN_VOLUMES},
    ])
    out = build_conversion_outcome(df)
    assert 3 not in out["patient_id"].values
    assert 4 in out["patient_id"].values


def test_build_conversion_outcome_raises_on_unrecognized_visit_code():
    df = pd.DataFrame([
        {"patient_id": 5, "age": 70, "sex_raw": "Male", "education_years": 12, "mmse": 28,
         "apoe4_alleles": 0, "diagnosis_baseline": "CN", "diagnosis_current": "CN", "visit_code": "bl",
         **_BRAIN_VOLUMES},
        {"patient_id": 5, "age": 70, "sex_raw": "Male", "education_years": 12, "mmse": 28,
         "apoe4_alleles": 0, "diagnosis_baseline": "CN", "diagnosis_current": "CN", "visit_code": "m999_typo",
         **_BRAIN_VOLUMES},
    ])
    with pytest.raises(AdniSchemaError, match="Unrecognized ADNI visit codes"):
        build_conversion_outcome(df)


def test_build_conversion_outcome_leaves_nan_for_missing_brain_volumes():
    """Real coverage of Hippocampus/Ventricles/etc. is partial (~85% of
    baseline rows) — a patient without an MRI must come through with NaN
    in these fields, not raise or get silently dropped/imputed."""
    volumes_missing = {k: np.nan for k in _BRAIN_VOLUMES}
    df = pd.DataFrame([
        {"patient_id": 6, "age": 70, "sex_raw": "Male", "education_years": 12, "mmse": 28,
         "apoe4_alleles": 0, "diagnosis_baseline": "CN", "diagnosis_current": "CN", "visit_code": "bl",
         **volumes_missing},
    ])
    out = build_conversion_outcome(df)
    row = out[out["patient_id"] == 6].iloc[0]
    assert pd.isna(row["hippocampus"])
    assert pd.isna(row["icv"])


def _make_cohort_df():
    return pd.DataFrame(
        [
            {"patient_id": 1, "age": 74, "sex": 1, "education_years": 14, "mmse": 27,
             "apoe4_alleles": 2, "time_to_event_years": 2.0, "converted_to_ad": 1},
            {"patient_id": 2, "age": 68, "sex": 0, "education_years": 18, "mmse": 29,
             "apoe4_alleles": 0, "time_to_event_years": 3.0, "converted_to_ad": 0},
        ]
    )


def test_merge_medical_history_raises_file_not_found_with_actionable_message(tmp_path):
    vitals_path = _make_vitals_csv(tmp_path, [
        {"RID": 1, "VISCODE": "bl", "VSWEIGHT": 70, "VSWTUNIT": 2, "VSHEIGHT": 175, "VSHTUNIT": 2},
    ])
    with pytest.raises(FileNotFoundError, match="Download MEDHIST.csv"):
        merge_medical_history_and_vitals(_make_cohort_df(), tmp_path / "does_not_exist.csv", vitals_path)


def test_merge_vitals_raises_file_not_found_with_actionable_message(tmp_path):
    medhist_path = _make_medhist_csv(tmp_path, [
        {"RID": 1, "MH4CARD": 1, "MH9ENDO": 0, "MH16SMOK": 0},
    ])
    with pytest.raises(FileNotFoundError, match="Download VITALS.csv"):
        merge_medical_history_and_vitals(_make_cohort_df(), medhist_path, tmp_path / "does_not_exist.csv")


def test_merge_raises_schema_error_on_missing_medhist_columns(tmp_path):
    medhist_path = tmp_path / "bad_medhist.csv"
    pd.DataFrame({"RID": [1, 2]}).to_csv(medhist_path, index=False)  # missing MH4CARD/MH9ENDO/MH16SMOK
    vitals_path = _make_vitals_csv(tmp_path, [
        {"RID": 1, "VISCODE": "bl", "VSWEIGHT": 70, "VSWTUNIT": 2, "VSHEIGHT": 175, "VSHTUNIT": 2},
    ])
    with pytest.raises(AdniSchemaError, match="MEDHIST_COLUMN_MAP"):
        merge_medical_history_and_vitals(_make_cohort_df(), medhist_path, vitals_path)


def test_merge_raises_schema_error_on_missing_vitals_columns(tmp_path):
    medhist_path = _make_medhist_csv(tmp_path, [
        {"RID": 1, "MH4CARD": 1, "MH9ENDO": 0, "MH16SMOK": 0},
    ])
    vitals_path = tmp_path / "bad_vitals.csv"
    pd.DataFrame({"RID": [1], "VISCODE": ["bl"]}).to_csv(vitals_path, index=False)  # missing weight/height
    with pytest.raises(AdniSchemaError, match="VITALS_COLUMN_MAP"):
        merge_medical_history_and_vitals(_make_cohort_df(), medhist_path, vitals_path)


def test_merge_adds_medhist_and_bmi_columns_metric_units(tmp_path):
    medhist_path = _make_medhist_csv(tmp_path, [
        {"RID": 1, "MH4CARD": 1, "MH9ENDO": 1, "MH16SMOK": 0},
        {"RID": 2, "MH4CARD": 0, "MH9ENDO": 0, "MH16SMOK": 1},
    ])
    vitals_path = _make_vitals_csv(tmp_path, [
        {"RID": 1, "VISCODE": "bl", "VSWEIGHT": 70, "VSWTUNIT": 2, "VSHEIGHT": 175, "VSHTUNIT": 2},
        {"RID": 2, "VISCODE": "bl", "VSWEIGHT": 60, "VSWTUNIT": 2, "VSHEIGHT": 160, "VSHTUNIT": 2},
    ])
    out = merge_medical_history_and_vitals(_make_cohort_df(), medhist_path, vitals_path)

    row1 = out[out["patient_id"] == 1].iloc[0]
    assert row1["cardiovascular_history"] == 1
    assert row1["diabetes"] == 1
    assert row1["smoking"] == 0
    assert row1["bmi"] == pytest.approx(70 / 1.75**2, rel=1e-6)

    row2 = out[out["patient_id"] == 2].iloc[0]
    assert row2["cardiovascular_history"] == 0
    assert row2["diabetes"] == 0
    assert row2["smoking"] == 1
    assert row2["bmi"] == pytest.approx(60 / 1.60**2, rel=1e-6)


def test_merge_converts_imperial_units_for_bmi(tmp_path):
    """VSWTUNIT/VSHTUNIT == 1 means pounds/inches, not kg/cm."""
    medhist_path = _make_medhist_csv(tmp_path, [
        {"RID": 1, "MH4CARD": 0, "MH9ENDO": 0, "MH16SMOK": 0},
    ])
    vitals_path = _make_vitals_csv(tmp_path, [
        {"RID": 1, "VISCODE": "bl", "VSWEIGHT": 154, "VSWTUNIT": 1, "VSHEIGHT": 68, "VSHTUNIT": 1},
    ])
    out = merge_medical_history_and_vitals(_make_cohort_df(), medhist_path, vitals_path)

    row1 = out[out["patient_id"] == 1].iloc[0]
    expected_kg = 154 / 2.20462
    expected_m = 68 / 39.3701
    assert row1["bmi"] == pytest.approx(expected_kg / expected_m**2, rel=1e-6)


def test_merge_uses_only_baseline_vitals_row(tmp_path):
    """VITALS is longitudinal; a later-visit row must not be used for bmi."""
    medhist_path = _make_medhist_csv(tmp_path, [
        {"RID": 1, "MH4CARD": 0, "MH9ENDO": 0, "MH16SMOK": 0},
    ])
    vitals_path = _make_vitals_csv(tmp_path, [
        {"RID": 1, "VISCODE": "bl", "VSWEIGHT": 70, "VSWTUNIT": 2, "VSHEIGHT": 175, "VSHTUNIT": 2},
        {"RID": 1, "VISCODE": "m12", "VSWEIGHT": 90, "VSWTUNIT": 2, "VSHEIGHT": 175, "VSHTUNIT": 2},
    ])
    out = merge_medical_history_and_vitals(_make_cohort_df(), medhist_path, vitals_path)

    row1 = out[out["patient_id"] == 1].iloc[0]
    assert row1["bmi"] == pytest.approx(70 / 1.75**2, rel=1e-6)


def test_merge_falls_back_to_screening_vitals_when_no_bl_row(tmp_path):
    """Some ADNI phases only record vitals at screening ('sc' or, for
    ADNI4, '4_sc'), never a separate 'bl' row -- those must still be used
    for bmi rather than leaving the patient NaN."""
    medhist_path = _make_medhist_csv(tmp_path, [
        {"RID": 1, "MH4CARD": 0, "MH9ENDO": 0, "MH16SMOK": 0},
        {"RID": 2, "MH4CARD": 0, "MH9ENDO": 0, "MH16SMOK": 0},
    ])
    vitals_path = _make_vitals_csv(tmp_path, [
        {"RID": 1, "VISCODE": "sc", "VSWEIGHT": 70, "VSWTUNIT": 2, "VSHEIGHT": 175, "VSHTUNIT": 2},
        {"RID": 2, "VISCODE": "4_sc", "VSWEIGHT": 60, "VSWTUNIT": 2, "VSHEIGHT": 160, "VSHTUNIT": 2},
    ])
    out = merge_medical_history_and_vitals(_make_cohort_df(), medhist_path, vitals_path)

    row1 = out[out["patient_id"] == 1].iloc[0]
    assert row1["bmi"] == pytest.approx(70 / 1.75**2, rel=1e-6)
    row2 = out[out["patient_id"] == 2].iloc[0]
    assert row2["bmi"] == pytest.approx(60 / 1.60**2, rel=1e-6)


def test_merge_prefers_bl_vitals_over_screening_row(tmp_path):
    """When a patient has both a screening and a real 'bl' vitals row, the
    'bl' row must win."""
    medhist_path = _make_medhist_csv(tmp_path, [
        {"RID": 1, "MH4CARD": 0, "MH9ENDO": 0, "MH16SMOK": 0},
    ])
    vitals_path = _make_vitals_csv(tmp_path, [
        {"RID": 1, "VISCODE": "sc", "VSWEIGHT": 90, "VSWTUNIT": 2, "VSHEIGHT": 175, "VSHTUNIT": 2},
        {"RID": 1, "VISCODE": "bl", "VSWEIGHT": 70, "VSWTUNIT": 2, "VSHEIGHT": 175, "VSHTUNIT": 2},
    ])
    out = merge_medical_history_and_vitals(_make_cohort_df(), medhist_path, vitals_path)

    row1 = out[out["patient_id"] == 1].iloc[0]
    assert row1["bmi"] == pytest.approx(70 / 1.75**2, rel=1e-6)


def test_merge_leaves_nan_for_patients_missing_from_medhist_or_vitals(tmp_path):
    """A left merge must not drop cohort patients absent from MEDHIST/VITALS."""
    medhist_path = _make_medhist_csv(tmp_path, [
        {"RID": 1, "MH4CARD": 1, "MH9ENDO": 0, "MH16SMOK": 0},
    ])
    vitals_path = _make_vitals_csv(tmp_path, [
        {"RID": 1, "VISCODE": "bl", "VSWEIGHT": 70, "VSWTUNIT": 2, "VSHEIGHT": 175, "VSHTUNIT": 2},
    ])
    out = merge_medical_history_and_vitals(_make_cohort_df(), medhist_path, vitals_path)

    assert len(out) == 2
    row2 = out[out["patient_id"] == 2].iloc[0]
    assert pd.isna(row2["cardiovascular_history"])
    assert pd.isna(row2["diabetes"])
    assert pd.isna(row2["smoking"])
    assert pd.isna(row2["bmi"])
