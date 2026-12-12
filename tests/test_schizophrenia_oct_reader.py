import numpy as np
import pandas as pd
import pytest

from neurovision.data.schizophrenia_oct_reader import (
    CONTROL_CODE,
    EXCLUDED_CODES,
    EYE_LEVEL_COLUMNS,
    PARTICIPANT_LEVEL_COLUMNS,
    PATIENT_CODES,
    SchemaError,
    assign_combined_group,
    load_raw,
    summarize_age_sex_by_diagnosis,
    summarize_diagnosis_counts,
    summarize_eye_counts,
    summarize_missingness,
    to_participant_level,
    to_participant_level_eye_averaged,
)

ALL_COLUMNS = ["id", "eye"] + PARTICIPANT_LEVEL_COLUMNS + EYE_LEVEL_COLUMNS


def _row(
    id_, eye, age=40, sex="f", diagnosis=1, t1d=0, t2d=0, hypertension=0, smoking=0,
    bmi=25.0, illness_duration=np.nan, **eye_vals,
):
    row = {
        "id": id_,
        "eye": eye,
        "age": age,
        "sex": sex,
        "diagnosis": diagnosis,
        "t1d": t1d,
        "t2d": t2d,
        "hypertension": hypertension,
        "smoking": smoking,
        "bmi": bmi,
        "illness_duration": illness_duration,
    }
    for col in EYE_LEVEL_COLUMNS:
        row[col] = eye_vals.get(col, 100.0)
    return row


def _write_csv(tmp_path, rows):
    path = tmp_path / "data.csv"
    pd.DataFrame(rows, columns=ALL_COLUMNS).to_csv(path, index=False)
    return path


def test_load_raw_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "does_not_exist.csv")


def test_load_raw_raises_on_missing_expected_column(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame([{"id": "a", "eye": "OD"}]).to_csv(path, index=False)
    with pytest.raises(SchemaError, match="expected column"):
        load_raw(path)


def test_load_raw_treats_literal_na_token_as_missing(tmp_path):
    """Regression guard for the real file's missingness convention: the
    literal string 'NA' must parse to a null, not the string 'NA'."""
    path = tmp_path / "data.csv"
    path.write_text(
        "id,eye,age,sex,diagnosis,t1d,t2d,hypertension,smoking,bmi,illness_duration,"
        + ",".join(EYE_LEVEL_COLUMNS)
        + "\n"
        + "a,OD,40,f,1,0,0,0,0,25.0,NA," + ",".join(["NA"] * len(EYE_LEVEL_COLUMNS)) + "\n"
    )
    df = load_raw(path)
    assert df.loc[0, "mgcipl"] is None or pd.isna(df.loc[0, "mgcipl"])


def test_summarize_eye_counts_distinguishes_1_vs_2_eye_ids(tmp_path):
    rows = [
        _row("p1", "OD"), _row("p1", "OS"),
        _row("p2", "OD"), _row("p2", "OS"),
        _row("p3", "OD"),  # only one eye
    ]
    df = load_raw(_write_csv(tmp_path, rows))
    counts = summarize_eye_counts(df)
    assert counts == {"n_unique_ids": 3, "n_ids_with_1_eye": 1, "n_ids_with_2_eyes": 2}


def test_summarize_eye_counts_raises_on_duplicated_eye(tmp_path):
    rows = [_row("p1", "OD"), _row("p1", "OD")]  # same eye twice, real structural surprise
    df = load_raw(_write_csv(tmp_path, rows))
    with pytest.raises(SchemaError, match="duplicated eye"):
        summarize_eye_counts(df)


def test_summarize_eye_counts_raises_on_more_than_2_rows(tmp_path):
    rows = [_row("p1", "OD"), _row("p1", "OS")]
    df = load_raw(_write_csv(tmp_path, rows))
    df = pd.concat([df, df.iloc[[0]].assign(eye="OU")], ignore_index=True)  # fabricate a 3rd row
    with pytest.raises(SchemaError, match="more than 2 eye rows"):
        summarize_eye_counts(df)


def test_to_participant_level_collapses_to_one_row_per_id(tmp_path):
    rows = [
        _row("p1", "OD", age=30, diagnosis=1),
        _row("p1", "OS", age=30, diagnosis=1),
        _row("p2", "OD", age=50, diagnosis=2),
    ]
    df = load_raw(_write_csv(tmp_path, rows))
    participant_df = to_participant_level(df)
    assert len(participant_df) == 2
    assert set(participant_df["id"]) == {"p1", "p2"}
    assert participant_df.set_index("id").loc["p1", "age"] == 30


def test_to_participant_level_raises_on_inconsistent_participant_field(tmp_path):
    """If age (or any participant-level field) disagrees between a
    patient's two eye rows, that's a real data-integrity surprise and must
    raise, not silently pick one row's value."""
    rows = [
        _row("p1", "OD", age=30),
        _row("p1", "OS", age=99),  # inconsistent
    ]
    df = load_raw(_write_csv(tmp_path, rows))
    with pytest.raises(SchemaError, match="inconsistent values"):
        to_participant_level(df)


def test_summarize_diagnosis_counts_is_participant_level_not_row_level(tmp_path):
    """A patient with 2 eye rows must count ONCE toward their diagnosis
    group, not twice."""
    rows = [
        _row("p1", "OD", diagnosis=1), _row("p1", "OS", diagnosis=1),
        _row("p2", "OD", diagnosis=1), _row("p2", "OS", diagnosis=1),
        _row("p3", "OD", diagnosis=2),  # 1 eye only
    ]
    df = load_raw(_write_csv(tmp_path, rows))
    participant_df = to_participant_level(df)
    counts = summarize_diagnosis_counts(participant_df)
    assert counts.to_dict() == {1: 2, 2: 1}
    assert counts.sum() == 3  # participants, not the 5 underlying eye rows


def test_summarize_missingness_uses_participant_denominator_for_participant_columns(tmp_path):
    """age is a participant-level column: 1 participant missing age out of
    2 participants (not out of 3 eye rows) must read as 50%, not 33%."""
    rows = [
        _row("p1", "OD", age=np.nan), _row("p1", "OS", age=np.nan),
        _row("p2", "OD", age=40),
    ]
    df = load_raw(_write_csv(tmp_path, rows))
    participant_df = to_participant_level(df)
    result = summarize_missingness(df, participant_df, ["age"]).set_index("column")
    assert result.loc["age", "level"] == "participant"
    assert result.loc["age", "n_total"] == 2
    assert result.loc["age", "n_missing"] == 1
    assert result.loc["age", "pct_missing"] == 50.0


def test_summarize_missingness_uses_eye_row_denominator_for_eye_level_columns(tmp_path):
    """mgcipl is an eye-level column: missing on exactly 1 of 3 eye rows
    must read as 1/3, not folded into participant counts."""
    rows = [
        _row("p1", "OD", mgcipl=np.nan), _row("p1", "OS", mgcipl=80.0),
        _row("p2", "OD", mgcipl=85.0),
    ]
    df = load_raw(_write_csv(tmp_path, rows))
    participant_df = to_participant_level(df)
    result = summarize_missingness(df, participant_df, ["mgcipl"]).set_index("column")
    assert result.loc["mgcipl", "level"] == "eye_row"
    assert result.loc["mgcipl", "n_total"] == 3
    assert result.loc["mgcipl", "n_missing"] == 1


def test_summarize_missingness_raises_on_unclassified_column(tmp_path):
    rows = [_row("p1", "OD")]
    df = load_raw(_write_csv(tmp_path, rows))
    participant_df = to_participant_level(df)
    with pytest.raises(SchemaError, match="not in PARTICIPANT_LEVEL_COLUMNS"):
        summarize_missingness(df, participant_df, ["not_a_real_column"])


def test_summarize_age_sex_by_diagnosis_groups_correctly(tmp_path):
    rows = [
        _row("p1", "OD", age=30, sex="f", diagnosis=1), _row("p1", "OS", age=30, sex="f", diagnosis=1),
        _row("p2", "OD", age=50, sex="m", diagnosis=1),
        _row("p3", "OD", age=20, sex="f", diagnosis=2), _row("p3", "OS", age=20, sex="f", diagnosis=2),
    ]
    df = load_raw(_write_csv(tmp_path, rows))
    participant_df = to_participant_level(df)
    by_diag = summarize_age_sex_by_diagnosis(participant_df).set_index("diagnosis")

    assert by_diag.loc[1, "n"] == 2
    assert by_diag.loc[1, "age_mean"] == 40.0  # mean(30, 50)
    assert by_diag.loc[1, "sex_counts"] == {"f": 1, "m": 1}

    assert by_diag.loc[2, "n"] == 1
    assert by_diag.loc[2, "age_mean"] == 20.0
    assert np.isnan(by_diag.loc[2, "age_sd"])  # single-participant group, sd undefined
    assert by_diag.loc[2, "sex_counts"] == {"f": 1}


def test_assign_combined_group_maps_codes_per_codebook():
    diagnosis = pd.Series([1, 2, 3, 4])
    groups = assign_combined_group(diagnosis)
    assert groups.tolist()[:3] == ["control", "patient", "patient"]
    assert pd.isna(groups.iloc[3])  # code 4 excluded, not forced into either group


def test_assign_combined_group_constants_match_codebook():
    assert CONTROL_CODE == 1
    assert PATIENT_CODES == (2, 3)
    assert EXCLUDED_CODES == (4,)


def test_to_participant_level_eye_averaged_averages_present_eyes_only(tmp_path):
    """mgcipl=80 on OD, missing on OS -> averaged value must be 80 (the
    one real measurement), not NaN from a naive two-eye mean."""
    rows = [
        _row("p1", "OD", mgcipl=80.0), _row("p1", "OS", mgcipl=np.nan),
        _row("p2", "OD", mgcipl=60.0), _row("p2", "OS", mgcipl=70.0),
        _row("p3", "OD", mgcipl=50.0),  # single eye only
    ]
    df = load_raw(_write_csv(tmp_path, rows))
    averaged = to_participant_level_eye_averaged(df).set_index("id")

    assert averaged.loc["p1", "mgcipl"] == 80.0
    assert averaged.loc["p1", "n_eyes"] == 2
    assert averaged.loc["p2", "mgcipl"] == 65.0  # mean(60, 70)
    assert averaged.loc["p2", "n_eyes"] == 2
    assert averaged.loc["p3", "mgcipl"] == 50.0
    assert averaged.loc["p3", "n_eyes"] == 1


def test_to_participant_level_eye_averaged_is_nan_only_when_both_eyes_missing(tmp_path):
    rows = [_row("p1", "OD", mgcipl=np.nan), _row("p1", "OS", mgcipl=np.nan)]
    df = load_raw(_write_csv(tmp_path, rows))
    averaged = to_participant_level_eye_averaged(df).set_index("id")
    assert np.isnan(averaged.loc["p1", "mgcipl"])


def test_to_participant_level_eye_averaged_keeps_participant_level_columns(tmp_path):
    rows = [
        _row("p1", "OD", age=30, bmi=22.0, diagnosis=2),
        _row("p1", "OS", age=30, bmi=22.0, diagnosis=2),
    ]
    df = load_raw(_write_csv(tmp_path, rows))
    averaged = to_participant_level_eye_averaged(df).set_index("id")
    assert averaged.loc["p1", "age"] == 30
    assert averaged.loc["p1", "bmi"] == 22.0
    assert averaged.loc["p1", "diagnosis"] == 2
