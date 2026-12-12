import pandas as pd
import pytest

from neurovision.data.ms_oct_large_reader import EDSS_WORSE_STABLE_COLUMNS, PATIENT_ID_COLUMN, VISIT_COLUMN
from neurovision.pipeline.run_ms_oct_large_prognosis_test import (
    CheckFailedError,
    run_check1_choose_outcome_column,
)


def test_run_check1_passes_and_chooses_the_once_per_patient_column():
    rows = [
        {PATIENT_ID_COLUMN: "p1", VISIT_COLUMN: 1, "EDSS_WorseStable_LastOCT_Binary": 1},
        {PATIENT_ID_COLUMN: "p1", VISIT_COLUMN: 2, "EDSS_WorseStable_LastOCT_Binary": None},
        {PATIENT_ID_COLUMN: "p2", VISIT_COLUMN: 1, "EDSS_WorseStable_LastOCT_Binary": 0},
        # the OTHER two columns are recorded at multiple visits with a changing value,
        # so they must NOT qualify, leaving LastOCT as the only valid choice.
        {PATIENT_ID_COLUMN: "p1", VISIT_COLUMN: 1, "EDSS_WorseStable_Binary": 1},
        {PATIENT_ID_COLUMN: "p1", VISIT_COLUMN: 2, "EDSS_WorseStable_Binary": 0},
    ]
    df = pd.DataFrame(rows)
    for col in EDSS_WORSE_STABLE_COLUMNS:
        if col not in df.columns:
            df[col] = None

    chosen = run_check1_choose_outcome_column(df)
    assert chosen["column"] == "EDSS_WorseStable_LastOCT_Binary"
    assert chosen["is_defined_once_per_patient"] is True


def test_run_check1_raises_when_none_qualifies_matching_the_real_finding():
    """Mirrors the REAL result on the actual dataset: every one of the
    three columns is recorded at multiple visits per patient with the
    value sometimes changing -- none qualifies, so CHECK 1 must raise."""
    rows = []
    for col in EDSS_WORSE_STABLE_COLUMNS:
        rows.append({PATIENT_ID_COLUMN: "p1", VISIT_COLUMN: 1, col: 1})
        rows.append({PATIENT_ID_COLUMN: "p1", VISIT_COLUMN: 2, col: 0})  # recorded again, value changes
    df = pd.DataFrame(rows).groupby([PATIENT_ID_COLUMN, VISIT_COLUMN], as_index=False).first()
    for col in EDSS_WORSE_STABLE_COLUMNS:
        if col not in df.columns:
            df[col] = None

    with pytest.raises(CheckFailedError, match="CHECK 1 FAILED"):
        run_check1_choose_outcome_column(df)


def test_run_check1_tie_breaks_deterministically_when_multiple_columns_qualify():
    rows = [
        {PATIENT_ID_COLUMN: "p1", VISIT_COLUMN: 1, "EDSS_WorseStable_Binary": 1, "EDSS_WorseStable_LastOCT_Binary": 1},
    ]
    df = pd.DataFrame(rows)
    for col in EDSS_WORSE_STABLE_COLUMNS:
        if col not in df.columns:
            df[col] = None

    chosen = run_check1_choose_outcome_column(df)
    # Both qualify (each recorded on exactly one visit); alphabetically
    # first column name wins, deterministically.
    assert chosen["column"] == sorted(["EDSS_WorseStable_Binary", "EDSS_WorseStable_LastOCT_Binary"])[0]
