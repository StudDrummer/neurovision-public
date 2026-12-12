"""
Reader for the REAL Boudriot et al. (2022) schizophrenia OCT/OCTA dataset
(Zenodo 5813675, "Retinal thickness and vascularization in schizophrenia
spectrum disorders"). CONFIRMED REAL FORMAT (2026-10-05, read directly off
~/neurovision_data/schizophrenia_oct/data.csv): one row per EYE (not per
participant) -- 269 rows, 137 unique ids, 132 ids with both OD and OS rows,
5 ids with only one eye row (no duplicate eye within an id, confirmed
across the full file). NA is written as the literal string "NA" --
pandas.read_csv's default na_values already covers this, no override
needed.

Columns split into two levels, confirmed by direct inspection (every
participant-level column below has zero within-id disagreement across its
1-2 eye rows in the real file):
  - PARTICIPANT_LEVEL_COLUMNS: one real value per id, just duplicated onto
    every eye row of that id. Missingness/summaries for these must be
    computed after collapsing to one row per id (see to_participant_level)
    -- counting eye rows here would double-count the same person.
  - EYE_LEVEL_COLUMNS: a genuine per-eye OCT/OCTA measurement (can differ
    between OD/OS for the same id). Missingness for these is computed over
    eye rows, since a missing left-eye scan doesn't imply a missing
    right-eye scan for the same person.

PHASE 2 UPDATE (2026-10-05): the dataset's own README (not locally
available in Phase 1, since we only had data.csv) gives the real
diagnosis codebook: 1=healthy control, 2=schizophrenia,
3=schizoaffective disorder, 4=brief psychotic disorder. See
DIAGNOSIS_LABELS and assign_combined_group below -- diagnosis is no
longer reported as a bare integer code now that the mapping is confirmed
from the dataset's own documentation rather than guessed.

Also exposes bmi and illness_duration (PARTICIPANT_LEVEL_COLUMNS,
confirmed real: both identical across a participant's eye rows, same as
every other participant-level field). illness_duration is confirmed
real-missing for EVERY one of the 72 control participants (diagnosis=1)
-- not a data-quality bug, just not applicable/not recorded for people
without the diagnosis illness_duration describes -- and for 2 of the 47
schizophrenia (diagnosis=2) participants; 0 missing for schizoaffective
(diagnosis=3) and brief psychotic (diagnosis=4).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from neurovision.config import SCHIZOPHRENIA_OCT_RAW_DIR

ID_COLUMN = "id"
EYE_COLUMN = "eye"
DIAGNOSIS_COLUMN = "diagnosis"

# Confirmed real: identical across both eye rows of the same id (see module
# docstring) -- one true value per participant.
PARTICIPANT_LEVEL_COLUMNS = [
    "age", "sex", "diagnosis", "t1d", "t2d", "hypertension", "smoking", "bmi", "illness_duration",
]
# Confirmed real: genuine per-eye OCT/OCTA measurements, can differ OD vs OS.
EYE_LEVEL_COLUMNS = ["mgcipl", "mrnfl", "prnfl_mean", "vd_etdrs_inner_ring", "faz_area", "mac_signal_strength"]

# Real diagnosis codebook, from the dataset's own README (Boudriot et al.
# 2022 / Zenodo 5813675) -- not guessed; see module docstring.
DIAGNOSIS_LABELS = {
    1: "control",
    2: "schizophrenia",
    3: "schizoaffective_disorder",
    4: "brief_psychotic_disorder",
}
CONTROL_CODE = 1
PATIENT_CODES = (2, 3)  # combined "patient" group for the primary analyses
EXCLUDED_CODES = (4,)  # confirmed real n=1 participant -- excluded by task design, not a bug


class SchemaError(RuntimeError):
    pass


def load_raw(csv_path: Path = SCHIZOPHRENIA_OCT_RAW_DIR / "data.csv") -> pd.DataFrame:
    """One row per eye, straight off the real CSV -- no dedup, no collapsing."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found.")
    df = pd.read_csv(csv_path)
    for col in [ID_COLUMN, EYE_COLUMN] + PARTICIPANT_LEVEL_COLUMNS + EYE_LEVEL_COLUMNS:
        if col not in df.columns:
            raise SchemaError(f"{csv_path}: expected column {col!r}, not found.")
    return df


def to_participant_level(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse eye-level df to one row per id, keeping only
    PARTICIPANT_LEVEL_COLUMNS. Raises if any id disagrees with itself on
    one of those columns across its eye rows -- would mean the "one real
    value per id" assumption this module relies on no longer holds for
    this data, rather than silently picking one row.
    """
    cols = [ID_COLUMN] + PARTICIPANT_LEVEL_COLUMNS
    grouped = df[cols].groupby(ID_COLUMN, sort=False)
    n_unique = grouped.nunique(dropna=False)
    inconsistent = n_unique[(n_unique > 1).any(axis=1)]
    if len(inconsistent):
        raise SchemaError(
            f"{len(inconsistent)} id(s) have inconsistent values across eye rows for "
            f"participant-level column(s): {sorted(inconsistent.index)} -- inspect before "
            f"trusting participant-level collapsing."
        )
    return grouped.first().reset_index()


def summarize_eye_counts(df: pd.DataFrame) -> dict:
    """
    Number of unique ids, and how many have 1 vs 2 eye rows. Raises if any
    id has more than 2 rows or a duplicated eye value -- both would mean a
    real structural surprise in this dataset, not the 1-or-2-eyes-per-id
    archive confirmed on 2026-10-05.
    """
    per_id = df.groupby(ID_COLUMN)[EYE_COLUMN]
    n_rows = per_id.size()
    too_many = n_rows[n_rows > 2]
    if len(too_many):
        raise SchemaError(f"id(s) with more than 2 eye rows: {too_many.to_dict()}")

    dup_eye = per_id.apply(lambda s: bool(s.duplicated().any()))
    dup_ids = dup_eye[dup_eye].index.tolist()
    if dup_ids:
        raise SchemaError(f"id(s) with a duplicated eye value: {dup_ids}")

    return {
        "n_unique_ids": int(n_rows.shape[0]),
        "n_ids_with_1_eye": int((n_rows == 1).sum()),
        "n_ids_with_2_eyes": int((n_rows == 2).sum()),
    }


def summarize_diagnosis_counts(participant_df: pd.DataFrame) -> pd.Series:
    """Unique diagnosis values with PARTICIPANT-level counts (one count per
    id, not per eye row) -- participant_df is the output of
    to_participant_level, already deduplicated to one row per id."""
    return participant_df[DIAGNOSIS_COLUMN].value_counts(dropna=False).sort_index()


def summarize_missingness(df: pd.DataFrame, participant_df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Missingness for each requested column, using the correct denominator
    per column: participant_df (n=len(participant_df) ids) for a
    PARTICIPANT_LEVEL_COLUMNS column, df (n=len(df) eye rows) for an
    EYE_LEVEL_COLUMNS column. Mixing these up would either undercount
    (treating a per-participant field as per-eye, denominator too big) or
    double-count (the reverse) -- this is checked per column, not assumed.
    """
    rows = []
    for col in columns:
        if col in PARTICIPANT_LEVEL_COLUMNS:
            level, source, n_total = "participant", participant_df, len(participant_df)
        elif col in EYE_LEVEL_COLUMNS:
            level, source, n_total = "eye_row", df, len(df)
        else:
            raise SchemaError(
                f"{col!r} is not in PARTICIPANT_LEVEL_COLUMNS or EYE_LEVEL_COLUMNS -- "
                f"classify it in one of those lists before requesting its missingness."
            )
        if col not in source.columns:
            raise SchemaError(f"{col!r} not found in the {level}-level table.")
        n_missing = int(source[col].isna().sum())
        rows.append(
            {
                "column": col,
                "level": level,
                "n_total": n_total,
                "n_missing": n_missing,
                "pct_missing": round(100.0 * n_missing / n_total, 1) if n_total else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def summarize_age_sex_by_diagnosis(participant_df: pd.DataFrame) -> pd.DataFrame:
    """Age (mean/sd/median/min/max) and sex (counts per category) by
    diagnosis group, at the participant level (one row per id). No
    statistical tests -- descriptive summary only."""
    rows = []
    for diag, group in participant_df.groupby(DIAGNOSIS_COLUMN, sort=True):
        age = group["age"]
        rows.append(
            {
                "diagnosis": diag,
                "n": len(group),
                "age_mean": round(float(age.mean()), 1),
                "age_sd": round(float(age.std()), 1) if len(group) > 1 else float("nan"),
                "age_median": float(age.median()),
                "age_min": float(age.min()),
                "age_max": float(age.max()),
                "sex_counts": group["sex"].value_counts(dropna=False).to_dict(),
            }
        )
    return pd.DataFrame(rows)


def to_participant_level_eye_averaged(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per id: PARTICIPANT_LEVEL_COLUMNS via to_participant_level
    (same consistency check as that function), merged with
    EYE_LEVEL_COLUMNS averaged across the id's 1-2 eye rows.

    pandas' groupby(...).mean() skips NaN by default (nanmean semantics),
    which gives exactly the task's required behavior for free: a value
    present on only one of two eyes is used as-is (mean of one value);
    "use the single eye if only one exists" falls out the same way for a
    1-eye id; a value becomes NaN here ONLY if it is missing on every eye
    row that id has. Adds n_eyes (1 or 2) so missingness reporting can
    distinguish "no eye data at all for this id" from "has eye data but
    this specific measurement is NaN on both/the one eye".
    """
    participant_df = to_participant_level(df)
    eye_avg = df.groupby(ID_COLUMN)[EYE_LEVEL_COLUMNS].mean()
    n_eyes = df.groupby(ID_COLUMN).size().rename("n_eyes")
    return participant_df.merge(eye_avg, on=ID_COLUMN).merge(n_eyes, on=ID_COLUMN)


def assign_combined_group(diagnosis: pd.Series) -> pd.Series:
    """
    Maps the real diagnosis codes (DIAGNOSIS_LABELS, confirmed from the
    dataset's own README) to the two combined analysis groups this task
    specifies: "control" (CONTROL_CODE=1) and "patient" (PATIENT_CODES=
    2+3 combined). Codes outside both (i.e. EXCLUDED_CODES=4, confirmed
    real n=1 participant) map to NaN -- excluded by task design, not
    silently coerced into either group.
    """
    mapping = {CONTROL_CODE: "control", **{code: "patient" for code in PATIENT_CODES}}
    return diagnosis.map(mapping)
