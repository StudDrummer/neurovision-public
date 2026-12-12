"""
Reader for the REAL Kraemer et al. (Nature Communications, 2024)
large MS-OCT longitudinal dataset
(~/neurovision_data/ms_oct_large/data_04112023_JK_FINAL.xlsx).

CONFIRMED REAL FILE STRUCTURE (2026-10-06, read directly, not assumed):
exactly ONE sheet ("Sheet 1"), 83 columns, 3022 data rows. See
data/xlsx_inspection.py's module docstring for a real openpyxl read-only
parsing quirk on this exact file (fixed by reading via pandas, which this
module does throughout) and an unrelated drawings-relationship crash in
non-read-only openpyxl -- neither affects this module since it never
calls raw openpyxl APIs.

NO CODEBOOK/LEGEND SHEET EXISTS in this file (confirmed: only one sheet).
Several real columns are therefore coded numerically with NO documented
mapping anywhere in the file itself:
  - DIAGNOSIS_COLUMN ("Verlaufsform", German: "course form" -- i.e. the
    disease-course/diagnosis group): real codes 0/1/2/3, confirmed
    CONSTANT per patient (every ID has exactly one Verlaufsform value
    across all its rows). This reader reports these as raw integer
    codes, never translated into clinical labels (e.g. "RRMS"), since
    that mapping is not confirmed from a local source.
  - EYE_SIDE_COLUMN ("Seite", German: "side"): real codes {0, 1}; which
    code means OD vs OS is not specified anywhere in this file.

ROW GRANULARITY (confirmed real, not assumed): one row per
(patient, eye, visit) -- zero duplicate (ID, Seite, Sequenz) triples
across all 3022 rows. Each patient has exactly 2 eyes (Seite has both
values for every (ID, Sequenz) pair) and 2-7 visits (Sequenz values
1..7), so real row counts per patient are even: {4, 6, 8, 10, 12, 14}
rows = {2, 3, 4, 5, 6, 7} visits x 2 eyes. ID_EYE_COLUMN ("ID_Eye") is a
separate per-eye identifier (e.g. "1" and "1_1" for patient 1's two
eyes) that stays constant across a given eye's visits -- confirmed
n_unique(ID_Eye) == 2 * n_unique(ID) == 1010 for 505 patients.

GCIPL/mRNFL/pRNFL (confirmed real columns, by name grouping, not a
codebook): "Retina_new", "RNFL_new", "INL_new", "GCIPL_new" form one
family of macula-volume-scan-derived layer thicknesses (total retina,
RNFL, INL, GCIPL), confirmed by their shared "_new" suffix and
co-occurring missingness pattern (RNFL_new and GCIPL_new are both
missing on EXACTLY the same 364/3022 rows -- i.e. one macular scan
either has layer segmentation or it doesn't, for all its layers
together). "globalpRNFL" is separately and explicitly named as the
PERIPAPILLARY RNFL (the ring/ONH scan, a different acquisition from the
macula volume scan). RNFL_new is therefore used here as mRNFL (macular
RNFL) -- an inference from the column-naming pattern and co-missingness,
not a fact confirmed by a codebook, and flagged as such wherever reported.

OPTIC NEURITIS (ON) HISTORY is recorded via FIVE related real columns,
not one: RBNinVergangenheit + DatumRBNinVergangenheit ("RBN" = German
Retrobulbarneuritis, a clinical synonym for optic neuritis; "in
Vergangenheit" = "in the past" -- i.e. a general ON-history flag/date),
plus HistoryofON_pRNFL, HistoryofON_GCIPL, and AnyHistoryOfON (three
narrower eye/modality-specific ON-history flags, confirmed to have
progressively more missing values than the general flag -- 108 missing
for RBNinVergangenheit vs. 1011 missing for AnyHistoryOfON out of 3022
rows). All five are exposed; none are collapsed into one "the" ON-history
column, since they are not interchangeable.

AGE varies WITHIN a patient across visits (confirmed: patients with >1
unique Age value across their rows are the large majority -- age is
recorded per visit, not a single fixed baseline repeated on every row).
SEX ("Geschlecht") is confirmed CONSTANT per patient, like Verlaufsform.
ZENTRUM ("center"/study site, real codes 0-4) is also confirmed CONSTANT
per patient.

PHASE 2 UPDATE (2026-10-06): cross-checked against the paper's public
CC BY 4.0 source-data file (NCOMMS-22-06020F_SourceData.xlsx,
compare_main_and_reference below) on every shared column needed for the
baseline/exclusion/analysis pipeline -- confirmed byte-identical across
all 3022 rows, zero mismatches, so the source-data file is used for the
analysis pipeline functions below (select_baseline_included_rows
onward), not the main file, per the task that commissioned this update.

BASELINE/EXCLUSION/AVERAGING PIPELINE (confirmed real, on the source-data
file, 2026-10-06):
  - OCT_INCLUDED_COLUMN ("OCT_included"): real codes {0, 1}, 0% missing.
    Decided PER EYE-ROW, not per visit -- confirmed real pattern: of 505
    patients (all of whom have >=1 OCT_included==1 row), restricting to
    OCT_included==1 rows and taking each patient's lowest remaining
    Sequenz gives 876 baseline eye-rows, of which 134 patients contribute
    only ONE eye (the other eye's row at that same Sequenz has
    OCT_included==0) and 371 contribute both.
  - ON_EXCLUSION_COLUMNS (RBNinVergangenheit, HistoryofON_GCIPL,
    AnyHistoryOfON): an eye-row is excluded from the primary analysis if
    ANY of these three equals 1, OR if all three are missing (no ON
    history information available at all for that eye) -- confirmed on
    the baseline subset: 118/876 eyes excluded (114 by a positive flag,
    4 by all-three-missing, zero overlap), leaving 758 eyes across 470
    of the original 505 patients (35 patients lose BOTH their baseline
    eyes and drop out of the analysis entirely).
  - After exclusion, GCIPL_new and RNFL_new are confirmed 0% missing at
    the resulting PARTICIPANT level (every one of the 470 patients has
    >=1 kept eye with a real value); globalpRNFL is NOT (87/470 missing
    at the participant level, i.e. some patients' remaining eye(s) all
    lack a peripapillary scan) -- reported explicitly by the analysis
    pipeline, not assumed equal to the other two measures' missingness.

DIAGNOSIS CODE -> CLINICAL LABEL mapping (0=control, 1=RRMS, 2=PPMS,
3=SPMS) is NOT confirmed by any codebook in either file -- it is given
by the task as "inferred from published group sizes" (i.e. matched
against the paper's reported Verlaufsform-coded group counts), and is
applied here as a GIVEN, external fact, not re-derived or verified
in this module.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.config import MS_OCT_LARGE_RAW_DIR

SHEET_NAME = "Sheet 1"

PATIENT_ID_COLUMN = "ID"
EYE_SIDE_COLUMN = "Seite"
VISIT_COLUMN = "Sequenz"
EYE_ID_COLUMN = "ID_Eye"
DIAGNOSIS_COLUMN = "Verlaufsform"
AGE_COLUMN = "Age"
SEX_COLUMN = "Geschlecht"
EDSS_COLUMN = "EDSS"
VISIT_DATE_COLUMN = "OCTDatum"

# See module docstring: an inference from column naming/co-missingness,
# not a documented codebook fact.
GCIPL_COLUMN = "GCIPL_new"
MRNFL_COLUMN = "RNFL_new"
PRNFL_COLUMN = "globalpRNFL"

ON_HISTORY_COLUMNS = [
    "RBNinVergangenheit",
    "DatumRBNinVergangenheit",
    "HistoryofON_pRNFL",
    "HistoryofON_GCIPL",
    "AnyHistoryOfON",
]

_RELAPSE_SUFFIXES = ["0.1", "0.2", "0.3", "0.4", "1", "2", "3", "4"]
RELAPSE_COLUMNS = [f"Schub{s}" for s in _RELAPSE_SUFFIXES]
RELAPSE_DATE_COLUMNS = [f"DatumSchub{s}" for s in _RELAPSE_SUFFIXES]

_MRI_ACTIVITY_SUFFIXES = ["0.1", "0.2", "0.3", "0.4", "1", "2", "3", "4"]
MRI_ACTIVITY_COLUMNS = [f"MRTAktivität{s}" for s in _MRI_ACTIVITY_SUFFIXES]
MRI_ACTIVITY_DATE_COLUMNS = [f"DatumMRT{s}" for s in _MRI_ACTIVITY_SUFFIXES]

EXPECTED_N_COLUMNS = 83

OCT_INCLUDED_COLUMN = "OCT_included"
CENTER_COLUMN = "Zentrum"
DISEASE_DURATION_COLUMN = "Disease_Duration_FINAL"
EYE_MEASURE_COLUMNS = [GCIPL_COLUMN, MRNFL_COLUMN, PRNFL_COLUMN]

# EDSS (Expanded Disability Status Scale) is scored in half-point steps
# from 0 to 10 -- the task's CHECK 1 validity criterion, not assumed.
EDSS_VALID_VALUES = {round(v * 0.5, 1) for v in range(21)}

# Eye-level exclusion criteria for the baseline/analysis pipeline -- see
# module docstring's "BASELINE/EXCLUSION/AVERAGING PIPELINE" section.
ON_EXCLUSION_COLUMNS = ["RBNinVergangenheit", "HistoryofON_GCIPL", "AnyHistoryOfON"]

# Given by the task ("inferred from published group sizes"), not derived
# or verified here -- see module docstring.
DIAGNOSIS_LABELS = {0: "control", 1: "RRMS", 2: "PPMS", 3: "SPMS"}
CONTROL_DIAGNOSIS_CODE = 0
MS_DIAGNOSIS_CODES = (1, 2, 3)


class SchemaError(RuntimeError):
    pass


def load_main_data(path: Path = MS_OCT_LARGE_RAW_DIR / "data_04112023_JK_FINAL.xlsx") -> pd.DataFrame:
    """One row per (patient, eye, visit), straight off the real sheet --
    no dedup, no collapsing. See module docstring for why this goes
    through pandas rather than raw openpyxl."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    df = pd.read_excel(path, sheet_name=SHEET_NAME, engine="openpyxl")
    required = [
        PATIENT_ID_COLUMN, EYE_SIDE_COLUMN, VISIT_COLUMN, EYE_ID_COLUMN, DIAGNOSIS_COLUMN,
        AGE_COLUMN, SEX_COLUMN, EDSS_COLUMN, VISIT_DATE_COLUMN, GCIPL_COLUMN, MRNFL_COLUMN, PRNFL_COLUMN,
        OCT_INCLUDED_COLUMN, CENTER_COLUMN, DISEASE_DURATION_COLUMN,
    ] + ON_HISTORY_COLUMNS + RELAPSE_COLUMNS + RELAPSE_DATE_COLUMNS + MRI_ACTIVITY_COLUMNS + MRI_ACTIVITY_DATE_COLUMNS + EDSS_WORSE_STABLE_COLUMNS
    for col in required:
        if col not in df.columns:
            raise SchemaError(f"{path}: expected column {col!r}, not found.")
    return df


def summarize_patients(df: pd.DataFrame) -> dict:
    """Number of unique patients, and the real row-per-patient structure
    (rows = visits x eyes -- see module docstring)."""
    rows_per_patient = df.groupby(PATIENT_ID_COLUMN).size()
    return {
        "n_unique_patients": int(df[PATIENT_ID_COLUMN].nunique()),
        "rows_per_patient_counts": rows_per_patient.value_counts().sort_index().to_dict(),
        "visits_per_patient_counts": (rows_per_patient // 2).value_counts().sort_index().to_dict(),
    }


def assert_constant_per_patient(df: pd.DataFrame, column: str) -> None:
    """Raises if `column` varies within any patient's rows -- for columns
    (DIAGNOSIS_COLUMN, SEX_COLUMN) confirmed real-constant per patient;
    a violation would mean that confirmed invariant no longer holds for
    this data and must be investigated, not silently averaged/first-ed
    away."""
    n_unique = df.groupby(PATIENT_ID_COLUMN)[column].nunique()
    inconsistent = n_unique[n_unique > 1]
    if len(inconsistent):
        raise SchemaError(
            f"{len(inconsistent)} patient(s) have more than one distinct {column!r} value "
            f"across their rows: {sorted(inconsistent.index)[:5]}{'...' if len(inconsistent) > 5 else ''} -- "
            f"expected this column to be constant per patient."
        )


def summarize_diagnosis_groups(df: pd.DataFrame) -> pd.Series:
    """Unique DIAGNOSIS_COLUMN (Verlaufsform) codes with PARTICIPANT-level
    counts (one count per patient, not per row). Raw integer codes only
    -- see module docstring for why these are never translated to
    clinical labels here."""
    assert_constant_per_patient(df, DIAGNOSIS_COLUMN)
    participant_diagnosis = df.groupby(PATIENT_ID_COLUMN)[DIAGNOSIS_COLUMN].first()
    return participant_diagnosis.value_counts(dropna=False).sort_index()


def summarize_missingness(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Row-level missingness (n_total=len(df) rows) for each requested
    column -- appropriate here since almost every field in this dataset
    (including the participant-level ones, Verlaufsform/Geschlecht) is
    physically present on, and meaningful at, every row, unlike the
    schizophrenia-OCT dataset's eye-vs-participant split."""
    rows = []
    for col in columns:
        if col not in df.columns:
            raise SchemaError(f"{col!r} not found in this table.")
        n_missing = int(df[col].isna().sum())
        n_total = len(df)
        rows.append({
            "column": col,
            "n_total": n_total,
            "n_missing": n_missing,
            "pct_missing": round(100.0 * n_missing / n_total, 1) if n_total else float("nan"),
        })
    return pd.DataFrame(rows)


def compare_main_and_reference(
    main_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    key_cols: list[str],
    compare_cols: list[str],
) -> pd.DataFrame:
    """
    Row-matched (on key_cols) comparison of compare_cols between the main
    data file and the reference/source-data file. NaN==NaN counts as a
    match (both files agreeing that a value is missing is not a
    mismatch). Raises if key_cols isn't unique in either table (the
    comparison would be ambiguous) or if any key fails to appear in both
    tables (that row silently dropping out of the comparison must be
    surfaced, not swallowed by an inner join). Returns one row per
    compare_col: {column, n_compared, n_mismatched}.
    """
    for name, d in [("main_df", main_df), ("ref_df", ref_df)]:
        if d.duplicated(subset=key_cols).any():
            raise SchemaError(f"{name} has duplicate {key_cols} keys -- comparison would be ambiguous.")

    merged = main_df[key_cols + compare_cols].merge(
        ref_df[key_cols + compare_cols], on=key_cols, how="outer", suffixes=("_main", "_ref"), indicator=True,
    )
    unmatched = merged[merged["_merge"] != "both"]
    if len(unmatched):
        raise SchemaError(
            f"{len(unmatched)} row(s) (by {key_cols}) exist in only one of the two files -- "
            f"cannot compare those rows; reconcile before trusting this comparison."
        )

    rows = []
    for col in compare_cols:
        a, b = merged[f"{col}_main"], merged[f"{col}_ref"]
        both_nan = a.isna() & b.isna()
        if pd.api.types.is_numeric_dtype(a) or pd.api.types.is_numeric_dtype(b):
            a_filled = pd.to_numeric(a, errors="coerce").where(~a.isna(), -1e18)
            b_filled = pd.to_numeric(b, errors="coerce").where(~b.isna(), -1e18)
            close = np.isclose(a_filled, b_filled, atol=1e-6)
            mismatch = (~both_nan) & (~close | (a.isna() != b.isna()))
        else:
            mismatch = (~both_nan) & (a != b)
        rows.append({"column": col, "n_compared": len(merged), "n_mismatched": int(mismatch.sum())})
    return pd.DataFrame(rows)


def select_baseline_included_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Restrict to OCT_included==1 rows (decided per eye-row, not per
    visit -- see module docstring), then keep each patient's lowest
    remaining Sequenz (both eye-rows at that visit, if both passed the
    OCT_included filter; one, if only one did)."""
    included = df[df[OCT_INCLUDED_COLUMN] == 1].copy()
    min_seq = included.groupby(PATIENT_ID_COLUMN)[VISIT_COLUMN].transform("min")
    return included[included[VISIT_COLUMN] == min_seq].reset_index(drop=True)


def apply_on_history_eye_exclusion(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Excludes an eye-row if ANY of ON_EXCLUSION_COLUMNS == 1, OR if all
    three are missing (see module docstring). Returns (kept_df, stats),
    stats reporting eyes and patients excluded so the caller never has
    to re-derive these counts from the kept table alone.
    """
    any_positive = (df[ON_EXCLUSION_COLUMNS] == 1).any(axis=1)
    all_missing = df[ON_EXCLUSION_COLUMNS].isna().all(axis=1)
    exclude_mask = any_positive | all_missing
    kept = df[~exclude_mask].reset_index(drop=True)

    patients_before = set(df[PATIENT_ID_COLUMN])
    patients_after = set(kept[PATIENT_ID_COLUMN])
    stats = {
        "n_eyes_total": len(df),
        "n_eyes_excluded": int(exclude_mask.sum()),
        "n_eyes_excluded_by_positive_flag": int(any_positive.sum()),
        "n_eyes_excluded_by_all_missing": int(all_missing.sum()),
        "n_eyes_kept": len(kept),
        "n_patients_before": len(patients_before),
        "n_patients_after": len(patients_after),
        "n_patients_fully_excluded": len(patients_before - patients_after),
    }
    return kept, stats


def average_eyes_to_participant(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per patient: DIAGNOSIS_COLUMN/SEX_COLUMN/CENTER_COLUMN/
    AGE_COLUMN taken via first() (all confirmed constant across the rows
    passed in here -- asserted, not assumed: AGE_COLUMN is constant
    because every row here is from the SAME baseline visit per patient),
    EYE_MEASURE_COLUMNS averaged across the patient's remaining eye-rows
    via pandas' NaN-skipping .mean() (one eye's real value is used as-is
    if the other eye is missing/excluded; NaN only if every remaining
    eye is missing that measurement). Adds n_eyes_averaged.
    """
    for col in (DIAGNOSIS_COLUMN, SEX_COLUMN, CENTER_COLUMN, AGE_COLUMN):
        assert_constant_per_patient(df, col)

    participant_fields = df.groupby(PATIENT_ID_COLUMN)[[DIAGNOSIS_COLUMN, SEX_COLUMN, CENTER_COLUMN, AGE_COLUMN]].first()
    eye_avg = df.groupby(PATIENT_ID_COLUMN)[EYE_MEASURE_COLUMNS].mean()
    n_eyes = df.groupby(PATIENT_ID_COLUMN).size().rename("n_eyes_averaged")
    return participant_fields.join(eye_avg).join(n_eyes).reset_index()


def assign_ms_vs_control_group(diagnosis: pd.Series) -> pd.Series:
    """Maps DIAGNOSIS_COLUMN codes to the two combined analysis groups
    this task specifies: "control" (CONTROL_DIAGNOSIS_CODE=0) and "MS"
    (MS_DIAGNOSIS_CODES=1/2/3 combined, i.e. RRMS+PPMS+SPMS). Every real
    code in this dataset maps to one of the two (no excluded code, unlike
    the schizophrenia-OCT dataset's code 4)."""
    mapping = {CONTROL_DIAGNOSIS_CODE: "control", **{code: "MS" for code in MS_DIAGNOSIS_CODES}}
    return diagnosis.map(mapping)


# Prognosis-outcome candidate columns -- see classify_edss_outcome_column
# below and pipeline/run_ms_oct_large_prognosis_test.py's module
# docstring for what these three real columns turned out to actually be
# (confirmed on the real data, 2026-10-06): NONE of them is "defined once
# per patient" -- every one varies across multiple visits within the
# same patient (a rolling, per-visit comparison, not a fixed per-patient
# baseline-vs-last summary), which is why that pipeline script stops
# rather than picking one.
EDSS_WORSE_STABLE_COLUMNS = [
    "EDSS_WorseStable_Binary",
    "EDSS_WorseStable_NextOCT_Binary",
    "EDSS_WorseStable_LastOCT_Binary",
]


def classify_edss_outcome_column(df: pd.DataFrame, column: str) -> dict:
    """
    Reports exactly what the task's CHECK 1 asks for a candidate outcome
    column: its value counts, whether it is constant within a patient,
    and how it relates to visits (one value per patient, or a value that
    recurs across multiple visits per patient). A column only counts as
    "defined once per patient" here if EVERY patient who has any non-null
    value for it has that value on exactly one Sequenz (one visit's
    eye-pair) -- not merely "constant when it does repeat", since a
    column recorded at every visit but which just happens to be constant
    for some/most patients is still a per-visit column, not a per-patient
    one.
    """
    nonnull = df[df[column].notna()]
    n_distinct_sequenz_per_patient = nonnull.groupby(PATIENT_ID_COLUMN)[VISIT_COLUMN].nunique()
    n_distinct_value_per_patient = nonnull.groupby(PATIENT_ID_COLUMN)[column].nunique()

    return {
        "column": column,
        "value_counts": df[column].value_counts(dropna=False).sort_index().to_dict(),
        "n_patients_with_data": int(len(n_distinct_sequenz_per_patient)),
        "n_patients_recorded_at_multiple_visits": int((n_distinct_sequenz_per_patient > 1).sum()),
        "n_patients_with_inconsistent_value": int((n_distinct_value_per_patient > 1).sum()),
        "is_defined_once_per_patient": bool((n_distinct_sequenz_per_patient <= 1).all()),
    }


def check_edss_consistency_and_validity(df: pd.DataFrame) -> dict:
    """
    Revised prognosis test's CHECK 1: (a) EDSS must be identical for both
    eye-rows of each (ID, Sequenz) -- EDSS is a whole-patient clinical
    score, not an eye-specific measurement, so a same-visit disagreement
    is a real data problem, not expected variation; (b) every non-null
    EDSS value must be in EDSS_VALID_VALUES (the half-point 0-10 scale).
    Reports violations of each explicitly rather than only a pass/fail
    bit, so a caller can print exactly what's wrong before stopping.
    """
    nunique_per_visit = df.groupby([PATIENT_ID_COLUMN, VISIT_COLUMN])[EDSS_COLUMN].nunique(dropna=True)
    inconsistent_visits = nunique_per_visit[nunique_per_visit > 1]
    inconsistent_rows = df[df.set_index([PATIENT_ID_COLUMN, VISIT_COLUMN]).index.isin(inconsistent_visits.index)]

    nonnull = df[EDSS_COLUMN].dropna()
    invalid_mask = ~nonnull.isin(EDSS_VALID_VALUES)
    invalid_values = sorted(nonnull[invalid_mask].unique().tolist())

    return {
        "n_visit_groups_checked": int(len(nunique_per_visit)),
        "n_inconsistent_visits": int(len(inconsistent_visits)),
        "inconsistent_visits": [
            {"patient_id": pid, "sequenz": seq,
             "values": sorted(inconsistent_rows.loc[
                 (inconsistent_rows[PATIENT_ID_COLUMN] == pid) & (inconsistent_rows[VISIT_COLUMN] == seq), EDSS_COLUMN
             ].unique().tolist())}
            for pid, seq in inconsistent_visits.index
        ],
        "n_invalid_values": int(invalid_mask.sum()),
        "invalid_values": invalid_values,
        "passed": bool(len(inconsistent_visits) == 0 and invalid_mask.sum() == 0),
    }


def compute_baseline_and_final_edss(df: pd.DataFrame, min_follow_up_days: int = 365) -> pd.DataFrame:
    """
    One row per patient: baseline_edss/baseline_octdatum from the SAME
    baseline visit as select_baseline_included_rows (lowest Sequenz with
    OCT_included==1), and final_edss/final_octdatum/follow_up_years from
    the LATEST visit (by OCTDatum, regardless of its own OCT_included
    status -- the task does not restrict the final-EDSS visit to
    OCT_included rows, unlike the baseline) that has a non-null EDSS and
    whose OCTDatum is >= baseline_octdatum + min_follow_up_days (default
    365, i.e. "at least 1 year"). follow_up_years and final_* are NaN
    for a patient with no visit satisfying that constraint.

    Collapses each (ID, Sequenz) to one row via first() for EDSS/
    OCTDatum -- only safe once check_edss_consistency_and_validity has
    confirmed EDSS agrees across a visit's eye-rows; this function does
    not re-check that itself.
    """
    baseline_rows = select_baseline_included_rows(df)
    baseline = baseline_rows.groupby(PATIENT_ID_COLUMN).agg(
        baseline_edss=(EDSS_COLUMN, "first"),
        baseline_octdatum=(VISIT_DATE_COLUMN, "first"),
    ).reset_index()

    visit_level = df.groupby([PATIENT_ID_COLUMN, VISIT_COLUMN]).agg(
        edss=(EDSS_COLUMN, "first"),
        octdatum=(VISIT_DATE_COLUMN, "first"),
    ).reset_index()

    merged = visit_level.merge(baseline[[PATIENT_ID_COLUMN, "baseline_octdatum"]], on=PATIENT_ID_COLUMN, how="left")
    eligible = merged[
        merged["edss"].notna()
        & merged["baseline_octdatum"].notna()
        & (merged["octdatum"] >= merged["baseline_octdatum"] + pd.Timedelta(days=min_follow_up_days))
    ]
    final_idx = eligible.groupby(PATIENT_ID_COLUMN)["octdatum"].idxmax()
    final = eligible.loc[final_idx, [PATIENT_ID_COLUMN, "edss", "octdatum"]].rename(
        columns={"edss": "final_edss", "octdatum": "final_octdatum"}
    )

    result = baseline.merge(final, on=PATIENT_ID_COLUMN, how="left")
    result["follow_up_years"] = (result["final_octdatum"] - result["baseline_octdatum"]).dt.days / 365.25
    return result


# Per the task: >=1.5 if baseline EDSS is exactly 0; >=1.0 if baseline is
# in [1.0, 5.5]; >=0.5 if baseline > 5.5. A baseline of 0.5 is NOT
# covered by any of these three bins (a real gap in the task's literal
# wording, not filled in here by guessing) -- compute_edss_worsening_outcome
# returns NaN for such patients, counted explicitly by its caller as
# "threshold undefined," never silently assigned 0 or 1.
def compute_edss_worsening_outcome(baseline_edss: pd.Series, final_edss: pd.Series) -> pd.Series:
    """Unconfirmed EDSS worsening: final - baseline >= the task's
    baseline-dependent threshold. NaN if baseline or final is missing, or
    if baseline_edss doesn't fall into any of the three defined bins
    (only a real possibility at baseline_edss==0.5 on the valid EDSS
    scale)."""
    delta = final_edss - baseline_edss
    threshold = pd.Series(np.select(
        [baseline_edss == 0, (baseline_edss >= 1.0) & (baseline_edss <= 5.5), baseline_edss > 5.5],
        [1.5, 1.0, 0.5],
        default=np.nan,
    ), index=baseline_edss.index)
    outcome = (delta >= threshold).astype(float)
    outcome[baseline_edss.isna() | final_edss.isna() | threshold.isna()] = np.nan
    return outcome


# RELAPSE/MRI-ACTIVITY EVENT DATES (confirmed real, 2026-10-08): running
# classify_edss_outcome_column (above) on all 16 of RELAPSE_COLUMNS +
# MRI_ACTIVITY_COLUMNS shows NONE of them is "defined once per patient" --
# every one is recorded/revised across multiple visits, the same
# rolling-per-visit pathology as EDSS_WORSE_STABLE_COLUMNS. Unlike those
# EDSS columns, though, each slot (Schub1, MRTAktivität1, ...) has a
# paired real calendar-date column (DatumSchub1, DatumMRT1, ...), and two
# checks on the real data show the DATES are not corrupted by the
# slot-level rolling/revision, even though the slot flags are:
#   - the POOLED SET of distinct non-null dates across all 8 slots never
#     shrinks for any of the 505 patients as later visits are added (only
#     grows or stays the same) -- consistent with "more relapses/scans
#     get recorded over time," not data corruption.
#   - for relapses, 15/439 (patient, date) pairs have a flag that
#     disagrees across the slot(s) that date appears under; for MRI
#     activity, zero such disagreements exist (0/1400).
# Consequence: this module uses the DATES directly rather than picking
# "the" correct SchubN/MRTAktivitätN slot value for a patient. A real
# relapse date is any non-null DatumSchub* value, regardless of its own
# paired Schub* flag (a date existing for a relapse that didn't happen is
# far less plausible than a flag being blank/wrong next to a real date).
# A real MRI-activity date requires BOTH a non-null DatumMRT* AND its own
# MRTAktivität* > 0 (a scan date alone doesn't assert activity -- only the
# flag does, and it's the dates-have-zero-disagreement one above).
def extract_relapse_dates(df: pd.DataFrame) -> dict:
    """Per patient_id: the pooled set of distinct real relapse dates
    across every row and every RELAPSE_DATE_COLUMNS slot -- see the
    module-level note above this function."""
    return {
        pid: set(pd.concat([g[c] for c in RELAPSE_DATE_COLUMNS]).dropna().tolist())
        for pid, g in df.groupby(PATIENT_ID_COLUMN)
    }


def extract_mri_activity_dates(df: pd.DataFrame) -> dict:
    """Per patient_id: the pooled set of distinct dates where that SAME
    slot's MRTAktivität* flag is > 0 -- see the module-level note above
    this function."""
    result = {}
    for pid, g in df.groupby(PATIENT_ID_COLUMN):
        vals = set()
        for flag_col, date_col in zip(MRI_ACTIVITY_COLUMNS, MRI_ACTIVITY_DATE_COLUMNS):
            active = g.loc[(g[flag_col] > 0) & g[date_col].notna(), date_col]
            vals |= set(active.tolist())
        result[pid] = vals
    return result


def last_known_date_by_patient(df: pd.DataFrame) -> dict:
    """Per patient_id: the latest real date on record for them, pooled
    across VISIT_DATE_COLUMN (every OCT visit) and every RELAPSE_DATE_COLUMNS/
    MRI_ACTIVITY_DATE_COLUMNS value, regardless of any flag. Used as the
    censoring date for a patient with no qualifying event -- censoring at
    only the last OCT visit date would understate real follow-up whenever
    a later relapse/MRI date is on record past that visit, a real pattern
    in this data (see the module-level note above extract_relapse_dates)."""
    all_date_cols = [VISIT_DATE_COLUMN] + RELAPSE_DATE_COLUMNS + MRI_ACTIVITY_DATE_COLUMNS
    result = {}
    for pid, g in df.groupby(PATIENT_ID_COLUMN):
        vals = pd.concat([g[c] for c in all_date_cols]).dropna()
        result[pid] = vals.max() if len(vals) else pd.NaT
    return result


def build_time_to_event(
    patient_ids: pd.Series,
    baseline_dates: pd.Series,
    event_dates_by_patient: dict,
    last_known_by_patient: dict,
) -> pd.DataFrame:
    """One row per patient_id: duration_years (baseline_date to the first
    qualifying event date strictly after baseline, or to the patient's
    last known date if none occurred), event (1/0), and event_date (for
    diagnostics). A patient with a non-positive duration (no real
    follow-up past baseline, e.g. their only known date IS the baseline
    date) gets duration_years=NaN, event=NaN -- excluded by the caller,
    never silently given an invalid zero/negative Cox duration."""
    rows = []
    for pid, baseline in zip(patient_ids, baseline_dates):
        candidates = sorted(d for d in event_dates_by_patient.get(pid, set()) if pd.notna(d) and d > baseline)
        last_known = last_known_by_patient.get(pid, pd.NaT)
        if candidates:
            event_date, event = candidates[0], 1.0
            duration = (event_date - baseline).days / 365.25
        else:
            event_date, event = pd.NaT, 0.0
            duration = (last_known - baseline).days / 365.25 if pd.notna(last_known) else float("nan")
        if not (duration > 0):
            duration, event = float("nan"), float("nan")
        rows.append({PATIENT_ID_COLUMN: pid, "duration_years": duration, "event": event, "event_date": event_date})
    return pd.DataFrame(rows)


def build_time_to_first_edss_worsening(
    df: pd.DataFrame,
    baseline_edss_by_patient: dict,
    baseline_date_by_patient: dict,
) -> pd.DataFrame:
    """Time-to-event version of compute_edss_worsening_outcome (the
    revised prognosis test's binary one-shot outcome): for each patient,
    scans their visits (one row per (ID, Sequenz) via first(), strictly
    after baseline_date) in chronological order and finds the FIRST visit
    whose EDSS crosses the task's baseline-dependent worsening threshold
    vs. baseline_edss. A patient whose baseline_edss==0.5 (the undefined
    bin -- see compute_edss_worsening_outcome) gets duration_years=NaN,
    event=NaN throughout, same as the logistic version, never guessed.
    Otherwise follows build_time_to_event's NaN-if-non-positive-duration
    contract."""
    visit_level = df.groupby([PATIENT_ID_COLUMN, VISIT_COLUMN]).agg(
        edss=(EDSS_COLUMN, "first"), octdatum=(VISIT_DATE_COLUMN, "first"),
    ).reset_index()

    rows = []
    for pid, g in visit_level.groupby(PATIENT_ID_COLUMN):
        baseline_edss = baseline_edss_by_patient.get(pid, np.nan)
        baseline_date = baseline_date_by_patient.get(pid, pd.NaT)
        if pd.isna(baseline_edss) or pd.isna(baseline_date) or baseline_edss == 0.5:
            rows.append({PATIENT_ID_COLUMN: pid, "duration_years": np.nan, "event": np.nan, "event_date": pd.NaT})
            continue

        post = g[(g["octdatum"] > baseline_date) & g["edss"].notna()].sort_values("octdatum").copy()
        post["worsened"] = compute_edss_worsening_outcome(pd.Series(baseline_edss, index=post.index), post["edss"])
        hit = post[post["worsened"] == 1.0]

        if len(hit):
            event_date = hit["octdatum"].iloc[0]
            duration, event = (event_date - baseline_date).days / 365.25, 1.0
        else:
            last_date = post["octdatum"].max() if len(post) else pd.NaT
            event_date = pd.NaT
            duration = (last_date - baseline_date).days / 365.25 if pd.notna(last_date) else float("nan")
            event = 0.0 if pd.notna(last_date) else float("nan")

        if pd.isna(duration) or not (duration > 0):
            duration, event = float("nan"), float("nan")
        rows.append({PATIENT_ID_COLUMN: pid, "duration_years": duration, "event": event, "event_date": event_date})
    return pd.DataFrame(rows)
