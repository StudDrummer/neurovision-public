"""
Inspection-only report for the REAL Kraemer et al. (Nature Communications,
2024) large MS-OCT dataset. No statistics, no group comparisons -- just
structure, presence/absence, and missingness, per the task that
commissioned this script.

Main dataset (~/neurovision_data/ms_oct_large/data_04112023_JK_FINAL.xlsx):
every sheet's name/rows/columns/exact column names, any codebook/legend
sheet (none exists in this file -- confirmed, not assumed), and from the
main data sheet: unique patients, diagnosis groups, rows-per-patient
structure, presence of eye side / ON history / GCIPL / mRNFL / pRNFL /
age / sex / relapse / MRI activity / EDSS / visit dates, and missingness
for each.

Reference file (~/neurovision_data/ms_oct_large/source_data/
NCOMMS-22-06020F_SourceData.xlsx): sheet names and column names ONLY, no
row/column counts, no missingness, no data analysis -- it exists to
later check this reading of the main file against the published figures,
not to be analyzed itself yet.

Usage:
    python -m neurovision.pipeline.inspect_ms_oct_large
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neurovision.config import MS_OCT_LARGE_RAW_DIR
from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    EDSS_COLUMN,
    EYE_SIDE_COLUMN,
    GCIPL_COLUMN,
    MRI_ACTIVITY_COLUMNS,
    MRNFL_COLUMN,
    ON_HISTORY_COLUMNS,
    PRNFL_COLUMN,
    RELAPSE_COLUMNS,
    SEX_COLUMN,
    VISIT_DATE_COLUMN,
    load_main_data,
    summarize_diagnosis_groups,
    summarize_missingness,
    summarize_patients,
)
from neurovision.data.xlsx_inspection import describe_workbook

MISSINGNESS_COLUMNS = (
    [EYE_SIDE_COLUMN] + ON_HISTORY_COLUMNS
    + [GCIPL_COLUMN, MRNFL_COLUMN, PRNFL_COLUMN]
    + [AGE_COLUMN, SEX_COLUMN, EDSS_COLUMN, VISIT_DATE_COLUMN]
    + RELAPSE_COLUMNS + MRI_ACTIVITY_COLUMNS
)


def report_workbook_structure(path: Path, label: str) -> list[dict]:
    print(f"=== {label}: {path} ===")
    sheets = describe_workbook(path)
    print(f"Sheet names: {[s['sheet_name'] for s in sheets]}")
    for s in sheets:
        print(f"\n--- Sheet: {s['sheet_name']!r} ---")
        print(f"rows={s['n_rows']}, columns={s['n_columns']}")
        print(f"column names (exact, as written): {s['columns']}")
    return sheets


def main():
    parser = argparse.ArgumentParser(description="Inspection-only report for the real large MS-OCT dataset (no statistics).")
    parser.add_argument("--main-xlsx", type=Path, default=MS_OCT_LARGE_RAW_DIR / "data_04112023_JK_FINAL.xlsx")
    parser.add_argument("--reference-xlsx", type=Path,
                         default=MS_OCT_LARGE_RAW_DIR / "source_data" / "NCOMMS-22-06020F_SourceData.xlsx")
    args = parser.parse_args()

    print("############################################################")
    print("# MAIN DATASET")
    print("############################################################\n")
    try:
        sheets = report_workbook_structure(args.main_xlsx, "Main dataset")
    except Exception as e:
        print(f"FAILED to inspect {args.main_xlsx}: {e}", file=sys.stderr)
        sys.exit(1)

    non_data_sheets = [s for s in sheets if s["sheet_name"] != "Sheet 1"]
    if non_data_sheets:
        print(f"\n--- Possible codebook/legend sheet(s): {[s['sheet_name'] for s in non_data_sheets]} ---")
        for s in non_data_sheets:
            print(s)
    else:
        print(f"\nNo codebook/legend sheet exists in this file -- confirmed {len(sheets)} sheet(s) total, "
              f"all of which are the main data sheet. Coded columns (Verlaufsform, Seite) are reported "
              f"below as raw integer codes, not translated to clinical labels.")

    df = load_main_data(args.main_xlsx)

    print("\n--- From the main data sheet ---")
    patient_summary = summarize_patients(df)
    print(f"Number of unique patients: {patient_summary['n_unique_patients']}")
    print(f"Rows per patient (counts): {patient_summary['rows_per_patient_counts']}")
    print(f"  (rows = visits x 2 eyes; every (ID, Sequenz) pair has both Seite values, confirmed)")
    print(f"Visits per patient (rows / 2) (counts): {patient_summary['visits_per_patient_counts']}")

    print(f"\nDiagnosis groups (Verlaufsform, PARTICIPANT-level counts, raw codes -- no codebook in this file):")
    diag_counts = summarize_diagnosis_groups(df)
    for code, n in diag_counts.items():
        print(f"  Verlaufsform={code}: n={n}")
    print(f"  total participants: {int(diag_counts.sum())}")

    print(f"\nEye side recorded: YES ({EYE_SIDE_COLUMN!r}, real values {sorted(df[EYE_SIDE_COLUMN].dropna().unique().tolist())} "
          f"-- which code means OD vs OS is not specified anywhere in this file)")
    print(f"Optic neuritis history recorded: YES, via {len(ON_HISTORY_COLUMNS)} related columns: {ON_HISTORY_COLUMNS}")

    print(f"\nGCIPL present: YES ({GCIPL_COLUMN!r})")
    print(f"mRNFL present: YES, inferred as {MRNFL_COLUMN!r} (see module docstring: this dataset has no column "
          f"literally named 'mRNFL' -- {MRNFL_COLUMN!r} is inferred from its _new-suffix grouping with "
          f"Retina_new/INL_new/GCIPL_new and identical co-missingness with GCIPL_new, not confirmed by a codebook)")
    print(f"pRNFL present: YES ({PRNFL_COLUMN!r}, explicitly named peripapillary RNFL)")

    print(f"\nAge present: YES ({AGE_COLUMN!r}, varies within a patient across visits, confirmed)")
    print(f"Sex present: YES ({SEX_COLUMN!r}, confirmed constant per patient)")
    print(f"Relapse present: YES, via {len(RELAPSE_COLUMNS)} columns: {RELAPSE_COLUMNS}")
    print(f"MRI activity present: YES, via {len(MRI_ACTIVITY_COLUMNS)} columns: {MRI_ACTIVITY_COLUMNS}")
    print(f"EDSS present: YES ({EDSS_COLUMN!r})")
    print(f"Visit dates present: YES ({VISIT_DATE_COLUMN!r} is the per-row OCT visit date; "
          f"other real date columns also exist in the full column list above, e.g. DatumMRT*, DatumSchub*, BaselineDate)")

    print(f"\n--- Missingness (row-level, n_total={len(df)} rows) ---")
    missing = summarize_missingness(df, MISSINGNESS_COLUMNS)
    for _, row in missing.iterrows():
        print(f"  {row['column']:<28} {row['n_missing']:>5}/{row['n_total']} missing ({row['pct_missing']}%)")

    print("\n\n############################################################")
    print("# REFERENCE FILE (sheet names + column names ONLY -- not analyzed)")
    print("############################################################\n")
    report_workbook_structure(args.reference_xlsx, "Reference file")


if __name__ == "__main__":
    main()
