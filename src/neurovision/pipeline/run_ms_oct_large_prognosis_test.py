"""
Prognosis test, large MS-OCT dataset (Kraemer et al., Nature
Communications 2024), source-data file, MS patients only. Checks first;
stop if any fails -- per the task, this script never reaches the
ANALYSIS stage unless CHECK 1 finds a usable outcome column.

CHECK 1: for each of the three real EDSS_WorseStable_* columns, report
value counts, whether the column is constant within a patient, and how
it relates to visits -- then choose the one that is defined ONCE per
patient and compares baseline with the last OCT visit. If none clearly
fits, stop and report (data/ms_oct_large_reader.classify_edss_outcome_column).

CONFIRMED REAL RESULT (2026-10-06, on the source-data file, MS patients
[Verlaufsform 1/2/3] only): NONE of the three columns is defined once
per patient --
  - EDSS_WorseStable_Binary: recorded across 2-12 rows (1-6 visits) per
    patient for all 366 patients who have any value; 50/366 of those
    have the value actually CHANGE across their own recorded visits.
  - EDSS_WorseStable_NextOCT_Binary: same pattern, 41/361 inconsistent.
  - EDSS_WorseStable_LastOCT_Binary: same pattern, 28/362 inconsistent
    (fewest of the three, but still not once-per-patient: non-null
    values are spread across many intermediate visits per patient, not
    clustered at just the baseline and final visit, confirmed by direct
    inspection of several patients' full row-by-row history -- e.g.
    patient 241's three visits show LastOCT=1,1,0 in sequence, which a
    single fixed "compare baseline to final visit" number could not
    produce).
  All three are therefore ROLLING, per-visit (or per-visit-pair,
  judging by "_NextOCT_"'s near-total absence at each patient's actual
  final visit) comparisons recomputed at multiple points along each
  patient's visit series -- not the single per-patient
  baseline-vs-last-OCT summary CHECK 1 asks for. Per the task's explicit
  instruction, this script stops here: CHECK 2 and the ANALYSIS stage
  are never run, because they are only meaningful once CHECK 1 has
  chosen a column.

Usage:
    python -m neurovision.pipeline.run_ms_oct_large_prognosis_test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from neurovision.config import MS_OCT_LARGE_RAW_DIR
from neurovision.data.ms_oct_large_reader import (
    DIAGNOSIS_COLUMN,
    EDSS_WORSE_STABLE_COLUMNS,
    MS_DIAGNOSIS_CODES,
    PATIENT_ID_COLUMN,
    classify_edss_outcome_column,
    load_main_data,
)


class CheckFailedError(RuntimeError):
    pass


def run_check1_choose_outcome_column(df_ms: pd.DataFrame) -> dict:
    """Runs classify_edss_outcome_column on every EDSS_WORSE_STABLE_COLUMNS
    candidate (MS patients only), prints the full report, and either
    returns the chosen column's result dict (if exactly one -- or more
    than one, tie-broken by name -- qualifies as once-per-patient) or
    raises CheckFailedError."""
    print(f"=== CHECK 1: candidate EDSS-worsening outcome columns, MS patients only (n={df_ms[PATIENT_ID_COLUMN].nunique()}) ===")
    results = []
    for col in EDSS_WORSE_STABLE_COLUMNS:
        result = classify_edss_outcome_column(df_ms, col)
        results.append(result)
        print(f"\n--- {col} ---")
        print(f"Value counts (including NaN): {result['value_counts']}")
        print(f"Patients with >=1 non-null value: {result['n_patients_with_data']}")
        print(f"  of which recorded at MORE THAN ONE visit (Sequenz): {result['n_patients_recorded_at_multiple_visits']}")
        print(f"  of which have an INCONSISTENT (non-constant) value across their non-null rows: "
              f"{result['n_patients_with_inconsistent_value']}")
        print(f"Defined once per patient: {result['is_defined_once_per_patient']}")

    qualifying = [r for r in results if r["is_defined_once_per_patient"]]
    if not qualifying:
        raise CheckFailedError(
            "CHECK 1 FAILED: none of the three EDSS_WorseStable_* columns is defined once per "
            "patient (see per-column report above -- every one is recorded at multiple visits per "
            "patient, with some patients' value actually changing between those visits). None "
            "'clearly fits' a single baseline-vs-last-OCT summary per the task's criterion."
        )
    chosen = sorted(qualifying, key=lambda r: r["column"])[0]
    print(f"\nCHECK 1 PASSED: {chosen['column']!r} is defined once per patient; using it as the outcome.")
    return chosen


def main():
    parser = argparse.ArgumentParser(description="Large MS-OCT prognosis test: checks first, stop if any fails.")
    parser.add_argument("--reference-xlsx", type=Path,
                         default=MS_OCT_LARGE_RAW_DIR / "source_data" / "NCOMMS-22-06020F_SourceData.xlsx")
    args = parser.parse_args()

    df = load_main_data(args.reference_xlsx)
    df_ms = df[df[DIAGNOSIS_COLUMN].isin(MS_DIAGNOSIS_CODES)].reset_index(drop=True)
    print(f"[run_ms_oct_large_prognosis_test] MS patients only: {df_ms[PATIENT_ID_COLUMN].nunique()} patients, "
          f"{len(df_ms)} rows (of {df[PATIENT_ID_COLUMN].nunique()} total patients, {len(df)} total rows).")

    try:
        run_check1_choose_outcome_column(df_ms)
    except CheckFailedError as e:
        print(f"\nSTOPPING: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
