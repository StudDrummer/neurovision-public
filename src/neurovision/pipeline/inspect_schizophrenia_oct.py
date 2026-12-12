"""
Report-only inspection of the real Boudriot et al. (2022) schizophrenia
OCT/OCTA dataset (Zenodo 5813675): participant/eye-row structure,
diagnosis counts, missingness, and age/sex by diagnosis group. No
statistical tests -- descriptive only, per the task that commissioned
this script.

Usage:
    python -m neurovision.pipeline.inspect_schizophrenia_oct --csv ~/neurovision_data/schizophrenia_oct/data.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neurovision.config import SCHIZOPHRENIA_OCT_RAW_DIR
from neurovision.data.schizophrenia_oct_reader import (
    EYE_LEVEL_COLUMNS,
    PARTICIPANT_LEVEL_COLUMNS,
    load_raw,
    summarize_age_sex_by_diagnosis,
    summarize_diagnosis_counts,
    summarize_eye_counts,
    summarize_missingness,
    to_participant_level,
)

MISSINGNESS_COLUMNS = [
    "age",
    "sex",
    "mgcipl",
    "mrnfl",
    "prnfl_mean",
    "vd_etdrs_inner_ring",
    "faz_area",
    "mac_signal_strength",
    "t1d",
    "t2d",
    "hypertension",
    "smoking",
]


def main():
    parser = argparse.ArgumentParser(description="Report-only summary of the real schizophrenia OCT dataset.")
    parser.add_argument("--csv", type=Path, default=SCHIZOPHRENIA_OCT_RAW_DIR / "data.csv")
    args = parser.parse_args()

    csv_path = args.csv.expanduser()
    try:
        df = load_raw(csv_path)
    except Exception as e:
        print(f"FAILED to load {csv_path}: {e}", file=sys.stderr)
        sys.exit(1)

    participant_df = to_participant_level(df)

    print("=== (1) Participant / eye-row structure ===")
    eye_counts = summarize_eye_counts(df)
    print(f"Unique ids: {eye_counts['n_unique_ids']}")
    print(f"  ids with 1 eye row:  {eye_counts['n_ids_with_1_eye']}")
    print(f"  ids with 2 eye rows: {eye_counts['n_ids_with_2_eyes']}")
    print()

    print("=== (2) Diagnosis -- unique values, participant-level counts ===")
    print("(raw integer codes -- no codebook ships with the local file, so codes are not relabeled)")
    diag_counts = summarize_diagnosis_counts(participant_df)
    for diag, n in diag_counts.items():
        print(f"  diagnosis={diag}: n={n}")
    print(f"  total participants: {int(diag_counts.sum())}")
    print()

    print("=== (3) Missingness ===")
    print(f"(participant-level columns {PARTICIPANT_LEVEL_COLUMNS}: denominator = {len(participant_df)} participants)")
    print(f"(eye-level columns {EYE_LEVEL_COLUMNS}: denominator = {len(df)} eye rows)")
    missing = summarize_missingness(df, participant_df, MISSINGNESS_COLUMNS)
    for _, row in missing.iterrows():
        print(
            f"  {row['column']:<22} [{row['level']:<11}] "
            f"{row['n_missing']}/{row['n_total']} missing ({row['pct_missing']}%)"
        )
    print()

    print("=== (4) Age and sex by diagnosis group (participant-level, no statistical tests) ===")
    by_diag = summarize_age_sex_by_diagnosis(participant_df)
    for _, row in by_diag.iterrows():
        print(
            f"  diagnosis={row['diagnosis']} (n={row['n']}): "
            f"age mean={row['age_mean']}, sd={row['age_sd']}, median={row['age_median']}, "
            f"range=[{row['age_min']}, {row['age_max']}]; sex={row['sex_counts']}"
        )


if __name__ == "__main__":
    main()
