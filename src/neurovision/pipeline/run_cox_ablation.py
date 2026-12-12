"""
Leave-one-covariate-out ablation for Model 1 (clinical baseline, real ADNI).

Fits the full clinical-only Cox model on real ADNI data, then refits it
once per covariate with that covariate dropped, comparing test C-index
each time. The covariate whose removal costs the most C-index is the most
important one for this model's discrimination.

Uses the same patient split as train_clinical_baseline.py (default
SplitConfig via train_test_split_by_patient), so results are comparable
to that script's reported numbers.

Usage:
    python -m neurovision.pipeline.run_cox_ablation --adnimerge ~/neurovision_data/adni/ADNIMERGE.csv
"""
from __future__ import annotations

import argparse

import pandas as pd

from neurovision.data.adni_loader import build_conversion_outcome, load_adnimerge
from neurovision.data.splits import train_test_split_by_patient
from neurovision.evaluation.metrics import c_index
from neurovision.models.clinical_baseline import fit_cox_baseline

# Exactly the covariates the user asked to ablate: demographics/cognition
# + APOE4 + the MRI volumetrics that ADNIMERGE carries natively. Excludes
# diabetes/hypertension/cardiovascular_history/smoking/bmi, which are only
# available after a --medhist/--vitals merge that this run doesn't do.
FULL_COVARIATE_SET = [
    "age",
    "sex",
    "education_years",
    "mmse",
    "apoe4_alleles",
    "hippocampus",
    "ventricles",
    "whole_brain",
    "entorhinal",
    "fusiform",
    "mid_temp",
    "icv",
]


def _eval_test_cindex(cox, test_df: pd.DataFrame) -> tuple[float, int]:
    cols = cox.covariates + ["time_to_event_years", "converted_to_ad"]
    complete = test_df[cols].notna().all(axis=1)
    eval_df = test_df.loc[complete]
    risk = cox.predict_risk(eval_df)
    cidx = c_index(eval_df["time_to_event_years"], eval_df["converted_to_ad"], risk)
    return cidx, len(eval_df)


def main():
    parser = argparse.ArgumentParser(description="Leave-one-covariate-out ablation of the real-ADNI Cox baseline.")
    parser.add_argument("--adnimerge", type=str, required=True, help="Path to real ADNIMERGE.csv")
    args = parser.parse_args()

    print(f"[run_cox_ablation] Loading REAL ADNI data from {args.adnimerge}")
    raw = load_adnimerge(args.adnimerge)
    df = build_conversion_outcome(raw)
    df = df.reset_index(drop=True)

    train_idx, test_idx = train_test_split_by_patient(
        patient_ids=df["patient_id"].values, labels=df["converted_to_ad"].values
    )
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    print(f"Train: {len(train_df)} patients | Test: {len(test_df)} patients")

    full_cox = fit_cox_baseline(train_df, covariates=FULL_COVARIATE_SET, context="full model")
    full_cidx, full_n = _eval_test_cindex(full_cox, test_df)
    print(f"\nFull model covariates actually used: {full_cox.covariates}")
    print(f"Full model | test C-index: {full_cidx:.3f} (n={full_n})")

    rows = []
    for covariate in full_cox.covariates:
        reduced_covariates = [c for c in full_cox.covariates if c != covariate]
        reduced_cox = fit_cox_baseline(
            train_df, covariates=reduced_covariates, context=f"ablation (removed {covariate})"
        )
        reduced_cidx, reduced_n = _eval_test_cindex(reduced_cox, test_df)
        rows.append(
            {
                "covariate_removed": covariate,
                "c_index": reduced_cidx,
                "n_test": reduced_n,
                "drop_from_full": full_cidx - reduced_cidx,
            }
        )

    results = pd.DataFrame(rows).sort_values("drop_from_full", ascending=False).reset_index(drop=True)

    print("\n--- Ablation Results (Cox PH, real ADNI clinical baseline) ---")
    print(f"Full model C-index: {full_cidx:.3f} (n_test={full_n}, covariates={full_cox.covariates})\n")
    print(results.to_string(index=False, formatters={
        "c_index": "{:.3f}".format,
        "drop_from_full": "{:+.3f}".format,
    }))


if __name__ == "__main__":
    main()
