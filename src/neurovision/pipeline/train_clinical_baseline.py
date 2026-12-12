"""
Run Model 1 (clinical baseline) end-to-end.

Usage:
    python -m neurovision.pipeline.train_clinical_baseline
    python -m neurovision.pipeline.train_clinical_baseline --adnimerge /path/to/ADNIMERGE.csv
    python -m neurovision.pipeline.train_clinical_baseline \
        --adnimerge /path/to/ADNIMERGE.csv \
        --medhist /path/to/MEDHIST.csv --vitals /path/to/VITALS.csv

With no --adnimerge path, this runs on synthetic data so the pipeline is
runnable and testable today. Pass a real path once your ADNI application
is approved and you've downloaded ADNIMERGE.csv — no other code changes.
--medhist/--vitals are optional and must be passed together; when both are
given, diabetes/cardiovascular_history/smoking/bmi are merged in via
merge_medical_history_and_vitals() (see adni_loader.py). Without them,
those covariates are simply unavailable and the models skip them.
"""
from __future__ import annotations

import argparse
import sys

from neurovision.config import CLINICAL_COVARIATES
from neurovision.data.adni_loader import (
    build_conversion_outcome,
    load_adnimerge,
    merge_medical_history_and_vitals,
)
from neurovision.data.splits import train_test_split_by_patient
from neurovision.data.synthetic import synthetic_clinical_cohort
from neurovision.evaluation.metrics import auroc, c_index
from neurovision.models.clinical_baseline import fit_cox_baseline, fit_logistic_baseline, fit_xgboost_baseline


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate Model 1: clinical baseline.")
    parser.add_argument("--adnimerge", type=str, default=None, help="Path to real ADNIMERGE.csv")
    parser.add_argument("--medhist", type=str, default=None, help="Path to real MEDHIST.csv")
    parser.add_argument("--vitals", type=str, default=None, help="Path to real VITALS.csv")
    args = parser.parse_args()

    if args.adnimerge:
        print(f"[train_clinical_baseline] Loading REAL ADNI data from {args.adnimerge}")
        raw = load_adnimerge(args.adnimerge)
        df = build_conversion_outcome(raw)
        if args.medhist and args.vitals:
            print(
                f"[train_clinical_baseline] Merging MEDHIST ({args.medhist}) and "
                f"VITALS ({args.vitals}) for diabetes/cardiovascular_history/smoking/bmi"
            )
            df = merge_medical_history_and_vitals(df, args.medhist, args.vitals)
        elif args.medhist or args.vitals:
            print(
                "[train_clinical_baseline] --medhist and --vitals must both be "
                "given to merge in diabetes/cardiovascular_history/smoking/bmi; "
                "ignoring the one that was provided.",
                file=sys.stderr,
            )
    else:
        print(
            "[train_clinical_baseline] No --adnimerge path given. "
            "Running on SYNTHETIC data — do not report these numbers as results.",
            file=sys.stderr,
        )
        df = synthetic_clinical_cohort(n_patients=300)

    df = df.reset_index(drop=True)
    train_idx, test_idx = train_test_split_by_patient(
        patient_ids=df["patient_id"].values, labels=df["converted_to_ad"].values
    )
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]

    print(f"Train: {len(train_df)} patients | Test: {len(test_df)} patients")

    cox = fit_cox_baseline(train_df)
    logit = fit_logistic_baseline(train_df)
    xgb = fit_xgboost_baseline(train_df)

    def _eval_complete_cases(model_name, cols):
        complete = test_df[cols].notna().all(axis=1)
        n_dropped = int((~complete).sum())
        if n_dropped:
            print(
                f"[train_clinical_baseline] {model_name}: dropping {n_dropped} test "
                f"patients with missing values in {cols} before evaluation"
            )
        return test_df.loc[complete]

    cox_test_df = _eval_complete_cases("Cox PH", cox.covariates + ["time_to_event_years", "converted_to_ad"])
    logit_test_df = _eval_complete_cases("Logistic", logit.covariates + ["converted_to_ad"])
    xgb_test_df = _eval_complete_cases("XGBoost", xgb.covariates + ["converted_to_ad"])

    cox_risk_test = cox.predict_risk(cox_test_df)
    print("\n--- Model 1: Clinical Baseline Results ---")
    print(f"Cox PH   | train concordance: {cox.concordance_index_():.3f} | "
          f"test C-index: {c_index(cox_test_df['time_to_event_years'], cox_test_df['converted_to_ad'], cox_risk_test):.3f}")
    print(f"Logistic | test AUROC: {auroc(logit_test_df['converted_to_ad'], logit.predict_risk(logit_test_df)):.3f}")
    print(f"XGBoost  | test AUROC: {auroc(xgb_test_df['converted_to_ad'], xgb.predict_risk(xgb_test_df)):.3f}")
    print(f"\nCovariates used: {cox.covariates}")
    print("\nCox model summary:")
    print(cox.model.summary[["coef", "exp(coef)", "p"]])


if __name__ == "__main__":
    main()
