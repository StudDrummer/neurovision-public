"""
Prognosis test, REVISED outcome (does not use the EDSS_WorseStable_*
columns -- see run_ms_oct_large_prognosis_test.py for why those were
rejected). Krämer source-data file, MS patients only. Checks first;
stop if any fails.

CHECK 1 (REVISED 2026-10-06 -- see run_ms_oct_large_prognosis_test.py's
original stricter version for the prior behavior this replaces):
  - Every non-null EDSS value must still be a real EDSS score (data/
    ms_oct_large_reader.EDSS_VALID_VALUES, the half-point 0-10 scale) --
    stops immediately if any value violates this, same as before.
  - A per-(ID, Sequenz) eye disagreement on EDSS no longer stops the
    whole run: the PATIENT is excluded from the prognosis analysis
    entirely (every row, not just the disagreeing visit), reported by
    ID and the disagreeing values, and the run only stops if MORE THAN
    MAX_EDSS_DISAGREEMENT_EXCLUSIONS (4, "about 1%") MS patients are
    excluded this way.
CONFIRMED REAL RESULT (2026-10-06, MS patients only): exactly ONE such
patient -- 349, Sequenz 1, EDSS=3.5 on one eye vs. 4.0 on the other --
well under the 4-patient stop threshold, so this run proceeds to CHECK
2/3 and the ANALYSIS stage below with patient 349 excluded throughout.

CHECK 2 (only run if CHECK 1 passes): baseline EDSS = EDSS at each
patient's baseline visit (lowest Sequenz with OCT_included==1, the same
baseline as the replication); final EDSS = EDSS at the latest visit
(any OCT_included status) with a non-null EDSS whose OCTDatum is >=1
year after the baseline OCTDatum. Reports how many MS patients have
both, and the median follow-up (years) among them.

CHECK 3 (only run if CHECK 2 produces data): unconfirmed EDSS worsening
= final - baseline >= 1.5 (baseline==0), >= 1.0 (1.0<=baseline<=5.5), or
>= 0.5 (baseline>5.5) -- data/ms_oct_large_reader.compute_edss_worsening_outcome.
A baseline of exactly 0.5 is undefined by the task's literal wording and
becomes NaN (excluded from "events," reported separately, never guessed).
Stops if total events < 30.

ANALYSIS (only if all checks pass): same baseline/ON-excluded/eye-
averaged GCIPL_new cohort as the replication (run_ms_oct_large_gcipl_analysis.py),
merged with baseline Disease_Duration_FINAL and the CHECK 2/3 outcome.
Patients without usable GCIPL_new are dropped and counted. Primary:
GCIPL_new (standardized) + age + sex + subtype (RRMS reference, PPMS/SPMS
dummies) + center (dummies) + baseline EDSS + disease duration +
follow-up years -> adjusted odds ratio per SD, 95% CI, p -- or, if
events-per-covariate < 10 for that full model, the reduced model
GCIPL_new + age + sex + baseline EDSS + follow-up years (stated
explicitly which was used). Secondary: the same covariates (without vs.
with GCIPL_new), patient-grouped stratified 5-fold CV repeated 20x ->
pooled out-of-fold AUROC for each, their difference with a paired
bootstrap 95% CI (1000 resamples, same deterministic split as DeLong),
and the DeLong p-value on that split's pooled predictions.

Usage:
    python -m neurovision.pipeline.run_ms_oct_large_prognosis_test_revised
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.config import MS_OCT_LARGE_RAW_DIR, RANDOM_SEED, SplitConfig
from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    CENTER_COLUMN,
    DIAGNOSIS_COLUMN,
    DISEASE_DURATION_COLUMN,
    GCIPL_COLUMN,
    MS_DIAGNOSIS_CODES,
    PATIENT_ID_COLUMN,
    SEX_COLUMN,
    apply_on_history_eye_exclusion,
    average_eyes_to_participant,
    check_edss_consistency_and_validity,
    compute_baseline_and_final_edss,
    compute_edss_worsening_outcome,
    load_main_data,
    select_baseline_included_rows,
)
from neurovision.data.splits import group_kfold_by_patient
from neurovision.evaluation.metrics import auroc
from neurovision.explainability.feature_association import adjusted_association_test
from neurovision.stats.bootstrap import bootstrap_ci, bootstrap_metric_difference
from neurovision.stats.delong import delong_roc_test
from neurovision.stats.hardening import cv_pass, repeated_cv_summary

MIN_EVENTS = 30
MIN_EVENTS_PER_COVARIATE = 10
SUBTYPE_REFERENCE_CODE = 1  # RRMS -- dummies for PPMS(2)/SPMS(3)
REDUCED_CONFOUNDERS = [AGE_COLUMN, SEX_COLUMN, "baseline_edss", "follow_up_years"]
MAX_EDSS_DISAGREEMENT_EXCLUSIONS = 4  # "about 1%" of ~407 MS patients


class CheckFailedError(RuntimeError):
    pass


def run_check1(df_ms: pd.DataFrame) -> pd.DataFrame:
    """Validity still stops immediately on any out-of-range EDSS value.
    An eye disagreement no longer stops the run: the whole patient is
    excluded (returned df omits every one of their rows), reported by
    ID + disagreeing values, and the run only stops if more than
    MAX_EDSS_DISAGREEMENT_EXCLUSIONS patients are excluded this way."""
    print(f"=== CHECK 1: EDSS eye-consistency and validity, MS patients only (n={df_ms[PATIENT_ID_COLUMN].nunique()}) ===")
    result = check_edss_consistency_and_validity(df_ms)
    print(f"Visit-groups checked: {result['n_visit_groups_checked']}")
    print(f"Invalid (non-half-point) EDSS values: {result['n_invalid_values']} rows, values={result['invalid_values']}")
    if result["n_invalid_values"] > 0:
        raise CheckFailedError(f"CHECK 1 FAILED: {result['n_invalid_values']} invalid EDSS value(s) found -- see above.")

    excluded_patient_ids = sorted({v["patient_id"] for v in result["inconsistent_visits"]})
    print(f"Patients excluded for an EDSS eye disagreement: {len(excluded_patient_ids)}")
    for v in result["inconsistent_visits"]:
        print(f"  EXCLUDED patient_id={v['patient_id']}, Sequenz={v['sequenz']}, values={v['values']}")

    if len(excluded_patient_ids) > MAX_EDSS_DISAGREEMENT_EXCLUSIONS:
        raise CheckFailedError(
            f"CHECK 1 FAILED: {len(excluded_patient_ids)} MS patients excluded for an EDSS eye "
            f"disagreement (> {MAX_EDSS_DISAGREEMENT_EXCLUSIONS})."
        )
    print(f"CHECK 1 PASSED ({len(excluded_patient_ids)} <= {MAX_EDSS_DISAGREEMENT_EXCLUSIONS} patient(s) excluded).")
    return df_ms[~df_ms[PATIENT_ID_COLUMN].isin(excluded_patient_ids)].reset_index(drop=True)


def run_check2(df_ms: pd.DataFrame) -> pd.DataFrame:
    print("\n=== CHECK 2: baseline/final EDSS, >=1 year apart ===")
    edss_df = compute_baseline_and_final_edss(df_ms)
    has_both = edss_df["baseline_edss"].notna() & edss_df["final_edss"].notna()
    n_with_both = int(has_both.sum())
    median_follow_up = float(edss_df.loc[has_both, "follow_up_years"].median()) if n_with_both else float("nan")
    print(f"MS patients with both baseline and qualifying final EDSS: {n_with_both} / {len(edss_df)}")
    print(f"Median follow-up (years) among those {n_with_both}: {median_follow_up:.2f}")
    return edss_df


def run_check3(df_ms: pd.DataFrame, edss_df: pd.DataFrame) -> pd.DataFrame:
    print("\n=== CHECK 3: unconfirmed EDSS worsening outcome ===")
    edss_df = edss_df.copy()
    edss_df["worsening"] = compute_edss_worsening_outcome(edss_df["baseline_edss"], edss_df["final_edss"])
    n_undefined_bin = int(
        (edss_df["baseline_edss"].notna() & edss_df["final_edss"].notna() & edss_df["worsening"].isna()).sum()
    )
    n_events = int(edss_df["worsening"].sum())
    n_defined = int(edss_df["worsening"].notna().sum())
    print(f"Events (worsening==1) overall: {n_events} / {n_defined} with a defined outcome "
          f"({n_undefined_bin} excluded with baseline EDSS==0.5, undefined bin)")

    subtypes = df_ms.groupby(PATIENT_ID_COLUMN)[DIAGNOSIS_COLUMN].first()
    merged = edss_df.merge(subtypes.rename("subtype"), on=PATIENT_ID_COLUMN, how="left")
    print("Events by subtype:")
    for code, label in {1: "RRMS", 2: "PPMS", 3: "SPMS"}.items():
        sub = merged[merged["subtype"] == code]
        n_ev = int(sub["worsening"].sum())
        n_def = int(sub["worsening"].notna().sum())
        print(f"  {label}: {n_ev} / {n_def}")

    if n_events < MIN_EVENTS:
        raise CheckFailedError(f"CHECK 3 FAILED: only {n_events} events (< {MIN_EVENTS}).")
    print("CHECK 3 PASSED.")
    return edss_df


def build_prognosis_cohort(df_ms: pd.DataFrame, edss_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Same baseline + ON-history-exclusion + eye-averaging pipeline as
    the replication, plus baseline Disease_Duration_FINAL and the
    CHECK 2/3 outcome, merged into one participant-level table."""
    baseline_rows = select_baseline_included_rows(df_ms)
    kept, excl_stats = apply_on_history_eye_exclusion(baseline_rows)
    eye_avg = average_eyes_to_participant(kept)

    baseline_duration = baseline_rows.groupby(PATIENT_ID_COLUMN)[DISEASE_DURATION_COLUMN].first()
    cohort = eye_avg.merge(baseline_duration, on=PATIENT_ID_COLUMN, how="left").merge(edss_df, on=PATIENT_ID_COLUMN, how="left")
    return cohort, excl_stats


def resolve_full_confounders(cohort: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Adds subtype (PPMS/SPMS, RRMS reference) and center dummy columns
    to `cohort`, returns (augmented_df, full_model_confounder_names)."""
    subtype_dummies = pd.get_dummies(cohort[DIAGNOSIS_COLUMN], prefix="subtype", drop_first=False).astype(float)
    subtype_dummies = subtype_dummies.drop(columns=[f"subtype_{SUBTYPE_REFERENCE_CODE}"], errors="ignore")
    center_dummies = pd.get_dummies(cohort[CENTER_COLUMN], prefix=CENTER_COLUMN, drop_first=True).astype(float)

    augmented = pd.concat([cohort.reset_index(drop=True), subtype_dummies.reset_index(drop=True),
                            center_dummies.reset_index(drop=True)], axis=1)
    full_confounders = (
        [AGE_COLUMN, SEX_COLUMN] + list(subtype_dummies.columns) + list(center_dummies.columns)
        + ["baseline_edss", DISEASE_DURATION_COLUMN, "follow_up_years"]
    )
    return augmented, full_confounders


def primary_analysis(cohort: pd.DataFrame) -> dict:
    print("\n=== PRIMARY: worsening ~ standardized GCIPL_new + confounders ===")
    augmented, full_confounders = resolve_full_confounders(cohort)
    complete_case = augmented[[GCIPL_COLUMN, "worsening"] + full_confounders].dropna()
    n = len(complete_case)
    n_events = int(complete_case["worsening"].sum())
    n_covariates_full = len(full_confounders) + 1  # +1 for GCIPL_new itself
    epv_full = n_events / n_covariates_full if n_covariates_full else float("nan")

    if epv_full < MIN_EVENTS_PER_COVARIATE:
        print(f"Full model: {n_events} events / {n_covariates_full} covariates = {epv_full:.1f} EPV "
              f"(< {MIN_EVENTS_PER_COVARIATE}) -> using the REDUCED model instead.")
        confounders = REDUCED_CONFOUNDERS
        model_used = "reduced"
    else:
        print(f"Full model: {n_events} events / {n_covariates_full} covariates = {epv_full:.1f} EPV "
              f"(>= {MIN_EVENTS_PER_COVARIATE}) -> using the FULL model.")
        confounders = full_confounders
        model_used = "full"

    result = adjusted_association_test(augmented, feature_col=GCIPL_COLUMN, outcome_col="worsening",
                                        confounders=confounders, standardize=True)
    result["model_used"] = model_used
    result["n_total"] = len(cohort)
    result["n_missing"] = len(cohort) - result["n"]
    print(f"n_total={result['n_total']}, n_missing={result['n_missing']}, n_used={result['n']}, model={model_used}")
    print(f"GCIPL_new odds ratio per SD (adjusted for {result['confounders_adjusted']}): "
          f"OR={result['odds_ratio']:.3f} [{result['ci_low']:.3f}, {result['ci_high']:.3f}], p={result['p_value']:.4f}")
    return result, confounders, augmented


def secondary_analysis(augmented: pd.DataFrame, confounders: list[str], n_repeats: int, n_bootstrap: int, seed: int = RANDOM_SEED) -> dict:
    print("\n=== SECONDARY: incremental value of GCIPL_new over the clinical model ===")
    cols_needed = [PATIENT_ID_COLUMN, GCIPL_COLUMN, "worsening"] + confounders
    sub = augmented[cols_needed].dropna().reset_index(drop=True)
    labels = sub["worsening"].values.astype(int)
    patient_ids = sub[PATIENT_ID_COLUMN].values
    print(f"n_used={len(sub)}, events={int(labels.sum())}")

    clinical_cols = confounders
    full_cols = confounders + [GCIPL_COLUMN]

    rep_clinical = repeated_cv_summary(sub, labels, patient_ids, clinical_cols, n_repeats=n_repeats, base_seed=0)["pooled_oof_auroc"]
    rep_full = repeated_cv_summary(sub, labels, patient_ids, full_cols, n_repeats=n_repeats, base_seed=0)["pooled_oof_auroc"]
    print(f"Clinical-only pooled OOF AUROC across {rep_clinical['n']} repeats: mean={rep_clinical['mean']:.3f}, sd={rep_clinical['sd']:.3f}")
    print(f"Clinical+GCIPL pooled OOF AUROC across {rep_full['n']} repeats: mean={rep_full['mean']:.3f}, sd={rep_full['sd']:.3f}")

    det_splits = list(group_kfold_by_patient(patient_ids, labels, SplitConfig()))
    _, oof_clinical = cv_pass(sub, labels, patient_ids, clinical_cols, det_splits, seed=seed)
    _, oof_full = cv_pass(sub, labels, patient_ids, full_cols, det_splits, seed=seed)

    diff_ci = bootstrap_metric_difference(auroc, labels, oof_full, oof_clinical, n_bootstrap=n_bootstrap, patient_ids=patient_ids, seed=seed)
    delong = delong_roc_test(labels, oof_full, oof_clinical)

    print(f"Difference (clinical+GCIPL - clinical-only) on this split: {diff_ci['point_diff']:.3f}, "
          f"95% CI=[{diff_ci['ci_low']:.3f}, {diff_ci['ci_high']:.3f}] ({diff_ci['n_bootstrap_valid']} valid resamples)")
    print(f"DeLong test on this split's pooled predictions: AUROC_full={delong['auc_a']:.3f}, "
          f"AUROC_clinical={delong['auc_b']:.3f}, z={delong['z']:.3f}, p={delong['p_value']:.4f}")

    return {
        "n_used": len(sub), "n_events": int(labels.sum()),
        "clinical_repeated": rep_clinical, "full_repeated": rep_full,
        "diff_ci": diff_ci, "delong": delong,
    }


def main():
    parser = argparse.ArgumentParser(description="Revised MS-OCT prognosis test: checks first, stop if any fails.")
    parser.add_argument("--reference-xlsx", type=Path,
                         default=MS_OCT_LARGE_RAW_DIR / "source_data" / "NCOMMS-22-06020F_SourceData.xlsx")
    parser.add_argument("--n-repeats", type=int, default=20)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args()

    df = load_main_data(args.reference_xlsx)
    df_ms = df[df[DIAGNOSIS_COLUMN].isin(MS_DIAGNOSIS_CODES)].reset_index(drop=True)
    print(f"[run_ms_oct_large_prognosis_test_revised] MS patients only: {df_ms[PATIENT_ID_COLUMN].nunique()} patients, "
          f"{len(df_ms)} rows.")

    try:
        df_ms = run_check1(df_ms)
        edss_df = run_check2(df_ms)
        edss_df = run_check3(df_ms, edss_df)
    except CheckFailedError as e:
        print(f"\nSTOPPING: {e}", file=sys.stderr)
        sys.exit(1)

    print("\nAll checks passed. Proceeding to analysis.")
    cohort, excl_stats = build_prognosis_cohort(df_ms, edss_df)
    print(f"ON-history eye exclusion: {excl_stats['n_eyes_excluded']}/{excl_stats['n_eyes_total']} eyes excluded; "
          f"{excl_stats['n_patients_fully_excluded']} patient(s) fully excluded.")
    n_no_gcipl = int(cohort[GCIPL_COLUMN].isna().sum())
    print(f"Patients without usable GCIPL_new: {n_no_gcipl} / {len(cohort)} (dropped from the analysis below).")

    _, confounders, augmented = primary_analysis(cohort)
    secondary_analysis(augmented, confounders, n_repeats=args.n_repeats, n_bootstrap=args.n_bootstrap)


if __name__ == "__main__":
    main()
