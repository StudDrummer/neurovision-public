"""
Large MS-OCT dataset (Kraemer et al., Nature Communications 2024):
checks first, analysis only if every check passes.

CHECK 1: compare the public CC BY 4.0 source-data file against the main
file on every shared column the task lists. If identical, the
source-data file is used for the analysis below (per the task).
CHECK 2: value counts for the eye/sex/inclusion/ON-history/visit columns;
stop if OCT_included or any of the three named ON-history columns isn't
coded 0/1 (ignoring NaN, which is missingness, not a third code).
CHECK 3: participant counts by Zentrum x Verlaufsform (report only, no
pass/fail condition attached to it by the task).

ANALYSIS (only if all checks pass):
  - Baseline: OCT_included==1 rows only, then each patient's lowest
    remaining Sequenz (data/ms_oct_large_reader.select_baseline_included_rows).
  - Eye exclusion: drop an eye-row if RBNinVergangenheit, HistoryofON_GCIPL,
    or AnyHistoryOfON equals 1, or if all three are missing
    (apply_on_history_eye_exclusion) -- eyes/patients excluded reported.
  - Average remaining eyes to one row per patient (average_eyes_to_participant).
  - Diagnosis mapping (0=control, 1=RRMS, 2=PPMS, 3=SPMS) is GIVEN by the
    task ("inferred from published group sizes"), not re-derived here.
  PRIMARY, GCIPL_new, all MS (1,2,3) vs control (0):
    (a) Mann-Whitney U + group medians.
    (b) GCIPL-alone logistic regression: patient-grouped stratified 5-fold
        CV repeated 20x -> pooled out-of-fold AUROC (mean/SD), patient-level
        bootstrap 95% CI (1000 resamples), 1000-permutation p-value (null
        built from the identical 20x-repeated-CV recipe, same design as
        the schizophrenia-OCT and RETFound-embedding analyses).
    (c) MS status ~ standardized GCIPL_new + age + sex + center (categorical,
        dummy-coded, center 0 as reference) -> OR per SD of GCIPL_new, 95% CI, p.
  SECONDARY (Holm-corrected together, family of 2): Mann-Whitney for
    RNFL_new and globalpRNFL, same MS-vs-control groups.
  SUBTYPES (Holm-corrected together, family of 3): Mann-Whitney GCIPL_new
    for RRMS-vs-control, PPMS-vs-control, SPMS-vs-control separately.

Every analysis reports its own n and missingness. Nothing beyond what's
listed above is run.

Usage:
    python -m neurovision.pipeline.run_ms_oct_large_gcipl_analysis
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from neurovision.config import MS_OCT_LARGE_RAW_DIR, RANDOM_SEED, SplitConfig
from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    CENTER_COLUMN,
    DIAGNOSIS_COLUMN,
    EYE_SIDE_COLUMN,
    GCIPL_COLUMN,
    MRNFL_COLUMN,
    OCT_INCLUDED_COLUMN,
    ON_EXCLUSION_COLUMNS,
    PRNFL_COLUMN,
    SEX_COLUMN,
    VISIT_COLUMN,
    apply_on_history_eye_exclusion,
    assign_ms_vs_control_group,
    average_eyes_to_participant,
    compare_main_and_reference,
    load_main_data,
    select_baseline_included_rows,
    PATIENT_ID_COLUMN,
)
from neurovision.data.splits import group_kfold_by_patient
from neurovision.evaluation.metrics import auroc
from neurovision.explainability.feature_association import adjusted_association_test
from neurovision.stats.bootstrap import bootstrap_ci
from neurovision.stats.hardening import adjust_pvalues, cv_pass, repeated_cv_summary

CHECK1_COMPARE_COLUMNS = [
    DIAGNOSIS_COLUMN, SEX_COLUMN, AGE_COLUMN, CENTER_COLUMN, OCT_INCLUDED_COLUMN,
    GCIPL_COLUMN, MRNFL_COLUMN, PRNFL_COLUMN,
] + ON_EXCLUSION_COLUMNS  # RBNinVergangenheit, HistoryofON_GCIPL, AnyHistoryOfON
CHECK1_KEY_COLUMNS = [PATIENT_ID_COLUMN, VISIT_COLUMN, EYE_SIDE_COLUMN]

CHECK2_VALUE_COUNT_COLUMNS = [EYE_SIDE_COLUMN, SEX_COLUMN, OCT_INCLUDED_COLUMN] + ON_EXCLUSION_COLUMNS + [VISIT_COLUMN]
CHECK2_BINARY_COLUMNS = [OCT_INCLUDED_COLUMN] + ON_EXCLUSION_COLUMNS

SUBTYPE_CODES = {"RRMS": 1, "PPMS": 2, "SPMS": 3}


class CheckFailedError(RuntimeError):
    pass


def run_check1_compare_files(main_df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    print("=== CHECK 1: main file vs. source-data file, shared columns ===")
    result = compare_main_and_reference(main_df, ref_df, CHECK1_KEY_COLUMNS, CHECK1_COMPARE_COLUMNS)
    for _, row in result.iterrows():
        print(f"  {row['column']:<22} n_compared={row['n_compared']} n_mismatched={row['n_mismatched']}")
    total_mismatched = int(result["n_mismatched"].sum())
    if total_mismatched > 0:
        raise CheckFailedError(f"CHECK 1 FAILED: {total_mismatched} total mismatched values across shared columns.")
    print("CHECK 1 PASSED: every shared column is identical between the two files.")
    return result


def run_check2_value_counts(df: pd.DataFrame) -> None:
    print("\n=== CHECK 2: value counts ===")
    for col in CHECK2_VALUE_COUNT_COLUMNS:
        print(f"\n--- {col} ---")
        print(df[col].value_counts(dropna=False).sort_index().to_string())

    for col in CHECK2_BINARY_COLUMNS:
        real_values = set(df[col].dropna().unique().tolist())
        if not real_values.issubset({0, 1}):
            raise CheckFailedError(f"CHECK 2 FAILED: {col!r} has non-0/1 value(s) {real_values - {0, 1}}.")
    print("\nCHECK 2 PASSED: OCT_included and all three named ON-history columns are coded 0/1 (NaN aside).")


def run_check3_center_by_diagnosis(df: pd.DataFrame) -> pd.DataFrame:
    print("\n=== CHECK 3: participant counts by Zentrum x Verlaufsform ===")
    participant = df.groupby(PATIENT_ID_COLUMN)[[CENTER_COLUMN, DIAGNOSIS_COLUMN]].first()
    crosstab = pd.crosstab(participant[CENTER_COLUMN], participant[DIAGNOSIS_COLUMN])
    print(crosstab.to_string())
    print(f"\nRow totals (per {CENTER_COLUMN}):\n{crosstab.sum(axis=1).to_string()}")
    print(f"\nColumn totals (per {DIAGNOSIS_COLUMN}):\n{crosstab.sum(axis=0).to_string()}")
    print(f"\nGrand total: {crosstab.values.sum()} participants")
    return crosstab


def mann_whitney_with_medians(df: pd.DataFrame, value_col: str, mask_a: pd.Series, mask_b: pd.Series, label_a: str, label_b: str) -> dict:
    n_total = int(mask_a.sum() + mask_b.sum())
    a = df.loc[mask_a, value_col].dropna()
    b = df.loc[mask_b, value_col].dropna()
    n_missing = n_total - len(a) - len(b)
    mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "value_col": value_col, "label_a": label_a, "label_b": label_b,
        "n_total": n_total, "n_missing": n_missing, "n_a": len(a), "n_b": len(b),
        "median_a": float(a.median()), "median_b": float(b.median()),
        "statistic": float(mw.statistic), "p_value": float(mw.pvalue),
    }


def print_mw_result(r: dict) -> None:
    print(f"{r['value_col']} ({r['label_a']} vs {r['label_b']}): n_total={r['n_total']}, n_missing={r['n_missing']} "
          f"({r['label_a']} n={r['n_a']}, {r['label_b']} n={r['n_b']})")
    print(f"  {r['label_a']} median: {r['median_a']:.3f} | {r['label_b']} median: {r['median_b']:.3f}")
    print(f"  Mann-Whitney U = {r['statistic']:.1f}, two-sided p = {r['p_value']:.4f}")


def gcipl_cv_auroc(df: pd.DataFrame, n_repeats: int, n_bootstrap: int, n_permutations: int, seed: int = RANDOM_SEED) -> dict:
    sub = df[[PATIENT_ID_COLUMN, GCIPL_COLUMN, "group_binary"]].dropna().reset_index(drop=True)
    n_missing = len(df) - len(sub)
    feature_df = sub[[GCIPL_COLUMN]]
    labels = sub["group_binary"].values.astype(int)
    patient_ids = sub[PATIENT_ID_COLUMN].values

    repeated = repeated_cv_summary(feature_df, labels, patient_ids, [GCIPL_COLUMN], n_repeats=n_repeats, base_seed=0)
    pooled = repeated["pooled_oof_auroc"]
    real_auroc = pooled["mean"]

    det_splits = list(group_kfold_by_patient(patient_ids, labels, SplitConfig()))
    _, det_oof = cv_pass(feature_df, labels, patient_ids, [GCIPL_COLUMN], det_splits, seed=seed)
    ci = bootstrap_ci(auroc, labels, det_oof, n_bootstrap=n_bootstrap, patient_ids=patient_ids, seed=seed)

    rng = np.random.default_rng(seed)
    unique_patients = np.unique(patient_ids)
    patient_label_map = {pid: labels[list(patient_ids).index(pid)] for pid in unique_patients}
    permuted = []
    for _ in range(n_permutations):
        shuffled_by_patient = dict(zip(unique_patients, rng.permutation([patient_label_map[p] for p in unique_patients])))
        shuffled_labels = np.array([shuffled_by_patient[pid] for pid in patient_ids])
        perm = repeated_cv_summary(feature_df, shuffled_labels, patient_ids, [GCIPL_COLUMN], n_repeats=n_repeats)
        if perm["pooled_oof_auroc"]["n"] > 0:
            permuted.append(perm["pooled_oof_auroc"]["mean"])
    permuted = np.array(permuted)
    p_value = float(((permuted >= real_auroc).sum() + 1) / (len(permuted) + 1))

    return {
        "n_total": len(df), "n_missing": n_missing, "n_used": len(sub),
        "pooled_oof_auroc_mean": pooled["mean"], "pooled_oof_auroc_sd": pooled["sd"], "n_repeats": pooled["n"],
        "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "n_bootstrap_valid": ci["n_bootstrap_valid"],
        "p_value": p_value, "n_permutations": len(permuted),
        "null_mean": float(permuted.mean()), "null_sd": float(permuted.std()),
    }


def print_cv_result(r: dict) -> None:
    print(f"n_total={r['n_total']}, n_missing(GCIPL_new)={r['n_missing']}, n_used={r['n_used']}")
    print(f"Pooled out-of-fold AUROC across {r['n_repeats']} repeats: "
          f"mean={r['pooled_oof_auroc_mean']:.3f}, sd={r['pooled_oof_auroc_sd']:.3f}")
    print(f"Patient-level bootstrap 95% CI: [{r['ci_low']:.3f}, {r['ci_high']:.3f}] "
          f"({r['n_bootstrap_valid']} valid resamples)")
    print(f"Permutation null (n={r['n_permutations']}): mean={r['null_mean']:.3f}, sd={r['null_sd']:.3f}")
    print(f"One-sided permutation p-value (P[permuted >= real]): {r['p_value']:.4f}")


def gcipl_confounder_check(df: pd.DataFrame) -> dict:
    center_dummies = pd.get_dummies(df[CENTER_COLUMN], prefix=CENTER_COLUMN, drop_first=True).astype(float)
    augmented = pd.concat([df.reset_index(drop=True), center_dummies.reset_index(drop=True)], axis=1)
    confounders = [AGE_COLUMN, SEX_COLUMN] + list(center_dummies.columns)

    result = adjusted_association_test(
        augmented, feature_col=GCIPL_COLUMN, outcome_col="group_binary", confounders=confounders, standardize=True,
    )
    result["n_total"] = len(df)
    result["n_missing"] = len(df) - result["n"]
    return result


def print_confounder_result(r: dict) -> None:
    print(f"n_total={r['n_total']}, n_missing={r['n_missing']}, n_used={r['n']}")
    print(f"GCIPL_new odds ratio per SD (adjusted for {r['confounders_adjusted']}): "
          f"OR={r['odds_ratio']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}], p={r['p_value']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Large MS-OCT dataset: checks, then GCIPL analysis if all checks pass.")
    parser.add_argument("--main-xlsx", type=Path, default=MS_OCT_LARGE_RAW_DIR / "data_04112023_JK_FINAL.xlsx")
    parser.add_argument("--reference-xlsx", type=Path,
                         default=MS_OCT_LARGE_RAW_DIR / "source_data" / "NCOMMS-22-06020F_SourceData.xlsx")
    parser.add_argument("--n-repeats", type=int, default=20)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-permutations", type=int, default=1000)
    args = parser.parse_args()

    main_df = load_main_data(args.main_xlsx)
    ref_df = load_main_data(args.reference_xlsx)

    try:
        run_check1_compare_files(main_df, ref_df)
        df = ref_df  # CHECK 1 passed -> use the source-data (CC BY 4.0) file, per the task
        run_check2_value_counts(df)
        run_check3_center_by_diagnosis(df)
    except CheckFailedError as e:
        print(f"\nSTOPPING: {e}", file=sys.stderr)
        sys.exit(1)

    print("\nAll checks passed. Proceeding to analysis.")

    baseline = select_baseline_included_rows(df)
    print(f"\nBaseline (OCT_included==1, each patient's lowest remaining Sequenz): "
          f"{len(baseline)} eye-rows, {baseline[PATIENT_ID_COLUMN].nunique()} patients.")

    kept, excl_stats = apply_on_history_eye_exclusion(baseline)
    print(f"\nON-history eye exclusion: {excl_stats['n_eyes_excluded']}/{excl_stats['n_eyes_total']} eyes excluded "
          f"({excl_stats['n_eyes_excluded_by_positive_flag']} by a positive flag, "
          f"{excl_stats['n_eyes_excluded_by_all_missing']} by all three missing); "
          f"{excl_stats['n_eyes_kept']} eyes kept.")
    print(f"Patients: {excl_stats['n_patients_before']} before -> {excl_stats['n_patients_after']} after "
          f"({excl_stats['n_patients_fully_excluded']} patient(s) fully excluded, both eyes gone).")

    participant = average_eyes_to_participant(kept)
    participant["group"] = assign_ms_vs_control_group(participant[DIAGNOSIS_COLUMN])
    participant["group_binary"] = participant["group"].map({"control": 0, "MS": 1})

    print(f"\nParticipant-level cohort after averaging: n={len(participant)} "
          f"({int((participant['group']=='control').sum())} control, {int((participant['group']=='MS').sum())} MS)")
    for col in [GCIPL_COLUMN, MRNFL_COLUMN, PRNFL_COLUMN]:
        n_missing = int(participant[col].isna().sum())
        print(f"  {col} missing at participant level: {n_missing}/{len(participant)}")

    print(f"\n=== PRIMARY (a): GCIPL_new, Mann-Whitney U, MS vs control ===")
    mw_a = mann_whitney_with_medians(participant, GCIPL_COLUMN, participant["group"] == "MS", participant["group"] == "control", "MS", "control")
    print_mw_result(mw_a)

    print(f"\n=== PRIMARY (b): GCIPL-alone logistic regression, repeated CV ===")
    cv_b = gcipl_cv_auroc(participant, n_repeats=args.n_repeats, n_bootstrap=args.n_bootstrap, n_permutations=args.n_permutations)
    print_cv_result(cv_b)

    print(f"\n=== PRIMARY (c): GCIPL_new confounding check (age + sex + center) ===")
    conf_c = gcipl_confounder_check(participant)
    print_confounder_result(conf_c)

    print(f"\n=== SECONDARY (Holm-corrected together, n=2): RNFL_new, globalpRNFL, MS vs control ===")
    secondary_results = [
        mann_whitney_with_medians(participant, col, participant["group"] == "MS", participant["group"] == "control", "MS", "control")
        for col in [MRNFL_COLUMN, PRNFL_COLUMN]
    ]
    holm_secondary = adjust_pvalues([r["p_value"] for r in secondary_results], "holm")
    for r, p_holm in zip(secondary_results, holm_secondary):
        print_mw_result(r)
        print(f"  Holm-adjusted p (family of 2): {p_holm:.4f}")

    print(f"\n=== SUBTYPES (Holm-corrected together, n=3): GCIPL_new, each MS subtype vs control ===")
    subtype_results = []
    for label, code in SUBTYPE_CODES.items():
        mask_subtype = participant[DIAGNOSIS_COLUMN] == code
        mask_control = participant["group"] == "control"
        subtype_results.append(mann_whitney_with_medians(participant, GCIPL_COLUMN, mask_subtype, mask_control, label, "control"))
    holm_subtypes = adjust_pvalues([r["p_value"] for r in subtype_results], "holm")
    for r, p_holm in zip(subtype_results, holm_subtypes):
        print_mw_result(r)
        print(f"  Holm-adjusted p (family of 3): {p_holm:.4f}")


if __name__ == "__main__":
    main()
