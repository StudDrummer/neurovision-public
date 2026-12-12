"""
Phase 2, Boudriot et al. (2022) schizophrenia OCT dataset
(~/neurovision_data/schizophrenia_oct/data.csv, Zenodo 5813675): does
macular GCIPL (mgcipl) thickness differ between patients (schizophrenia +
schizoaffective disorder, combined) and controls, and does that
association survive adjusting for confounders?

Exactly the analyses specified, nothing else:
  PRIMARY (mgcipl, patients [diagnosis 2+3] vs controls [diagnosis 1],
  diagnosis 4 excluded -- confirmed real n=1, per DIAGNOSIS_LABELS):
    (a) Mann-Whitney U + group medians.
    (b) mgcipl-alone logistic regression: participant-grouped stratified
        5-fold CV repeated 20x -> pooled out-of-fold AUROC (mean/SD across
        repeats), patient-level bootstrap 95% CI (1000 resamples), and a
        1000-permutation p-value on that same pooled-OOF-AUROC statistic
        (the null is built from the IDENTICAL 20x-repeated-CV recipe used
        for the real value, same design as
        run_ms_oct_retfound_embedding_test.py's Model 4).
    (c) Confounding check: diagnosis ~ standardized mgcipl + age + sex +
        mac_signal_strength + t1d + t2d + hypertension + smoking + bmi
        (explainability.feature_association.adjusted_association_test) --
        odds ratio per SD of mgcipl, 95% CI, p, and n after complete-case
        exclusion.

  SECONDARY (Holm-corrected together, same patients-vs-controls groups):
    Mann-Whitney U for mrnfl, prnfl_mean, vd_etdrs_inner_ring.

  SENSITIVITY (labeled below): (a) and (c) repeated for diagnosis==2
  (schizophrenia) only vs diagnosis==1 (control) -- schizoaffective
  disorder excluded from this comparison, unlike the primary combined
  group.

  EXPLORATORY (labeled below): Spearman correlation of mgcipl with
  illness_duration, patients only (diagnosis 2+3) -- illness_duration is
  confirmed real-missing for every control (not applicable to them), so
  this is structurally patients-only, not a choice made here. Follow-up
  (same EXPLORATORY label, patients only): the partial Spearman
  correlation of mgcipl with illness_duration controlling for age
  (rank-based: Spearman == Pearson on ranks, so the standard partial-
  correlation formula applied to ranks of mgcipl/illness_duration/age is
  the rank-based partial correlation), and separately an OLS linear
  regression of mgcipl on illness_duration + age + sex.

Every analysis reports its own n and missingness explicitly -- no shared
"the cohort is N" framing, since each analysis's complete-case set differs
(mgcipl missing for 1 participant; vd_etdrs_inner_ring missing for more;
illness_duration missing for all controls + 2 patients -- see
data/schizophrenia_oct_reader.py's module docstring).

Usage:
    python -m neurovision.pipeline.run_schizophrenia_oct_mgcipl_analysis
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from neurovision.config import RANDOM_SEED, SCHIZOPHRENIA_OCT_RAW_DIR, SplitConfig
from neurovision.data.schizophrenia_oct_reader import (
    assign_combined_group,
    load_raw,
    to_participant_level_eye_averaged,
)
from neurovision.data.splits import group_kfold_by_patient
from neurovision.evaluation.metrics import auroc
from neurovision.explainability.feature_association import adjusted_association_test
from neurovision.stats.bootstrap import bootstrap_ci
from neurovision.stats.hardening import adjust_pvalues, cv_pass, repeated_cv_summary

SECONDARY_COLS = ["mrnfl", "prnfl_mean", "vd_etdrs_inner_ring"]
CONFOUNDER_COLS = ["age", "is_female", "mac_signal_strength", "t1d", "t2d", "hypertension", "smoking", "bmi"]


def _add_derived_columns(participant_df: pd.DataFrame) -> pd.DataFrame:
    df = participant_df.copy()
    df["group"] = assign_combined_group(df["diagnosis"])
    df["group_binary"] = df["group"].map({"control": 0, "patient": 1})
    df["is_female"] = (df["sex"] == "f").astype(float)
    return df


def mann_whitney_with_medians(df: pd.DataFrame, value_col: str, group_col: str = "group") -> dict:
    """Complete-case (drop NaN on value_col) Mann-Whitney U, control vs
    patient, with group medians and explicit n/missingness."""
    n_total = len(df)
    sub = df[[value_col, group_col]].dropna()
    n_missing = n_total - len(sub)
    control = sub.loc[sub[group_col] == "control", value_col]
    patient = sub.loc[sub[group_col] == "patient", value_col]
    mw = stats.mannwhitneyu(control, patient, alternative="two-sided")
    return {
        "value_col": value_col,
        "n_total": n_total,
        "n_missing": n_missing,
        "n_control": len(control),
        "n_patient": len(patient),
        "control_median": float(control.median()),
        "patient_median": float(patient.median()),
        "statistic": float(mw.statistic),
        "p_value": float(mw.pvalue),
    }


def mgcipl_cv_auroc(
    df: pd.DataFrame,
    n_repeats: int,
    n_bootstrap: int,
    n_permutations: int,
    seed: int = RANDOM_SEED,
) -> dict:
    """(b): mgcipl-alone logistic regression, patient-grouped stratified
    5-fold CV repeated n_repeats x, bootstrap CI, and a permutation test
    whose null is built from the SAME n_repeats-repeated-CV statistic."""
    sub = df[["id", "mgcipl", "group_binary"]].dropna().reset_index(drop=True)
    n_missing = len(df) - len(sub)
    feature_df = sub[["mgcipl"]]
    labels = sub["group_binary"].values.astype(int)
    patient_ids = sub["id"].values

    repeated = repeated_cv_summary(feature_df, labels, patient_ids, ["mgcipl"], n_repeats=n_repeats, base_seed=0)
    pooled = repeated["pooled_oof_auroc"]
    real_auroc = pooled["mean"]

    det_splits = list(group_kfold_by_patient(patient_ids, labels, SplitConfig()))
    _, det_oof = cv_pass(feature_df, labels, patient_ids, ["mgcipl"], det_splits, seed=seed)
    ci = bootstrap_ci(auroc, labels, det_oof, n_bootstrap=n_bootstrap, patient_ids=patient_ids, seed=seed)

    rng = np.random.default_rng(seed)
    unique_patients = np.unique(patient_ids)
    patient_label_map = {pid: labels[list(patient_ids).index(pid)] for pid in unique_patients}
    permuted = []
    for _ in range(n_permutations):
        shuffled_by_patient = dict(zip(unique_patients, rng.permutation([patient_label_map[p] for p in unique_patients])))
        shuffled_labels = np.array([shuffled_by_patient[pid] for pid in patient_ids])
        # base_seed left at its default (0), as for the real statistic. The
        # folds are label-stratified, so permuted labels still give different
        # folds; the test is valid because the statistic is a fixed function
        # of (features, labels). NOTE (2026-10-21 audit): the bootstrap CI
        # above comes from one deterministic split, not this statistic; see
        # run_audit_corrections.py --part consistent-ci.
        perm = repeated_cv_summary(feature_df, shuffled_labels, patient_ids, ["mgcipl"], n_repeats=n_repeats)
        if perm["pooled_oof_auroc"]["n"] > 0:
            permuted.append(perm["pooled_oof_auroc"]["mean"])
    permuted = np.array(permuted)
    p_value = float(((permuted >= real_auroc).sum() + 1) / (len(permuted) + 1))

    return {
        "n_total": len(df),
        "n_missing": n_missing,
        "n_used": len(sub),
        "pooled_oof_auroc_mean": pooled["mean"],
        "pooled_oof_auroc_sd": pooled["sd"],
        "n_repeats": pooled["n"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "n_bootstrap_valid": ci["n_bootstrap_valid"],
        "p_value": p_value,
        "n_permutations": len(permuted),
        "null_mean": float(permuted.mean()),
        "null_sd": float(permuted.std()),
    }


def mgcipl_confounder_check(df: pd.DataFrame) -> dict:
    """(c): diagnosis ~ standardized mgcipl + confounders."""
    result = adjusted_association_test(
        df, feature_col="mgcipl", outcome_col="group_binary", confounders=CONFOUNDER_COLS, standardize=True,
    )
    result["n_total"] = len(df)
    result["n_missing"] = len(df) - result["n"]
    return result


def partial_spearman_mgcipl_illness_duration(df: pd.DataFrame) -> dict:
    """
    EXPLORATORY follow-up: rank-based (Spearman) partial correlation
    between mgcipl and illness_duration, controlling for age, patients
    only. Spearman correlation IS Pearson correlation computed on ranks,
    so the rank-based partial correlation is the standard partial-
    correlation formula applied to the ranks of all three variables:

        r_xy.z = (r_xy - r_xz*r_yz) / sqrt((1 - r_xz^2) * (1 - r_yz^2))

    with r_xy/r_xz/r_yz the pairwise Spearman (rank-Pearson) correlations.
    Significance uses the standard partial-correlation t-test with
    df = n - 2 - k (k=1 control variable here), the same test
    scipy.stats.spearmanr itself effectively reduces to when k=0 -- not
    a separate/different test, just this one generalized to one more
    control variable.
    """
    sub = df[["mgcipl", "illness_duration", "age"]].dropna()
    n = len(sub)
    rx, ry, rz = stats.rankdata(sub["mgcipl"]), stats.rankdata(sub["illness_duration"]), stats.rankdata(sub["age"])
    r_xy = np.corrcoef(rx, ry)[0, 1]
    r_xz = np.corrcoef(rx, rz)[0, 1]
    r_yz = np.corrcoef(ry, rz)[0, 1]
    partial_rho = (r_xy - r_xz * r_yz) / np.sqrt((1 - r_xz**2) * (1 - r_yz**2))

    df_resid = n - 3  # n - 2 - k, k=1 (age)
    t_stat = partial_rho * np.sqrt(df_resid / (1 - partial_rho**2))
    p_value = float(2 * stats.t.sf(abs(t_stat), df_resid))

    return {
        "n_total": len(df),
        "n_missing": len(df) - n,
        "n_used": n,
        "partial_rho": float(partial_rho),
        "unadjusted_rho_mgcipl_illness_duration": float(r_xy),
        "p_value": p_value,
    }


def ols_mgcipl_on_illness_duration_age_sex(df: pd.DataFrame) -> dict:
    """
    EXPLORATORY follow-up: OLS linear regression of mgcipl on
    illness_duration + age + sex (is_female), patients only. Returns raw
    (unstandardized) coefficients, their p-values, n, and R^2.
    """
    cols = ["mgcipl", "illness_duration", "age", "is_female"]
    sub = df[cols].dropna()
    X = sm.add_constant(sub[["illness_duration", "age", "is_female"]])
    y = sub["mgcipl"]
    model = sm.OLS(y, X).fit()
    return {
        "n_total": len(df),
        "n_missing": len(df) - len(sub),
        "n_used": len(sub),
        "coefficients": model.params.to_dict(),
        "p_values": model.pvalues.to_dict(),
        "r_squared": float(model.rsquared),
    }


def print_mw_result(label: str, r: dict) -> None:
    print(f"{label}: n_total={r['n_total']}, n_missing={r['n_missing']} "
          f"(control n={r['n_control']}, patient n={r['n_patient']})")
    print(f"  control median {r['value_col']}: {r['control_median']:.2f} | patient median: {r['patient_median']:.2f}")
    print(f"  Mann-Whitney U = {r['statistic']:.1f}, two-sided p = {r['p_value']:.4f}")


def print_cv_result(r: dict) -> None:
    print(f"n_total={r['n_total']}, n_missing(mgcipl)={r['n_missing']}, n_used={r['n_used']}")
    print(f"Pooled out-of-fold AUROC across {r['n_repeats']} repeats: "
          f"mean={r['pooled_oof_auroc_mean']:.3f}, sd={r['pooled_oof_auroc_sd']:.3f}")
    print(f"Patient-level bootstrap 95% CI: [{r['ci_low']:.3f}, {r['ci_high']:.3f}] "
          f"({r['n_bootstrap_valid']} valid resamples)")
    print(f"Permutation null (n={r['n_permutations']}): mean={r['null_mean']:.3f}, sd={r['null_sd']:.3f}")
    print(f"One-sided permutation p-value (P[permuted >= real]): {r['p_value']:.4f}")


def print_confounder_result(r: dict) -> None:
    print(f"n_total={r['n_total']}, n_missing={r['n_missing']}, n_used={r['n']}")
    print(f"mgcipl odds ratio per SD (adjusted for {r['confounders_adjusted']}): "
          f"OR={r['odds_ratio']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}], p={r['p_value']:.4f}")


def print_partial_spearman_result(r: dict) -> None:
    print(f"n_total={r['n_total']}, n_missing={r['n_missing']}, n_used={r['n_used']}")
    print(f"Unadjusted Spearman rho (mgcipl, illness_duration): {r['unadjusted_rho_mgcipl_illness_duration']:.3f}")
    print(f"Partial Spearman rho (mgcipl, illness_duration | age): {r['partial_rho']:.3f}, p = {r['p_value']:.4f}")


def print_ols_result(r: dict) -> None:
    print(f"n_total={r['n_total']}, n_missing={r['n_missing']}, n_used={r['n_used']}, R^2={r['r_squared']:.3f}")
    for term in ["const", "illness_duration", "age", "is_female"]:
        print(f"  {term:<16} coef={r['coefficients'][term]:>9.4f}  p={r['p_values'][term]:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Real schizophrenia-OCT mgcipl analysis (primary/secondary/sensitivity/exploratory).")
    parser.add_argument("--csv", type=Path, default=SCHIZOPHRENIA_OCT_RAW_DIR / "data.csv")
    parser.add_argument("--n-repeats", type=int, default=20)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-permutations", type=int, default=1000)
    args = parser.parse_args()
    csv_path = args.csv.expanduser()

    raw = load_raw(csv_path)
    participant_df = to_participant_level_eye_averaged(raw)
    df = _add_derived_columns(participant_df)

    n_code4 = int((df["diagnosis"] == 4).sum())
    df_primary = df[df["group"].notna()].reset_index(drop=True)
    print(f"[run_schizophrenia_oct_mgcipl_analysis] {len(df)} participants total; "
          f"excluded {n_code4} diagnosis=4 (brief psychotic disorder) participant(s) from every analysis below.")
    print(f"Primary/secondary cohort: n={len(df_primary)} "
          f"({int((df_primary['group']=='control').sum())} control, {int((df_primary['group']=='patient').sum())} patient)")

    print("\n=== PRIMARY (a): mgcipl, Mann-Whitney U, patients vs controls ===")
    mw_a = mann_whitney_with_medians(df_primary, "mgcipl")
    print_mw_result("mgcipl", mw_a)

    print("\n=== PRIMARY (b): mgcipl-alone logistic regression, repeated CV ===")
    cv_b = mgcipl_cv_auroc(df_primary, n_repeats=args.n_repeats, n_bootstrap=args.n_bootstrap, n_permutations=args.n_permutations)
    print_cv_result(cv_b)

    print("\n=== PRIMARY (c): mgcipl confounding check ===")
    conf_c = mgcipl_confounder_check(df_primary)
    print_confounder_result(conf_c)

    print(f"\n=== SECONDARY (Holm-corrected together, n={len(SECONDARY_COLS)}): "
          f"mrnfl, prnfl_mean, vd_etdrs_inner_ring, patients vs controls ===")
    secondary_results = [mann_whitney_with_medians(df_primary, col) for col in SECONDARY_COLS]
    raw_pvals = [r["p_value"] for r in secondary_results]
    holm_pvals = adjust_pvalues(raw_pvals, "holm")
    for r, p_holm in zip(secondary_results, holm_pvals):
        print_mw_result(r["value_col"], r)
        print(f"  Holm-adjusted p (family of {len(SECONDARY_COLS)}): {p_holm:.4f}")

    print("\n=== SENSITIVITY: diagnosis==2 (schizophrenia) only vs diagnosis==1 (control) ===")
    df_sens = df[df["diagnosis"].isin([1, 2])].copy()
    df_sens["group"] = df_sens["diagnosis"].map({1: "control", 2: "patient"})
    df_sens["group_binary"] = df_sens["group"].map({"control": 0, "patient": 1})
    print(f"n_total={len(df_sens)} ({int((df_sens['group']=='control').sum())} control, "
          f"{int((df_sens['group']=='patient').sum())} schizophrenia-only patient)")

    print("\n-- SENSITIVITY (a): mgcipl, Mann-Whitney U --")
    mw_sens = mann_whitney_with_medians(df_sens, "mgcipl")
    print_mw_result("mgcipl", mw_sens)

    print("\n-- SENSITIVITY (c): mgcipl confounding check --")
    conf_sens = mgcipl_confounder_check(df_sens)
    print_confounder_result(conf_sens)

    print("\n=== EXPLORATORY: Spearman correlation, mgcipl vs illness_duration, patients only ===")
    df_patients = df_primary[df_primary["group"] == "patient"]
    n_total_patients = len(df_patients)
    sub = df_patients[["mgcipl", "illness_duration"]].dropna()
    n_missing = n_total_patients - len(sub)
    rho, p_spearman = stats.spearmanr(sub["mgcipl"], sub["illness_duration"])
    print(f"n_total(patients)={n_total_patients}, n_missing={n_missing}, n_used={len(sub)}")
    print(f"Spearman rho = {rho:.3f}, p = {p_spearman:.4f}")

    print("\n=== EXPLORATORY follow-up: partial Spearman (mgcipl, illness_duration | age), patients only ===")
    partial_result = partial_spearman_mgcipl_illness_duration(df_patients)
    print_partial_spearman_result(partial_result)

    print("\n=== EXPLORATORY follow-up: OLS, mgcipl ~ illness_duration + age + sex, patients only ===")
    ols_result = ols_mgcipl_on_illness_duration_age_sex(df_patients)
    print_ols_result(ols_result)


if __name__ == "__main__":
    main()
