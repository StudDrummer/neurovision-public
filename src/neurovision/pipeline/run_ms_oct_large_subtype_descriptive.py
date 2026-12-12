"""
Follow-up to run_ms_oct_large_gcipl_analysis.py, DESCRIPTIVE ONLY (no new
hypothesis tests beyond what that script already ran): for each MS
subtype (RRMS, PPMS, SPMS) vs. control, on the SAME baseline,
optic-neuritis-excluded, eye-averaged participant cohort, report:
  - n per group, median GCIPL_new per group, median Age per group.
  - The Mann-Whitney AUROC (U / (n1*n2) -- confirmed numerically
    identical to sklearn's roc_auc_score(labels, scores) with label=1
    for the subtype group, label=0 for control, scores=GCIPL_new; this
    is exactly evaluation.metrics.auroc(), reused rather than
    reimplemented) with a patient-level bootstrap 95% CI
    (stats.bootstrap.bootstrap_ci, 1000 resamples).
  - The age/sex/center-adjusted odds ratio per SD of GCIPL_new (same
    confounder set and dummy-coded center as the primary (c) analysis in
    run_ms_oct_large_gcipl_analysis.py, restricted to each two-group
    subset in turn), via gcipl_confounder_check (reused, not duplicated).

Cohort construction (select_baseline_included_rows ->
apply_on_history_eye_exclusion -> average_eyes_to_participant) is
identical to and reused from run_ms_oct_large_gcipl_analysis.py -- CHECK
1/2/3 are not re-run here since this is an explicit follow-up to that
already-checked analysis, not a fresh pass over the raw files.

Usage:
    python -m neurovision.pipeline.run_ms_oct_large_subtype_descriptive
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from neurovision.config import MS_OCT_LARGE_RAW_DIR, RANDOM_SEED
from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    DIAGNOSIS_COLUMN,
    GCIPL_COLUMN,
    PATIENT_ID_COLUMN,
    apply_on_history_eye_exclusion,
    assign_ms_vs_control_group,
    average_eyes_to_participant,
    load_main_data,
    select_baseline_included_rows,
)
from neurovision.evaluation.metrics import auroc
from neurovision.pipeline.run_ms_oct_large_gcipl_analysis import SUBTYPE_CODES, gcipl_confounder_check
from neurovision.stats.bootstrap import bootstrap_ci


def build_baseline_on_excluded_cohort(path: Path) -> pd.DataFrame:
    """Identical cohort-construction steps as
    run_ms_oct_large_gcipl_analysis.py's main(), returning the final
    participant-level table with a "group"/"group_binary" column."""
    df = load_main_data(path)
    baseline = select_baseline_included_rows(df)
    kept, _ = apply_on_history_eye_exclusion(baseline)
    participant = average_eyes_to_participant(kept)
    participant["group"] = assign_ms_vs_control_group(participant[DIAGNOSIS_COLUMN])
    return participant


def subtype_vs_control_descriptive(participant: pd.DataFrame, subtype_label: str, subtype_code: int, n_bootstrap: int, seed: int = RANDOM_SEED) -> dict:
    """n, median GCIPL_new, median Age per group, Mann-Whitney AUROC with
    bootstrap 95% CI, and the age/sex/center-adjusted OR per SD of
    GCIPL_new, restricted to {control, this one subtype}."""
    mask = (participant[DIAGNOSIS_COLUMN] == subtype_code) | (participant["group"] == "control")
    sub = participant.loc[mask].copy()
    sub["group_binary"] = (sub[DIAGNOSIS_COLUMN] == subtype_code).astype(int)  # 1=subtype, 0=control

    n_subtype = int((sub["group_binary"] == 1).sum())
    n_control = int((sub["group_binary"] == 0).sum())
    median_gcipl_subtype = float(sub.loc[sub["group_binary"] == 1, GCIPL_COLUMN].median())
    median_gcipl_control = float(sub.loc[sub["group_binary"] == 0, GCIPL_COLUMN].median())
    median_age_subtype = float(sub.loc[sub["group_binary"] == 1, AGE_COLUMN].median())
    median_age_control = float(sub.loc[sub["group_binary"] == 0, AGE_COLUMN].median())

    labels = sub["group_binary"].values
    scores = sub[GCIPL_COLUMN].values
    patient_ids = sub[PATIENT_ID_COLUMN].values
    mw_auroc = auroc(labels, scores)
    ci = bootstrap_ci(auroc, labels, scores, n_bootstrap=n_bootstrap, patient_ids=patient_ids, seed=seed)

    confounder_result = gcipl_confounder_check(sub)

    return {
        "subtype": subtype_label,
        "n_subtype": n_subtype, "n_control": n_control,
        "median_gcipl_subtype": median_gcipl_subtype, "median_gcipl_control": median_gcipl_control,
        "median_age_subtype": median_age_subtype, "median_age_control": median_age_control,
        "mw_auroc": float(mw_auroc), "mw_auroc_ci_low": ci["ci_low"], "mw_auroc_ci_high": ci["ci_high"],
        "mw_auroc_n_bootstrap_valid": ci["n_bootstrap_valid"],
        "or_per_sd": confounder_result["odds_ratio"], "or_ci_low": confounder_result["ci_low"],
        "or_ci_high": confounder_result["ci_high"], "or_p_value": confounder_result["p_value"],
        "or_n": confounder_result["n"],
    }


def print_result(r: dict) -> None:
    print(f"\n--- {r['subtype']} (n={r['n_subtype']}) vs control (n={r['n_control']}) ---")
    print(f"Median GCIPL_new: {r['subtype']}={r['median_gcipl_subtype']:.3f} | control={r['median_gcipl_control']:.3f}")
    print(f"Median Age: {r['subtype']}={r['median_age_subtype']:.1f} | control={r['median_age_control']:.1f}")
    print(f"Mann-Whitney AUROC (U/(n1*n2)): {r['mw_auroc']:.3f}, "
          f"bootstrap 95% CI=[{r['mw_auroc_ci_low']:.3f}, {r['mw_auroc_ci_high']:.3f}] "
          f"({r['mw_auroc_n_bootstrap_valid']} valid resamples)")
    print(f"Age/sex/center-adjusted OR per SD of GCIPL_new (n={r['or_n']}): "
          f"OR={r['or_per_sd']:.3f} [{r['or_ci_low']:.3f}, {r['or_ci_high']:.3f}], p={r['or_p_value']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Descriptive-only MS subtype vs. control follow-up (GCIPL_new).")
    parser.add_argument("--reference-xlsx", type=Path,
                         default=MS_OCT_LARGE_RAW_DIR / "source_data" / "NCOMMS-22-06020F_SourceData.xlsx")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args()

    participant = build_baseline_on_excluded_cohort(args.reference_xlsx)
    print(f"Baseline, optic-neuritis-excluded cohort: n={len(participant)} "
          f"({int((participant['group']=='control').sum())} control, {int((participant['group']=='MS').sum())} MS)")

    for label, code in SUBTYPE_CODES.items():
        result = subtype_vs_control_descriptive(participant, label, code, n_bootstrap=args.n_bootstrap)
        print_result(result)


if __name__ == "__main__":
    main()
