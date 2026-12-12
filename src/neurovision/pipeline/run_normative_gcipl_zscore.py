"""
Pre-specified normative GC-IPL z-score analysis, on two datasets
separately (never pooled -- different devices and segmentation software;
see pipeline/run_cross_disease_gcipl_summary.py's caption for why):

  - Kraemer et al. 2024 source-data file: the SAME baseline +
    ON-history-excluded + eye-averaged participant cohort as
    run_ms_oct_large_gcipl_analysis.py, GCIPL_new, 98 control vs 372 MS.
  - Boudriot et al. 2022: the SAME participant-level eye-averaged cohort
    as run_schizophrenia_oct_mgcipl_analysis.py, mgcipl, controls vs
    schizophrenia+schizoaffective combined (diagnosis 4 excluded).

METHOD (fixed before looking at any result):
  Patient-grouped, label-stratified 5-fold CV, repeated 20x with fold
  seeds 0..19 (stats/hardening.seeded_group_splits, base_seed=0). Within
  each training fold, a linear model of GC-IPL on age + sex (+ center for
  Kraemer, dummy-coded) is fit to the TRAINING-FOLD CONTROLS ONLY, and
  each held-out person -- control or disease -- gets
      z = (observed - predicted) / residual SD of the training controls
  (stats/normative.py, which documents why both the fit and the SD are
  control-only). Each person is held out exactly once per repeat, so each
  person ends with 20 genuinely out-of-fold z values; the headline
  metrics use their mean, and the across-repeat spread is reported
  alongside so fold-assignment variability is visible rather than hidden.

REPORTED, pooled over held-out predictions:
  - AUROC of -z (higher = thinner than predicted = more disease-like) for
    disease vs control, patient-level bootstrap 95% CI (1000 resamples).
  - Sensitivity at the z cutoff that gives 95% specificity in THIS
    cohort's held-out controls, with bootstrap CI (the cutoff is
    re-derived inside each bootstrap resample -- see
    stats/normative.sensitivity_at_empirical_specificity_metric).
  - Sensitivity at the fixed normative cutoff z < -1.645, with bootstrap
    CI, plus the specificity that cutoff actually achieves (if the
    normative model is calibrated on held-out controls, that specificity
    lands near 95% and the two cutoffs agree; the gap, where there is
    one, is the finding).
  - The same four numbers for Kraemer RRMS, PPMS and SPMS vs control
    separately. The normative model is control-only, so the z-scores are
    identical across these subsets -- only which disease rows are scored
    changes, which is what makes the subtypes comparable to each other.
  - AUROC of -z vs AUROC of raw GC-IPL on the same held-out people, with
    a PAIRED bootstrap CI on the difference (stats/bootstrap.
    bootstrap_metric_difference), since the two scores are computed on
    the same patients and an unpaired comparison would overstate the
    uncertainty of their difference.

Nothing else is computed here.

Usage:
    python -m neurovision.pipeline.run_normative_gcipl_zscore
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.config import MS_OCT_LARGE_RAW_DIR, SCHIZOPHRENIA_OCT_RAW_DIR
from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    CENTER_COLUMN,
    CONTROL_DIAGNOSIS_CODE,
    DIAGNOSIS_COLUMN,
    GCIPL_COLUMN,
    PATIENT_ID_COLUMN,
    SEX_COLUMN,
    apply_on_history_eye_exclusion,
    assign_ms_vs_control_group,
    average_eyes_to_participant,
    load_main_data,
    select_baseline_included_rows,
)
from neurovision.data.schizophrenia_oct_reader import (
    assign_combined_group,
    load_raw,
    to_participant_level_eye_averaged,
)
from neurovision.evaluation.metrics import auroc
from neurovision.stats.bootstrap import bootstrap_ci, bootstrap_metric_difference
from neurovision.stats.hardening import seeded_group_splits
from neurovision.stats.normative import (
    NORMATIVE_Z_CUTOFF,
    cutoff_at_specificity,
    repeated_normative_zscore_cv,
    sensitivity_at_cutoff,
    sensitivity_at_empirical_specificity_metric,
    sensitivity_at_fixed_cutoff_metric,
    specificity_at_cutoff,
    specificity_at_fixed_cutoff_metric,
)

DEFAULT_KRAEMER_XLSX = MS_OCT_LARGE_RAW_DIR / "source_data" / "NCOMMS-22-06020F_SourceData.xlsx"
DEFAULT_BOUDRIOT_CSV = SCHIZOPHRENIA_OCT_RAW_DIR / "data.csv"

KRAEMER_SUBTYPE_CODES = {"RRMS": 1, "PPMS": 2, "SPMS": 3}
N_REPEATS = 20
BASE_SEED = 0
N_BOOTSTRAP = 1000
TARGET_SPECIFICITY = 0.95


def build_kraemer_cohort(reference_xlsx: Path) -> tuple[pd.DataFrame, list[str]]:
    """Same baseline / ON-exclusion / eye-averaging pipeline as
    run_ms_oct_large_gcipl_analysis.py, plus dummy-coded center."""
    df = load_main_data(reference_xlsx)
    baseline = select_baseline_included_rows(df)
    kept, excl = apply_on_history_eye_exclusion(baseline)
    participant = average_eyes_to_participant(kept)
    print(f"  Baseline (OCT_included==1, lowest Sequenz): {len(baseline)} eye-rows, "
          f"{baseline[PATIENT_ID_COLUMN].nunique()} patients.")
    print(f"  ON-history eye exclusion: {excl['n_eyes_excluded']}/{excl['n_eyes_total']} eyes excluded; "
          f"{excl['n_patients_fully_excluded']} patient(s) fully excluded -> {excl['n_patients_after']} patients.")

    participant["group"] = assign_ms_vs_control_group(participant[DIAGNOSIS_COLUMN])
    participant["label"] = participant["group"].map({"control": 0, "MS": 1})

    center_dummies = pd.get_dummies(participant[CENTER_COLUMN], prefix="center", drop_first=True).astype(float)
    participant = pd.concat([participant.reset_index(drop=True), center_dummies.reset_index(drop=True)], axis=1)
    covariates = [AGE_COLUMN, SEX_COLUMN] + list(center_dummies.columns)
    return participant, covariates


def build_boudriot_cohort(csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Same participant-level eye-averaged cohort as
    run_schizophrenia_oct_mgcipl_analysis.py's primary analysis."""
    raw = load_raw(csv_path)
    participant = to_participant_level_eye_averaged(raw)
    participant["group"] = assign_combined_group(participant["diagnosis"])
    n_excluded = int(participant["group"].isna().sum())
    participant = participant[participant["group"].notna()].reset_index(drop=True)
    participant["label"] = participant["group"].map({"control": 0, "patient": 1})
    participant["is_female"] = (participant["sex"] == "f").astype(float)
    print(f"  Participant-level cohort: {len(participant)} "
          f"(excluded {n_excluded} diagnosis=4 brief-psychotic participant(s), per the primary analysis).")
    return participant, ["age", "is_female"]


def complete_cases(df: pd.DataFrame, value_col: str, covariates: list[str]) -> pd.DataFrame:
    needed = [value_col, "label"] + covariates
    sub = df.dropna(subset=needed).reset_index(drop=True)
    n_dropped = len(df) - len(sub)
    if n_dropped:
        missing_cols = [c for c in needed if df[c].isna().any()]
        print(f"  Dropped {n_dropped} participant(s) missing {missing_cols} (complete-case).")
    return sub


def evaluate(labels: np.ndarray, z: np.ndarray, patient_ids: np.ndarray, label_for_print: str) -> dict:
    """AUROC of -z plus the two sensitivity operating points, each with a
    patient-level bootstrap 95% CI."""
    n_disease, n_control = int((labels == 1).sum()), int((labels == 0).sum())

    auroc_ci = bootstrap_ci(
        lambda y, s: auroc(y, -s), labels, z, n_bootstrap=N_BOOTSTRAP, patient_ids=patient_ids, seed=BASE_SEED,
    )
    emp_cutoff = cutoff_at_specificity(z[labels == 0], TARGET_SPECIFICITY)
    sens_emp_ci = bootstrap_ci(
        sensitivity_at_empirical_specificity_metric(TARGET_SPECIFICITY),
        labels, z, n_bootstrap=N_BOOTSTRAP, patient_ids=patient_ids, seed=BASE_SEED,
    )
    sens_fixed_ci = bootstrap_ci(
        sensitivity_at_fixed_cutoff_metric(NORMATIVE_Z_CUTOFF),
        labels, z, n_bootstrap=N_BOOTSTRAP, patient_ids=patient_ids, seed=BASE_SEED,
    )
    spec_fixed_ci = bootstrap_ci(
        specificity_at_fixed_cutoff_metric(NORMATIVE_Z_CUTOFF),
        labels, z, n_bootstrap=N_BOOTSTRAP, patient_ids=patient_ids, seed=BASE_SEED,
    )

    result = {
        "analysis": label_for_print,
        "n_disease": n_disease,
        "n_control": n_control,
        "auroc_neg_z": auroc_ci["point_estimate"],
        "auroc_ci_low": auroc_ci["ci_low"],
        "auroc_ci_high": auroc_ci["ci_high"],
        "empirical_cutoff_95spec": emp_cutoff,
        "sens_at_95spec": sensitivity_at_cutoff(labels, z, emp_cutoff),
        "sens_at_95spec_ci_low": sens_emp_ci["ci_low"],
        "sens_at_95spec_ci_high": sens_emp_ci["ci_high"],
        "sens_at_z_lt_1645": sensitivity_at_cutoff(labels, z, NORMATIVE_Z_CUTOFF),
        "sens_at_z_lt_1645_ci_low": sens_fixed_ci["ci_low"],
        "sens_at_z_lt_1645_ci_high": sens_fixed_ci["ci_high"],
        "spec_at_z_lt_1645": specificity_at_cutoff(labels, z, NORMATIVE_Z_CUTOFF),
        "spec_at_z_lt_1645_ci_low": spec_fixed_ci["ci_low"],
        "spec_at_z_lt_1645_ci_high": spec_fixed_ci["ci_high"],
    }

    print(f"\n-- {label_for_print} (n={n_disease} disease vs {n_control} control) --")
    print(f"  AUROC of -z:                        {result['auroc_neg_z']:.3f} "
          f"[{result['auroc_ci_low']:.3f}, {result['auroc_ci_high']:.3f}]")
    print(f"  Empirical z cutoff @95% specificity: {emp_cutoff:+.3f}")
    print(f"  Sensitivity @95% specificity:       {result['sens_at_95spec']:.3f} "
          f"[{result['sens_at_95spec_ci_low']:.3f}, {result['sens_at_95spec_ci_high']:.3f}]")
    print(f"  Sensitivity @ z < -1.645:           {result['sens_at_z_lt_1645']:.3f} "
          f"[{result['sens_at_z_lt_1645_ci_low']:.3f}, {result['sens_at_z_lt_1645_ci_high']:.3f}]")
    print(f"  Specificity @ z < -1.645:           {result['spec_at_z_lt_1645']:.3f} "
          f"[{result['spec_at_z_lt_1645_ci_low']:.3f}, {result['spec_at_z_lt_1645_ci_high']:.3f}]")
    return result


def run_dataset(
    name: str,
    cohort: pd.DataFrame,
    value_col: str,
    covariates: list[str],
    patient_id_col: str,
    subtype_codes: dict[str, int] | None = None,
) -> list[dict]:
    print(f"\n{'=' * 78}\n{name}\n{'=' * 78}")
    cohort = complete_cases(cohort, value_col, covariates)
    labels = cohort["label"].to_numpy(dtype=int)
    patient_ids = cohort[patient_id_col].to_numpy()
    print(f"  Analysis cohort: n={len(cohort)} ({int((labels == 1).sum())} disease, {int((labels == 0).sum())} control)")
    print(f"  Normative model: {value_col} ~ {' + '.join(covariates)}, fit on training-fold CONTROLS only.")
    print(f"  CV: patient-grouped stratified 5-fold, {N_REPEATS} repeats, fold seeds "
          f"{BASE_SEED}..{BASE_SEED + N_REPEATS - 1}.")

    repeated = repeated_normative_zscore_cv(
        cohort, value_col, covariates, "label",
        split_fn=lambda seed: seeded_group_splits(labels, patient_ids, seed=seed),
        n_repeats=N_REPEATS, base_seed=BASE_SEED,
    )
    z = repeated["z_mean"]
    assert not np.isnan(z).any(), "some participant never appeared in a held-out fold"

    per_repeat_auroc = np.array([auroc(labels, -zr) for zr in repeated["z_per_repeat"]])
    print(f"  Across-repeat pooled AUROC of -z: mean={per_repeat_auroc.mean():.3f}, "
          f"sd={per_repeat_auroc.std(ddof=1):.3f}, range=[{per_repeat_auroc.min():.3f}, {per_repeat_auroc.max():.3f}] "
          f"(headline below uses the per-person mean z across the {N_REPEATS} repeats)")
    control_z = z[labels == 0]
    print(f"  Held-out control z: mean={control_z.mean():+.3f}, sd={control_z.std(ddof=1):.3f} "
          f"(a calibrated normative model gives controls mean~0, sd~1)")

    results = [evaluate(labels, z, patient_ids, f"{name} -- all disease vs control")]

    if subtype_codes:
        for subtype, code in subtype_codes.items():
            mask = cohort[DIAGNOSIS_COLUMN].isin([code, CONTROL_DIAGNOSIS_CODE]).to_numpy()
            sub_labels = (cohort.loc[mask, DIAGNOSIS_COLUMN] == code).to_numpy(dtype=int)
            results.append(evaluate(sub_labels, z[mask], patient_ids[mask], f"{name} -- {subtype} vs control"))

    print(f"\n-- {name}: normative z vs raw {value_col}, same held-out people --")
    raw = cohort[value_col].to_numpy(dtype=float)
    auroc_raw = bootstrap_ci(
        lambda y, s: auroc(y, -s), labels, raw, n_bootstrap=N_BOOTSTRAP, patient_ids=patient_ids, seed=BASE_SEED,
    )
    diff = bootstrap_metric_difference(
        auroc, labels, -z, -raw, n_bootstrap=N_BOOTSTRAP, patient_ids=patient_ids, seed=BASE_SEED,
    )
    print(f"  AUROC of -z:              {results[0]['auroc_neg_z']:.3f} "
          f"[{results[0]['auroc_ci_low']:.3f}, {results[0]['auroc_ci_high']:.3f}]")
    print(f"  AUROC of raw {value_col}: {auroc_raw['point_estimate']:.3f} "
          f"[{auroc_raw['ci_low']:.3f}, {auroc_raw['ci_high']:.3f}]")
    print(f"  Paired difference (z - raw): {diff['point_diff']:+.3f} "
          f"[{diff['ci_low']:+.3f}, {diff['ci_high']:+.3f}], excludes 0: {diff['excludes_zero']}")
    print("  (Raw GC-IPL needs no training, so its held-out score is just the observed value and is "
          "fold-invariant; it is scored on the identical people for a like-for-like comparison.)")

    results[0].update({
        "auroc_raw": auroc_raw["point_estimate"],
        "auroc_raw_ci_low": auroc_raw["ci_low"],
        "auroc_raw_ci_high": auroc_raw["ci_high"],
        "auroc_diff_z_minus_raw": diff["point_diff"],
        "auroc_diff_ci_low": diff["ci_low"],
        "auroc_diff_ci_high": diff["ci_high"],
    })
    return results


def main():
    parser = argparse.ArgumentParser(description="Pre-specified normative GC-IPL z-score analysis (Kraemer + Boudriot).")
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    args = parser.parse_args()

    print("[run_normative_gcipl_zscore] Pre-specified normative z-score analysis; "
          f"{N_REPEATS} repeats, base seed {BASE_SEED}, {N_BOOTSTRAP} bootstrap resamples.")

    print("\nLoading Kraemer cohort...")
    kraemer, kraemer_covs = build_kraemer_cohort(args.kraemer_xlsx)
    kraemer_results = run_dataset(
        "Kraemer 2024 (GCIPL_new)", kraemer, GCIPL_COLUMN, kraemer_covs, PATIENT_ID_COLUMN,
        subtype_codes=KRAEMER_SUBTYPE_CODES,
    )

    print("\n\nLoading Boudriot cohort...")
    boudriot, boudriot_covs = build_boudriot_cohort(args.boudriot_csv)
    boudriot_results = run_dataset("Boudriot 2022 (mgcipl)", boudriot, "mgcipl", boudriot_covs, "id")

    summary = pd.DataFrame(kraemer_results + boudriot_results)
    print(f"\n\n{'=' * 78}\nSUMMARY (all numbers pooled over held-out predictions)\n{'=' * 78}")
    pd.set_option("display.width", 200)
    print(summary[[
        "analysis", "n_disease", "n_control", "auroc_neg_z", "auroc_ci_low", "auroc_ci_high",
        "sens_at_95spec", "sens_at_95spec_ci_low", "sens_at_95spec_ci_high",
        "sens_at_z_lt_1645", "sens_at_z_lt_1645_ci_low", "sens_at_z_lt_1645_ci_high",
        "spec_at_z_lt_1645",
    ]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
