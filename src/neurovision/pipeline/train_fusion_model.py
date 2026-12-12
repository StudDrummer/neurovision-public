"""
Run Model 4/5 (multimodal fusion) end-to-end.

Usage:
    python -m neurovision.pipeline.train_fusion_model
    python -m neurovision.pipeline.train_fusion_model \
        --real --adnimerge /path/to/ADNIMERGE.csv --mri-dir /path/to/adni_mri_raw_dir

With no --real flag, this runs on SYNTHETIC LINKED DATA. There is no
currently-accessible dataset that links a RETINAL image to a longitudinal
AD outcome for the same patient (see models/fusion.py docstring and the
Dataset Feasibility Report) — the synthetic path exists to integration-test
the architecture and training loop end-to-end for that eventual retina
use case.

--real fuses a DIFFERENT, already-real pairing instead: real ADNI MRI
volumes (adni_mri_reader.py) with real ADNI clinical/survival data
(adni_loader.py), joined on patient_id/RID. This is a genuine real result
for MRI+clinical fusion — but it is NOT evidence for the retinal-fusion
use case above; ADNI does not distribute retinal imaging.

CORRECTION (2026-08-03): an earlier version of this file (a) scored a
single small holdout via train_test_split_by_patient instead of pooling
out-of-fold predictions across group_kfold_by_patient folds (the
convention already used by train_retina_model.py /
run_classical_vs_expert_validation.py / run_explainability.py /
run_real_data_permutation_test.py), and (b) compared against a hardcoded
CLINICAL_BASELINE_COX_C_INDEX = 0.731 that was never verified to come
from the same patients/split as the fusion result it was judged against.
Both are fixed below: the --real path now runs group_kfold_by_patient,
pools out-of-fold predictions, and fits the Cox baseline fresh on the
exact same folds/patients as the fusion model in the same run.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from neurovision.config import CLINICAL_COVARIATES, SplitConfig
from neurovision.data.adni_loader import build_conversion_outcome, load_adnimerge
from neurovision.data.adni_mri_reader import build_real_adni_mri_cohort
from neurovision.data.preprocessing import fit_clinical_scaler, apply_clinical_scaler
from neurovision.data.splits import group_kfold_by_patient, train_test_split_by_patient
from neurovision.data.synthetic import synthetic_linked_multimodal_cohort
from neurovision.evaluation.metrics import auroc, c_index
from neurovision.models.clinical_baseline import fit_cox_baseline
from neurovision.models.fusion import train_fusion_model

FUSION_IMAGE_SIZE = 64

# n=13-17 real patients is far too small for the default N_CV_FOLDS=5
# (config.py) — that would leave only ~2-3 patients per test fold, too few
# even for the pooled metric below to mean much, and much more likely to
# produce single-class test folds. 4 folds -> ~4-5 patients/fold test; the
# least-bad choice in the 3-4 range this size of cohort calls for.
REAL_N_FOLDS = 4


def _select_real_covariates(clinical_df: pd.DataFrame, requested: list[str]) -> list[str]:
    """For the small real cohort, use only covariates with ZERO missingness
    across every patient build_real_adni_mri_cohort returned — rather than
    the usual _complete_cases drop-the-PATIENT behavior (clinical_baseline.py),
    which on a cohort this small can throw away a whole patient over a
    single missing covariate. Prints exactly which patients a
    drop-the-patient approach would have cost, and which covariate(s) each
    was missing, so the tradeoff (fewer covariates, more patients) is
    visible rather than some patients silently disappearing."""
    available = [c for c in requested if c in clinical_df.columns]
    na_counts = clinical_df[available].isna().sum()

    incomplete_mask = clinical_df[available].isna().any(axis=1)
    would_drop = clinical_df.loc[incomplete_mask]
    if len(would_drop):
        print(
            f"\n[train_fusion_model] Under the full {len(available)}-covariate set, a "
            f"complete-case filter would drop {len(would_drop)} patient(s):",
            file=sys.stderr,
        )
        for _, row in would_drop.iterrows():
            missing = [c for c in available if pd.isna(row[c])]
            print(f"  patient_id={row['patient_id']}: missing -> {missing}", file=sys.stderr)

    zero_missing = [c for c in available if na_counts[c] == 0]
    dropped_covariates = [c for c in available if na_counts[c] > 0]
    if dropped_covariates:
        print(
            f"[train_fusion_model] Dropping covariate(s) {dropped_covariates} for THIS "
            f"real run instead (each was missing for exactly the same patient(s) listed "
            f"above) -> {len(zero_missing)} covariates, all {len(clinical_df)} patients "
            f"retained.",
            file=sys.stderr,
        )

    still_incomplete = clinical_df[zero_missing].isna().any(axis=1).sum()
    assert still_incomplete == 0, (
        f"{still_incomplete} patient(s) still have a NaN in the zero-missingness covariate "
        f"set — _select_real_covariates's own invariant is broken, do not proceed."
    )
    return zero_missing


def _load_real_cohort(adnimerge_path: str, mri_dir: str, covariate_mode: str = "reduced"):
    """Real MRI (adni_mri_reader) + real clinical/survival (adni_loader),
    joined on patient_id, in the same row order for both.

    covariate_mode:
      "reduced" (default): drop whichever covariate(s) have any
        missingness instead of dropping the patient — see
        _select_real_covariates. Recovers every MRI+ADNIMERGE-matched
        patient (n=17 in this cohort) at the cost of dropping
        hippocampus/entorhinal/fusiform/mid_temp specifically (the ones
        that happen to have missingness here).
      "full": use every requested covariate and apply the standard
        complete-case PATIENT-level drop instead (clinical_baseline.py's
        usual behavior) — fewer patients (n=13 in this cohort), more
        covariates.
    """
    images, labels, manifest = build_real_adni_mri_cohort(
        mri_dir, adnimerge_path, image_size=FUSION_IMAGE_SIZE
    )
    # build_real_adni_mri_cohort returns 3 slices/patient (axial, sagittal,
    # coronal — the (N, 3, H, W) contract shared with oct_reader's 2D-slice
    # pipeline), but FusionModel/ImageEncoder is a single-image-per-patient
    # architecture (see fusion.py: "swap the loader ... nothing in this file
    # changes"). Take the central axial slice as that one representative
    # image per patient, matching the (N, H, W) shape the synthetic loader
    # already produces, rather than changing the model to fit the data.
    images = images[:, 0]

    raw = load_adnimerge(adnimerge_path)
    outcome_df = build_conversion_outcome(raw).set_index("patient_id")
    clinical_df = outcome_df.loc[manifest["patient_id"].values].reset_index()

    # Real ADNIMERGE alone doesn't carry diabetes/hypertension/cardiovascular_
    # history/smoking/bmi (those need MEDHIST/VITALS — see adni_loader.py);
    # skip them the same "loud, not silent" way clinical_baseline.py does.
    requested = [c for c in CLINICAL_COVARIATES if c in clinical_df.columns]
    missing_entirely = sorted(set(CLINICAL_COVARIATES) - set(requested))
    if missing_entirely:
        print(
            f"[train_fusion_model] Skipping covariates unavailable without a "
            f"MEDHIST/VITALS merge: {missing_entirely}",
            file=sys.stderr,
        )

    if covariate_mode == "reduced":
        covariates = _select_real_covariates(clinical_df, requested)
    elif covariate_mode == "full":
        covariates = requested
        complete = clinical_df[covariates].notna().all(axis=1)
        n_dropped = int((~complete).sum())
        if n_dropped:
            dropped_patients = clinical_df.loc[~complete]
            print(
                f"\n[train_fusion_model] covariate_mode='full': dropping {n_dropped} "
                f"patient(s) via the standard complete-case filter (all "
                f"{len(covariates)} covariates required):",
                file=sys.stderr,
            )
            for _, row in dropped_patients.iterrows():
                missing = [c for c in covariates if pd.isna(row[c])]
                print(f"  patient_id={row['patient_id']}: missing -> {missing}", file=sys.stderr)
        clinical_df = clinical_df.loc[complete].reset_index(drop=True)
        images = images[complete.values]
        labels = labels[complete.values]
    else:
        raise ValueError(f"Unknown covariate_mode {covariate_mode!r}, expected 'reduced' or 'full'.")

    return clinical_df, images, labels, covariates


def _run_real_kfold(clinical_df: pd.DataFrame, images: np.ndarray, covariates: list[str],
                     labels: np.ndarray, n_folds: int, verbose: bool = True) -> dict:
    """Pool out-of-fold fusion-model AND clinical-only-Cox-baseline
    predictions across the exact same group_kfold_by_patient folds, on the
    exact same patients, in the same run — so the final comparison is
    genuinely apples-to-apples. A single small holdout (the old
    train_test_split_by_patient behavior) is replaced entirely: every
    patient is scored exactly once, as a held-out test case in exactly one
    fold, and the final AUROC/C-index are computed ONCE over all pooled
    out-of-fold predictions (not averaged per-fold, which would be
    undefined for any fold whose test set has only one class present).

    verbose=False suppresses the per-fold prints (used by the permutation
    test in run_fusion_permutation_test.py, which calls this dozens of
    times and would otherwise flood the output) but the returned dict
    still reports any_single_class_fold either way, so callers can track
    it without the prints."""
    patient_ids = clinical_df["patient_id"].values
    labels = labels.astype(np.float32)
    durations = clinical_df["time_to_event_years"].values

    n_patients = len(clinical_df)
    oof_fusion_risk = np.full(n_patients, np.nan)
    oof_cox_risk = np.full(n_patients, np.nan)
    covered = np.zeros(n_patients, dtype=bool)
    any_single_class_fold = False

    folds = list(group_kfold_by_patient(patient_ids, labels, SplitConfig(n_folds=n_folds)))
    actual_n_folds = len(folds)
    if verbose:
        print(
            f"\n[train_fusion_model] REAL k-fold evaluation: requested {n_folds} folds, "
            f"group_kfold_by_patient produced {actual_n_folds} (capped at n_unique_patients "
            f"if smaller — see data/splits.py)."
        )

    for fold_i, (train_idx, test_idx) in enumerate(folds):
        train_labels, test_labels = labels[train_idx], labels[test_idx]
        train_counts = np.bincount(train_labels.astype(int), minlength=2)
        test_counts = np.bincount(test_labels.astype(int), minlength=2)
        fold_is_single_class = test_counts[0] == 0 or test_counts[1] == 0
        any_single_class_fold = any_single_class_fold or fold_is_single_class
        if verbose:
            print(
                f"  Fold {fold_i}: train n={len(train_idx)} (neg={train_counts[0]}, "
                f"pos={train_counts[1]}) | test n={len(test_idx)} (neg={test_counts[0]}, "
                f"pos={test_counts[1]}) | test patient_ids={sorted(patient_ids[test_idx].tolist())}"
            )
            if fold_is_single_class:
                print(
                    f"    *** FLAG: fold {fold_i}'s test set has only ONE class present "
                    f"(neg={test_counts[0]}, pos={test_counts[1]}). Its out-of-fold predictions "
                    f"still feed into the pooled metric below (computed once over ALL patients, "
                    f"not averaged per-fold), but a metric computed on this fold ALONE would be "
                    f"undefined/meaningless — which is exactly why we don't compute one."
                )

        train_df = clinical_df.iloc[train_idx].reset_index(drop=True)
        test_df = clinical_df.iloc[test_idx].reset_index(drop=True)

        scaler = fit_clinical_scaler(train_df, covariates)
        clin_train = apply_clinical_scaler(train_df, covariates, scaler).astype(np.float32)
        clin_test = apply_clinical_scaler(test_df, covariates, scaler).astype(np.float32)

        fusion_result = train_fusion_model(
            images=images[train_idx], clinical=clin_train, labels=train_labels,
            image_size=FUSION_IMAGE_SIZE, epochs=15, fusion_mode="concat",
        )
        fusion_risk = fusion_result.predict_risk(images[test_idx], clin_test)

        cox_baseline = fit_cox_baseline(train_df, covariates=covariates, context=f"fold {fold_i}")
        cox_risk = cox_baseline.predict_risk(test_df)

        oof_fusion_risk[test_idx] = fusion_risk
        oof_cox_risk[test_idx] = cox_risk
        covered[test_idx] = True

    assert covered.all(), (
        "group_kfold_by_patient left some patients uncovered by any test fold — "
        "the pooled metrics below would be silently computed over a subset."
    )

    return {
        "n_patients": n_patients,
        "n_folds": actual_n_folds,
        "any_single_class_fold": any_single_class_fold,
        "fusion_auroc": auroc(labels, oof_fusion_risk),
        "fusion_cindex": c_index(durations, labels, oof_fusion_risk),
        "cox_auroc": auroc(labels, oof_cox_risk),
        "cox_cindex": c_index(durations, labels, oof_cox_risk),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Model 4/5: multimodal fusion.")
    parser.add_argument(
        "--real", action="store_true",
        help="Use real ADNI MRI + clinical data instead of synthetic linked data.",
    )
    parser.add_argument("--adnimerge", type=str, default=None, help="Path to real ADNIMERGE.csv (required with --real)")
    parser.add_argument("--mri-dir", type=str, default=None, help="Path to real ADNI MRI raw_dir (required with --real)")
    args = parser.parse_args()

    if args.real:
        if not args.adnimerge or not args.mri_dir:
            parser.error("--real requires both --adnimerge and --mri-dir")
        print(
            f"[train_fusion_model] Running on REAL ADNI data: "
            f"clinical={args.adnimerge}, MRI={args.mri_dir}",
            file=sys.stderr,
        )
        clinical_df, images, labels, covariates = _load_real_cohort(args.adnimerge, args.mri_dir)
        results = _run_real_kfold(clinical_df, images, covariates, labels, n_folds=REAL_N_FOLDS)

        print(
            f"\n--- Model 4/5: Multimodal Fusion (REAL ADNI: MRI + clinical fusion, "
            f"pooled out-of-fold over {results['n_folds']} folds) ---"
        )
        print(f"n = {results['n_patients']} real patients, {len(covariates)} covariates: {covariates}")
        print(f"Pooled out-of-fold fusion AUROC:               {results['fusion_auroc']:.3f}")
        print(f"Pooled out-of-fold fusion C-index:             {results['fusion_cindex']:.3f}")
        print(f"Pooled out-of-fold clinical-only Cox AUROC:    {results['cox_auroc']:.3f}")
        print(f"Pooled out-of-fold clinical-only Cox C-index:  {results['cox_cindex']:.3f}")
        print(
            f"\n*** REAL RESULT (not an engineering test), both numbers from the exact same "
            f"{results['n_patients']} patients and the exact same {results['n_folds']} "
            f"group_kfold_by_patient folds: fusion C-index {results['fusion_cindex']:.3f} vs. "
            f"clinical-only Cox baseline C-index {results['cox_cindex']:.3f} ***"
        )
        print(
            f"\n*** SAMPLE SIZE CAVEAT: n={results['n_patients']} is illustrative/exploratory "
            f"only — NOT a statistically meaningful test of fusion vs. clinical-only, "
            f"regardless of which number comes out larger. Do not report this as a "
            f"scientific result. ***"
        )
        return

    print(
        "[train_fusion_model] Running on SYNTHETIC LINKED DATA. This model has no "
        "real dataset to train on yet — see docstring. Results below are an "
        "ENGINEERING integration test only, never a scientific result.",
        file=sys.stderr,
    )
    clinical_df, images = synthetic_linked_multimodal_cohort(n_patients=200, image_size=FUSION_IMAGE_SIZE)
    clinical_df = clinical_df.reset_index(drop=True)
    labels = clinical_df["converted_to_ad"].values.astype(np.float32)
    covariates = CLINICAL_COVARIATES

    train_idx, test_idx = train_test_split_by_patient(
        patient_ids=clinical_df["patient_id"].values, labels=labels
    )

    scaler = fit_clinical_scaler(clinical_df.iloc[train_idx], covariates)
    clin_train = apply_clinical_scaler(clinical_df.iloc[train_idx], covariates, scaler).astype(np.float32)
    clin_test = apply_clinical_scaler(clinical_df.iloc[test_idx], covariates, scaler).astype(np.float32)

    result = train_fusion_model(
        images=images[train_idx],
        clinical=clin_train,
        labels=labels[train_idx],
        image_size=FUSION_IMAGE_SIZE,
        epochs=15,
        fusion_mode="concat",
    )
    risk_test = result.predict_risk(images[test_idx], clin_test)

    auroc_test = auroc(labels[test_idx], risk_test)
    cindex_test = c_index(clinical_df.iloc[test_idx]["time_to_event_years"], labels[test_idx], risk_test)

    print("\n--- Model 4/5: Multimodal Fusion (SYNTHETIC integration test) ---")
    print(f"Train: {len(train_idx)} patients | Test: {len(test_idx)} patients")
    print(f"Test AUROC: {auroc_test:.3f}")
    print(f"Test C-index: {cindex_test:.3f}")
    print("\nArchitecture, training loop, and evaluation all executed successfully end-to-end.")
    print("Next step once real RETINA-linked data (UK Biobank / AlzEye) is available: replace")
    print("`synthetic_linked_multimodal_cohort(...)` above with the real loader — nothing else changes.")


if __name__ == "__main__":
    main()
