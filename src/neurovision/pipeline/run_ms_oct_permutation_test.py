"""
Run Model 2 (retina-only CNN) on the REAL He et al. (2019) MS-OCT dataset:
patient-grouped 5-fold CV, then the label-permutation negative control —
same procedure as pipeline/run_real_data_permutation_test.py (Bissig),
just pointed at data/ms_oct_reader.py instead of data/oct_reader.py.

Usage:
    python -m neurovision.pipeline.run_ms_oct_permutation_test
    python -m neurovision.pipeline.run_ms_oct_permutation_test --n_permutations 10
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from neurovision.config import IMAGE_SIZE, RANDOM_SEED, SplitConfig, get_device
from neurovision.data.ms_oct_reader import build_ms_oct_manifest, build_real_ms_oct_cohort
from neurovision.data.preprocessing import slices_to_2d_dataset
from neurovision.data.splits import group_kfold_by_patient
from neurovision.evaluation.metrics import auroc
from neurovision.models.retina_cnn import train_retina_cnn
from neurovision.pipeline.run_leakage_audit import audit_manifest, print_audit_report


def mean_cv_auroc(
    images_2d: np.ndarray,
    labels_2d: np.ndarray,
    patient_ids_2d: np.ndarray,
    image_size: int,
    device: str = "cpu",
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> tuple[float, list[float]]:
    """One full 5-fold patient-grouped CV pass. Returns (mean_fold_auroc,
    fold_aucs). Folds with a single-class test set are skipped (same rule
    as train_retina_model.py); if every fold is skipped returns (nan, [])."""
    fold_aucs = []
    for fold_i, (train_idx, test_idx) in enumerate(group_kfold_by_patient(patient_ids_2d, labels_2d, SplitConfig())):
        result = train_retina_cnn(
            images_2d[train_idx], labels_2d[train_idx].astype(np.float32),
            image_size=image_size, epochs=15, device=device, seed=seed,
        )
        if len(np.unique(labels_2d[test_idx])) < 2:
            if verbose:
                print(f"  Fold {fold_i}: skipped (test fold has only one class)")
            continue
        preds = result.predict_proba(images_2d[test_idx], device=device)
        fold_auc = auroc(labels_2d[test_idx], preds)
        fold_aucs.append(fold_auc)
        if verbose:
            print(f"  Fold {fold_i}: n_train={len(train_idx)} n_test={len(test_idx)} AUROC={fold_auc:.3f}")
    return (float(np.mean(fold_aucs)) if fold_aucs else float("nan")), fold_aucs


def main():
    parser = argparse.ArgumentParser(description="Real MS-OCT CNN classification + 5-fold CV + permutation test.")
    parser.add_argument("--n_permutations", type=int, default=20)
    parser.add_argument("--device", default=None, help="Force 'cpu' or 'cuda'. Default: auto-detect.")
    args = parser.parse_args()
    device = get_device(args.device)
    print(f"[run_ms_oct_permutation_test] Using device: {device}", file=sys.stderr)

    print("[run_ms_oct_permutation_test] Loading REAL MS-OCT data")
    manifest = build_ms_oct_manifest()
    print("Running leakage audit before touching any model...")
    report = audit_manifest(manifest)
    print_audit_report(report)
    if not report["passed"]:
        print("Leakage audit FAILED - fix the issues above before training. Aborting.", file=sys.stderr)
        sys.exit(1)

    images, labels, kept_manifest = build_real_ms_oct_cohort(image_size=IMAGE_SIZE)
    patient_ids = kept_manifest["patient_id"].values
    images_2d, labels_2d, patient_ids_2d = slices_to_2d_dataset(images, labels, list(patient_ids))
    print(f"Patients: {len(patient_ids)} ({int(labels.sum())} MS / {len(labels) - int(labels.sum())} HC) "
          f"| slice examples: {len(labels_2d)}")

    print(f"\n--- Step 1: real (unshuffled) 5-fold patient-grouped CV ---")
    real_auroc, real_fold_aucs = mean_cv_auroc(images_2d, labels_2d, patient_ids_2d, IMAGE_SIZE, device=device, verbose=True)
    print(f"Real mean CV AUROC: {real_auroc:.3f} (folds: {[f'{a:.3f}' for a in real_fold_aucs]})")

    print(f"\n--- Step 2: {args.n_permutations} permutations (each a full 5-fold retrain) ---")
    rng = np.random.default_rng(RANDOM_SEED)
    unique_patients = np.unique(patient_ids)
    patient_label_map = {pid: labels[list(patient_ids).index(pid)] for pid in unique_patients}

    permuted_aurocs = []
    for i in range(args.n_permutations):
        shuffled_labels_by_patient = dict(
            zip(unique_patients, rng.permutation([patient_label_map[p] for p in unique_patients]))
        )
        shuffled_labels_2d = np.array([shuffled_labels_by_patient[pid] for pid in patient_ids_2d])
        perm_auroc, _ = mean_cv_auroc(images_2d, shuffled_labels_2d, patient_ids_2d, IMAGE_SIZE, device=device)
        if not np.isnan(perm_auroc):
            permuted_aurocs.append(perm_auroc)
        print(f"  Permutation {i}: mean AUROC = {perm_auroc:.3f}", flush=True)

    permuted_aurocs = np.array(permuted_aurocs)
    print(f"\n--- Result ---")
    print(f"Real mean AUROC:      {real_auroc:.3f}")
    print(f"Permuted distribution: mean={permuted_aurocs.mean():.3f}, std={permuted_aurocs.std():.3f}, "
          f"range=[{permuted_aurocs.min():.3f}, {permuted_aurocs.max():.3f}] (n={len(permuted_aurocs)})")

    percentile = float((permuted_aurocs < real_auroc).mean() * 100)
    p_value = float(((permuted_aurocs >= real_auroc).sum() + 1) / (len(permuted_aurocs) + 1))
    print(f"Real result sits at the {percentile:.0f}th percentile of the permuted (null) distribution.")
    print(f"One-sided permutation p-value (P[permuted >= real]): {p_value:.4f}")
    if 10 <= percentile <= 90:
        print("INTERPRETATION: the real result is NOT distinguishable from the permuted null distribution.")
        print("This supports 'no learnable signal detected under this exact setup' as a real, if preliminary, finding.")
    else:
        print("INTERPRETATION: the real result falls outside the typical permuted range.")
        print("This is unexpected given N=35 — treat as preliminary and bring this exact output back to Claude.")


if __name__ == "__main__":
    main()
