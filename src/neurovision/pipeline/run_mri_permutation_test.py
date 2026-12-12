"""
Run the label-permutation negative control against the REAL ADNI MRI-only
CNN result (train_mri_model.py).

Same convention as run_real_data_permutation_test.py (real Bissig OCT) and
run_fusion_permutation_test.py (real MRI+clinical fusion): shuffle
PATIENT-level converted_to_ad labels, rerun the exact same patient-grouped
CV procedure some number of times, and see where the real (unshuffled)
result falls relative to that null distribution. Only the label assignment
across patients is shuffled; the MRI slices themselves are untouched.

Uses the same per-fold-mean, skip-single-class-fold CV convention as
run_real_data_permutation_test.py's mean_cv_auroc (train_mri_model.py's
run_cnn_cv is the verbose/printing twin of the same logic) — reimplemented
here, not imported, only because mean_cv_auroc pulls in
models.mobilenet_retina's architecture registry, which hard-imports
torchvision; torchvision isn't installed in this environment (the
pre-existing tests/test_mobilenet_retina.py already fails collection for
the same reason), and this script never needs any architecture but the
custom SmallRetinaCNN one anyway. Reuses run_fusion_permutation_test.
_permutation_p_value (the same Davison & Hinkley +1/+1-smoothed one-sided
p-value already used for the fusion result) for the p-value.

Usage:
    python -m neurovision.pipeline.run_mri_permutation_test \
        --adnimerge /path/to/ADNIMERGE.csv --mri-dir /path/to/adni_mri_raw_dir
    python -m neurovision.pipeline.run_mri_permutation_test ... --n_permutations 100
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from neurovision.config import IMAGE_SIZE, RANDOM_SEED, SplitConfig, get_device
from neurovision.data.splits import group_kfold_by_patient
from neurovision.evaluation.metrics import auroc
from neurovision.models.retina_cnn import train_retina_cnn
from neurovision.pipeline.run_fusion_permutation_test import _permutation_p_value
from neurovision.pipeline.train_mri_model import load_real_mri_cohort


def mean_cv_auroc(
    images_2d: np.ndarray,
    labels_2d: np.ndarray,
    patient_ids_2d: np.ndarray,
    image_size: int,
    device: str = "cpu",
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> float:
    """One full patient-grouped-CV pass with SmallRetinaCNN, returning the
    mean fold AUROC — same logic/convention as
    run_real_data_permutation_test.mean_cv_auroc(architecture="custom"),
    reimplemented locally to avoid that module's torchvision-dependent
    import chain (see module docstring). Folds with a single-class test
    set are skipped, same rule as train_mri_model.py's run_cnn_cv; if
    every fold is skipped this returns NaN.

    verbose=True prints each fold's patient count and label balance before
    it's used (same convention as train_fusion_model._run_real_kfold) -
    only pass True for the real/unshuffled call; this runs once per
    permutation (dozens of times) and printing every fold on every one
    would flood the output for no benefit."""
    fold_aucs = []
    for fold_i, (train_idx, test_idx) in enumerate(group_kfold_by_patient(patient_ids_2d, labels_2d, SplitConfig())):
        if verbose:
            train_pids, train_pid_first_idx = np.unique(patient_ids_2d[train_idx], return_index=True)
            test_pids, test_pid_first_idx = np.unique(patient_ids_2d[test_idx], return_index=True)
            train_patient_counts = np.bincount(labels_2d[train_idx][train_pid_first_idx].astype(int), minlength=2)
            test_patient_counts = np.bincount(labels_2d[test_idx][test_pid_first_idx].astype(int), minlength=2)
            print(
                f"  Fold {fold_i}: train n_patients={len(train_pids)} (neg={train_patient_counts[0]}, "
                f"pos={train_patient_counts[1]}) | test n_patients={len(test_pids)} "
                f"(neg={test_patient_counts[0]}, pos={test_patient_counts[1]}) "
                f"| test patient_ids={sorted(test_pids.tolist())}"
            )
        result = train_retina_cnn(
            images_2d[train_idx], labels_2d[train_idx].astype(np.float32),
            epochs=15, device=device, seed=seed,
        )
        if len(np.unique(labels_2d[test_idx])) < 2:
            if verbose:
                print(f"    (fold {fold_i} skipped from mean: test fold has only one class)")
            continue
        preds = result.predict_proba(images_2d[test_idx], device=device)
        fold_aucs.append(auroc(labels_2d[test_idx], preds))
    return float(np.mean(fold_aucs)) if fold_aucs else float("nan")


def main():
    parser = argparse.ArgumentParser(
        description="Label-permutation negative control on the real ADNI MRI-only CNN result."
    )
    parser.add_argument("--adnimerge", required=True)
    parser.add_argument("--mri-dir", required=True)
    parser.add_argument("--n_permutations", type=int, default=50)
    parser.add_argument("--device", default=None, help="Force 'cpu' or 'cuda'. Default: auto-detect.")
    args = parser.parse_args()
    device = get_device(args.device)
    print(f"[mri_permutation_test] Using device: {device}", file=sys.stderr)

    print(
        f"[mri_permutation_test] Loading REAL ADNI MRI data: clinical={args.adnimerge}, "
        f"MRI={args.mri_dir}"
    )
    images_2d, labels_2d, patient_ids_2d, n_patients = load_real_mri_cohort(args.adnimerge, args.mri_dir)
    print(f"n = {n_patients} real patients, {len(images_2d)} slices (3/patient)")

    print("\n--- Step 1: real (unshuffled) result ---")
    real_auroc = mean_cv_auroc(images_2d, labels_2d, patient_ids_2d, IMAGE_SIZE, device=device, verbose=True)
    print(f"Real mean CV AUROC: {real_auroc:.3f}")

    print(
        f"\n--- Step 2: {args.n_permutations} permutations "
        f"(each is a full patient-grouped-CV retrain) ---"
    )
    rng = np.random.default_rng(RANDOM_SEED)
    unique_patients = np.unique(patient_ids_2d)
    # Map each unique patient to their (single, consistent) label for shuffling.
    patient_label_map = {
        pid: labels_2d[list(patient_ids_2d).index(pid)] for pid in unique_patients
    }

    permuted_aurocs = []
    for i in range(args.n_permutations):
        shuffled_labels_by_patient = dict(
            zip(unique_patients, rng.permutation([patient_label_map[p] for p in unique_patients]))
        )
        shuffled_labels_2d = np.array([shuffled_labels_by_patient[pid] for pid in patient_ids_2d])
        perm_auroc = mean_cv_auroc(images_2d, shuffled_labels_2d, patient_ids_2d, IMAGE_SIZE, device=device)
        if not np.isnan(perm_auroc):
            permuted_aurocs.append(perm_auroc)
        print(f"  Permutation {i}: mean AUROC = {perm_auroc:.3f}")

    permuted_aurocs = np.array(permuted_aurocs)
    print("\n--- Result ---")
    print(f"Real mean AUROC:       {real_auroc:.3f}")
    print(
        f"Permuted distribution: mean={permuted_aurocs.mean():.3f} std={permuted_aurocs.std():.3f} "
        f"range=[{permuted_aurocs.min():.3f}, {permuted_aurocs.max():.3f}] (n={len(permuted_aurocs)})"
    )

    percentile = float((permuted_aurocs < real_auroc).mean() * 100)
    p_value = _permutation_p_value(real_auroc, permuted_aurocs)
    flag = (
        "  *** p <= 0.05 — SEE CAVEAT BELOW, DO NOT TRUST WITHOUT SCRUTINY AT THIS N ***"
        if p_value <= 0.05
        else ""
    )
    print(f"Real result sits at the {percentile:.0f}th percentile of the permuted (null) distribution.")
    print(f"p-value: {p_value:.3f}{flag}")

    if 10 <= percentile <= 90:
        print(
            "\nINTERPRETATION: the real result is NOT distinguishable from the permuted null "
            "distribution. This supports 'no learnable signal detected under this exact setup' "
            "as a real, if preliminary, finding — not a pipeline bug."
        )
    else:
        print(
            "\nINTERPRETATION: the real result falls outside the typical permuted range. This is "
            "unexpected given the raw numbers — bring this exact output back to Claude before "
            "drawing any conclusion from it."
        )

    print(
        f"\n*** SAMPLE SIZE CAVEAT: n={n_patients} real patients is illustrative/exploratory only, "
        f"regardless of any p-value above — with {args.n_permutations} permutations the smallest "
        f"possible non-zero p-value is 1/{args.n_permutations + 1}, resolution is coarse, and any "
        f"'significant' result deserves independent replication before being trusted, not automatic "
        f"acceptance. ***"
    )


if __name__ == "__main__":
    main()
