"""
Run the label-permutation negative control against REAL Bissig data.

This is the definitive follow-up to a real training result: shuffle
PATIENT-level labels (never slice-level - that would break the
patient/slice relationship and give a meaningless test), rerun the exact
same 5-fold CV training procedure some number of times, and see where the
real (unshuffled) result falls relative to that null distribution.

If the real mean AUROC is NOT distinguishable from the permuted
distribution, that supports "no learnable signal was found here" as a
real, if preliminary, finding - not a pipeline bug. If it IS distinguishable
(unlikely given the raw numbers, but this is exactly why you test rather
than eyeball it), that changes the interpretation entirely.

Usage:
    python -m neurovision.pipeline.run_real_data_permutation_test
    python -m neurovision.pipeline.run_real_data_permutation_test --condition DARK
    python -m neurovision.pipeline.run_real_data_permutation_test --n_permutations 30
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from neurovision.config import IMAGE_SIZE, RANDOM_SEED, SplitConfig, get_device
from neurovision.data.oct_reader import build_real_bissig_cohort
from neurovision.data.preprocessing import slices_to_2d_dataset
from neurovision.data.splits import group_kfold_by_patient
from neurovision.evaluation.metrics import auroc
from neurovision.models.mobilenet_retina import train_mobilenet_retina
from neurovision.models.retina_cnn import train_retina_cnn

# Registry keyed by the same {custom,mobilenet} choice exposed on the CLI —
# both training functions share the (train_images, train_labels, ...,
# device, seed) signature and return a (model, train_losses, predict_proba)
# result, so mean_cv_auroc only needs to pick which one to call.
ARCHITECTURES = {
    "custom": train_retina_cnn,
    "mobilenet": train_mobilenet_retina,
}


def mean_cv_auroc(
    images_2d: np.ndarray,
    labels_2d: np.ndarray,
    patient_ids_2d: np.ndarray,
    image_size: int,
    device: str = "cpu",
    architecture: str = "custom",
    seed: int = RANDOM_SEED,
) -> float:
    """One full 5-fold patient-grouped CV pass, returning the mean fold AUROC.
    Folds with a single-class test set are skipped (same rule as the main
    training script), and if every fold is skipped this returns NaN.
    `architecture` selects which training function trains each fold (see
    ARCHITECTURES); `seed` is forwarded to it so repeated calls with
    different seeds give a genuine run-to-run variance estimate rather than
    training the exact same weights every time."""
    train_fn = ARCHITECTURES[architecture]
    fold_aucs = []
    for train_idx, test_idx in group_kfold_by_patient(patient_ids_2d, labels_2d, SplitConfig()):
        result = train_fn(
            images_2d[train_idx], labels_2d[train_idx].astype(np.float32),
            epochs=15, device=device, seed=seed,
        )
        if len(np.unique(labels_2d[test_idx])) < 2:
            continue
        preds = result.predict_proba(images_2d[test_idx], device=device)
        fold_aucs.append(auroc(labels_2d[test_idx], preds))
    return float(np.mean(fold_aucs)) if fold_aucs else float("nan")


def main():
    parser = argparse.ArgumentParser(description="Label-permutation negative control on real Bissig OCT data.")
    parser.add_argument("--condition", choices=["LIGHT", "DARK", "DIFF"], default="LIGHT")
    parser.add_argument("--variant", choices=["raw", "flat", "flat_normed"], default="flat_normed")
    parser.add_argument("--n_permutations", type=int, default=20)
    parser.add_argument("--allow-slice-mismatch", action="store_true",
                         help="DIFF only: robustness variant recovering slice-count-mismatched patients (see oct_reader.load_patient_volume)")
    parser.add_argument("--device", default=None, help="Force 'cpu' or 'cuda'. Default: auto-detect.")
    args = parser.parse_args()
    device = get_device(args.device)
    print(f"[permutation_test] Using device: {device}", file=sys.stderr)

    print(f"[permutation_test] Loading REAL Bissig data (condition={args.condition}, variant={args.variant})")
    images, labels, manifest = build_real_bissig_cohort(
        condition=args.condition, variant=args.variant, image_size=IMAGE_SIZE,
        strict_slice_match=not args.allow_slice_mismatch,
    )
    patient_ids = manifest["patient_id"].values

    images_2d, labels_2d, patient_ids_2d = slices_to_2d_dataset(images, labels, list(patient_ids))

    print(f"\n--- Step 1: real (unshuffled) result ---")
    real_auroc = mean_cv_auroc(images_2d, labels_2d, patient_ids_2d, IMAGE_SIZE, device=device)
    print(f"Real mean CV AUROC: {real_auroc:.3f}")

    print(f"\n--- Step 2: {args.n_permutations} permutations (this will take a while - each one is a full 5-fold retrain) ---")
    rng = np.random.default_rng(RANDOM_SEED)
    unique_patients = np.unique(patient_ids)
    # Map each unique patient to their (single, consistent) label for shuffling.
    patient_label_map = {pid: labels[list(patient_ids).index(pid)] for pid in unique_patients}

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
    print(f"\n--- Result ---")
    print(f"Real mean AUROC:      {real_auroc:.3f}")
    print(f"Permuted distribution: mean={permuted_aurocs.mean():.3f}, std={permuted_aurocs.std():.3f}, "
          f"range=[{permuted_aurocs.min():.3f}, {permuted_aurocs.max():.3f}] (n={len(permuted_aurocs)})")

    percentile = float((permuted_aurocs < real_auroc).mean() * 100)
    print(f"Real result sits at the {percentile:.0f}th percentile of the permuted (null) distribution.")
    if 10 <= percentile <= 90:
        print("INTERPRETATION: the real result is NOT distinguishable from the permuted null distribution.")
        print("This supports 'no learnable signal detected under this exact setup' as a real finding —")
        print("not a pipeline bug — but is still just ONE condition/variant on N=28. See RUNBOOK for next steps")
        print("(try --condition DARK, other variants, or a light-minus-dark differential feature).")
    else:
        print("INTERPRETATION: the real result falls outside the typical permuted range.")
        print("This is unexpected given the raw numbers — bring this exact output back to Claude before")
        print("drawing any conclusion from it.")


if __name__ == "__main__":
    main()
