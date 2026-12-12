"""
Does swapping the custom SmallRetinaCNN for a MobileNetV3-Small backbone
change real-data performance on the Bissig DIFF cohort?

This is deliberately a SINGLE-variable comparison: both architectures are
run through the identical patient-grouped 5-fold CV procedure
(run_real_data_permutation_test.mean_cv_auroc, imported and reused rather
than reimplemented) on the SAME existing square resize (IMAGE_SIZE x
IMAGE_SIZE, distorting but already the baseline every other real result in
this project uses) — never the aspect-preserving resize. Changing
architecture AND image shape in the same run would confound the two,
exactly the mistake run_aspect_ratio_comparison.py was careful to avoid
when it varied only image shape and held architecture fixed. Compare
architectures first, on the input every other real result already uses;
architecture x aspect-ratio is a separate, clearly-labeled follow-up if
this comparison is promising enough to warrant it.

--architecture selects which training function mean_cv_auroc calls for
every fold (custom -> train_retina_cnn, mobilenet -> train_mobilenet_retina
— see models/mobilenet_retina.py for why the two are drop-in compatible).
One architecture per invocation, matching run_real_data_permutation_test.py's
own one-condition-per-invocation shape; run twice per architecture (with
--seed) to see run-to-run training variance, since the custom CNN's own
real result has already shown that variance is not negligible on this
size of cohort.

Usage:
    python -m neurovision.pipeline.run_architecture_comparison --architecture custom --seed 42
    python -m neurovision.pipeline.run_architecture_comparison --architecture mobilenet --seed 42 --n_permutations 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from neurovision.config import IMAGE_SIZE, RANDOM_SEED, get_device
from neurovision.data.oct_reader import build_real_bissig_cohort
from neurovision.data.preprocessing import slices_to_2d_dataset
from neurovision.pipeline.run_real_data_permutation_test import ARCHITECTURES, mean_cv_auroc

DEFAULT_RAW_DIR = Path.home() / "neurovision_data" / "bissig_oct"


def main():
    parser = argparse.ArgumentParser(
        description="Compare custom-CNN vs. MobileNetV3-Small patient-grouped 5-fold CV AUROC on the real "
                     "Bissig DIFF cohort, holding image shape fixed at the existing square resize."
    )
    parser.add_argument("--architecture", choices=sorted(ARCHITECTURES), default="custom")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--variant", choices=["raw", "flat", "flat_normed"], default="flat_normed")
    parser.add_argument(
        "--allow-slice-mismatch", action="store_true",
        help="DIFF robustness variant recovering slice-count-mismatched patients (see oct_reader.load_patient_volume).",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Training seed forwarded to the architecture's train_fn.")
    parser.add_argument(
        "--n_permutations", type=int, default=0,
        help="0 (default) = real-result-only. >0 also runs a full label-permutation null (each permutation is a "
             "full 5-fold retrain at the same --architecture/--seed, so this is slow) and reports a p-value.",
    )
    parser.add_argument("--device", default=None, help="Force 'cpu' or 'cuda'. Default: auto-detect.")
    args = parser.parse_args()
    device = get_device(args.device)
    strict_slice_match = not args.allow_slice_mismatch
    print(f"[architecture_comparison] Using device: {device}", file=sys.stderr)
    print(f"[architecture_comparison] architecture={args.architecture}, seed={args.seed}, "
          f"resize=SQUARE ({IMAGE_SIZE}x{IMAGE_SIZE})", file=sys.stderr)

    images, labels, manifest = build_real_bissig_cohort(
        raw_dir=args.raw_dir, condition="DIFF", variant=args.variant, image_size=IMAGE_SIZE,
        strict_slice_match=strict_slice_match,
    )
    patient_ids = manifest["patient_id"].values
    images_2d, labels_2d, patient_ids_2d = slices_to_2d_dataset(images, labels, list(patient_ids))
    print(f"[architecture_comparison] n_slices={len(images_2d)}, n_patients={len(set(patient_ids_2d))}, "
          f"slice shape={images_2d.shape[1:]}")

    real_auroc = mean_cv_auroc(
        images_2d, labels_2d, patient_ids_2d, IMAGE_SIZE, device=device,
        architecture=args.architecture, seed=args.seed,
    )
    print(f"\n[architecture_comparison] Real mean CV AUROC ({args.architecture}, seed={args.seed}): {real_auroc:.3f}")

    if args.n_permutations <= 0:
        return

    rng = np.random.default_rng(RANDOM_SEED)
    unique_patients = np.unique(patient_ids_2d)
    patient_label_map = {pid: labels_2d[list(patient_ids_2d).index(pid)] for pid in unique_patients}

    permuted_aurocs = []
    for i in range(args.n_permutations):
        shuffled = dict(zip(unique_patients, rng.permutation([patient_label_map[p] for p in unique_patients])))
        shuffled_labels_2d = np.array([shuffled[pid] for pid in patient_ids_2d])
        perm_auroc = mean_cv_auroc(
            images_2d, shuffled_labels_2d, patient_ids_2d, IMAGE_SIZE, device=device,
            architecture=args.architecture, seed=args.seed,
        )
        if not np.isnan(perm_auroc):
            permuted_aurocs.append(perm_auroc)
        print(f"    permutation {i}: mean AUROC = {perm_auroc:.3f}")

    permuted_aurocs = np.array(permuted_aurocs)
    # One-sided permutation p-value with the standard +1 (Laplace) correction
    # (North, Curtis & Sham 2002): the real, unshuffled labeling is itself
    # one of the n+1 exchangeable label assignments under the null, so it
    # counts as one of its own "at least as extreme" observations. This
    # also means p can never be reported as exactly 0 — the true tail
    # probability is never provably zero from a finite sample of
    # permutations, only bounded above by 1/(n+1).
    n_exceed = int((permuted_aurocs >= real_auroc).sum())
    p_value = (n_exceed + 1) / (len(permuted_aurocs) + 1) if len(permuted_aurocs) else float("nan")
    print(f"\n[architecture_comparison] Permuted null ({args.architecture}, seed={args.seed}): "
          f"mean={permuted_aurocs.mean():.3f}, std={permuted_aurocs.std():.3f}, n={len(permuted_aurocs)}")
    print(f"[architecture_comparison] p-value ((exceed+1)/(n+1)): {p_value:.3f}")


if __name__ == "__main__":
    main()
