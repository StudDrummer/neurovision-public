"""
Does forcing every real Bissig OCT slice into a square distort the signal
enough to matter?

Real Bissig slices are ~90 (height) x 2851 (width) — the existing default
resize (data/oct_reader.py's _resize_slice, image_size=128) forces every
slice into a 128x128 SQUARE, compressing width ~22x while STRETCHING
height ~1.4x. This was flagged early in the project as a real distortion,
not a hypothetical one.

oct_reader.py now also supports a non-distorting alternative:
compute_aspect_preserving_shape picks a (height, width) that preserves
the source's true aspect ratio within a given pixel budget (e.g. at
budget 128*128=16384 and the real 90x2851 source, ~(22, 696)), and
build_real_bissig_cohort's image_size accepts that (height, width) tuple
directly, alongside the original int/square form (unchanged).

This script loads the real Bissig DIFF cohort (light-minus-dark — the
same condition run_real_data_permutation_test.py's own real-data check
uses, and the CNN result the RUNBOOK/prior sessions have been comparing
simpler alternatives against) TWICE: once with the existing square
resize, once with the new aspect-preserving resize, and runs both
through the identical patient-grouped 5-fold CV AUROC procedure —
literally the same function, run_real_data_permutation_test.mean_cv_auroc,
imported and reused rather than reimplemented — reported side by side.

--pixel-budget controls ONLY the aspect-preserving resize (the square
baseline always stays fixed at IMAGE_SIZE x IMAGE_SIZE). Its default
(128*128=16384) pixel-matches the square baseline, but at Bissig's real
~31.7:1 ratio that only buys a pre-pool height of ~22, which the
existing 3-pool architecture (each MaxPool2d(2) halves) crushes to a
final feature-map height of 22//8=2 — confounding "does distortion
matter" with "does this specific near-degenerate final height work."
Pass a larger budget (e.g. ~130000, targeting a pre-pool height around
64 so the post-pool height lands around 8) to test the distortion
question cleanly instead, at the cost of no longer pixel-matching (and
therefore no longer compute-matching) the square baseline.

Usage:
    python -m neurovision.pipeline.run_aspect_ratio_comparison
    python -m neurovision.pipeline.run_aspect_ratio_comparison --pixel-budget 130000 --n_permutations 50
    python -m neurovision.pipeline.run_aspect_ratio_comparison --allow-slice-mismatch
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from neurovision.config import IMAGE_SIZE, RANDOM_SEED, get_device
from neurovision.data.oct_reader import (
    AnalyzeReadError,
    build_bissig_manifest,
    build_real_bissig_cohort,
    compute_aspect_preserving_shape,
    load_patient_volume,
)
from neurovision.data.preprocessing import slices_to_2d_dataset
from neurovision.pipeline.run_real_data_permutation_test import mean_cv_auroc

DEFAULT_RAW_DIR = Path.home() / "neurovision_data" / "bissig_oct"


def native_slice_shape(raw_dir: Path, condition: str, variant: str, strict_slice_match: bool) -> tuple[int, int]:
    """Peek at the first real patient that actually loads under
    `condition` to read its native (height, width) BEFORE any resize —
    so the aspect-preserving pixel budget is computed from what's
    genuinely in the archive on this machine, not a hardcoded assumption
    about Bissig's resolution."""
    manifest = build_bissig_manifest(raw_dir=raw_dir, include_excluded_groups=False)
    for _, row in manifest.iterrows():
        try:
            vol = load_patient_volume(row, condition=condition, variant=variant, strict_slice_match=strict_slice_match)
            return vol.shape[1], vol.shape[2]
        except AnalyzeReadError:
            continue
    raise RuntimeError(
        f"No patient's {condition} volume loaded successfully under {raw_dir} — "
        f"can't determine the native slice shape to preserve."
    )


def load_and_flatten(raw_dir: Path, condition: str, variant: str, image_size, strict_slice_match: bool):
    images, labels, manifest = build_real_bissig_cohort(
        raw_dir=raw_dir, condition=condition, variant=variant, image_size=image_size,
        strict_slice_match=strict_slice_match,
    )
    patient_ids = manifest["patient_id"].values
    return slices_to_2d_dataset(images, labels, list(patient_ids))


def run_one(label: str, images_2d, labels_2d, patient_ids_2d, n_permutations: int, device: str):
    """Real-result CV AUROC, plus an optional full label-permutation null
    (n_permutations > 0) — same procedure as
    run_real_data_permutation_test.py's main(), reusing mean_cv_auroc
    directly rather than reimplementing the CV loop. `image_size` isn't
    passed here: mean_cv_auroc forwards it to train_retina_cnn, which (as
    of this change) reads the model's actual input shape from the image
    array itself, not from that argument — so its value no longer affects
    the result, and IMAGE_SIZE is passed as an inert placeholder purely
    to satisfy mean_cv_auroc's existing signature."""
    print(f"\n--- {label} ---")
    print(f"  n_slices={len(images_2d)}, slice shape={images_2d.shape[1:]}")
    real_auroc = mean_cv_auroc(images_2d, labels_2d, patient_ids_2d, IMAGE_SIZE, device=device)
    print(f"  Real mean CV AUROC: {real_auroc:.3f}")

    if n_permutations <= 0:
        return real_auroc, None

    rng = np.random.default_rng(RANDOM_SEED)
    unique_patients = np.unique(patient_ids_2d)
    patient_label_map = {pid: labels_2d[list(patient_ids_2d).index(pid)] for pid in unique_patients}

    permuted_aurocs = []
    for i in range(n_permutations):
        shuffled = dict(zip(unique_patients, rng.permutation([patient_label_map[p] for p in unique_patients])))
        shuffled_labels_2d = np.array([shuffled[pid] for pid in patient_ids_2d])
        perm_auroc = mean_cv_auroc(images_2d, shuffled_labels_2d, patient_ids_2d, IMAGE_SIZE, device=device)
        if not np.isnan(perm_auroc):
            permuted_aurocs.append(perm_auroc)
        print(f"    permutation {i}: mean AUROC = {perm_auroc:.3f}")

    permuted_aurocs = np.array(permuted_aurocs)
    percentile = float((permuted_aurocs < real_auroc).mean() * 100) if len(permuted_aurocs) else float("nan")
    print(f"  Permuted null: mean={permuted_aurocs.mean():.3f}, std={permuted_aurocs.std():.3f}, n={len(permuted_aurocs)}")
    print(f"  Real result sits at the {percentile:.0f}th percentile of the permuted null distribution.")
    return real_auroc, percentile


def main():
    parser = argparse.ArgumentParser(
        description="Compare square-resize vs. aspect-preserving-resize patient-grouped 5-fold CV AUROC on the real Bissig DIFF cohort."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--variant", choices=["raw", "flat", "flat_normed"], default="flat_normed")
    parser.add_argument(
        "--allow-slice-mismatch", action="store_true",
        help="DIFF robustness variant recovering slice-count-mismatched patients (see oct_reader.load_patient_volume).",
    )
    parser.add_argument(
        "--n_permutations", type=int, default=0,
        help="0 (default) = real-result-only. >0 also runs a full label-permutation null on BOTH resize strategies "
             "(each permutation is a full 5-fold retrain, so this is slow).",
    )
    parser.add_argument(
        "--pixel-budget", type=int, default=IMAGE_SIZE * IMAGE_SIZE,
        help="Pixel budget passed to compute_aspect_preserving_shape for the ASPECT-PRESERVING resize only "
             "(the square baseline always stays fixed at IMAGE_SIZE x IMAGE_SIZE, independent of this flag). "
             "Default (128*128=16384) pixel-matches the square baseline, but at Bissig's real ~31.7:1 ratio "
             "that only buys a height of ~22 -- which the existing 3-pool architecture (each pool halves) "
             "crushes to a final feature-map height of 22//8=2, confounding 'does distortion matter' with "
             "'does this specific near-degenerate final height work.' Pass a larger budget (e.g. ~130000, "
             "targeting a pre-pool height around 64) to keep a reasonable post-pooling feature-map height "
             "instead, at the cost of no longer pixel-matching the square baseline's compute cost.",
    )
    parser.add_argument("--device", default=None, help="Force 'cpu' or 'cuda'. Default: auto-detect.")
    args = parser.parse_args()
    device = get_device(args.device)
    strict_slice_match = not args.allow_slice_mismatch
    print(f"[aspect_ratio_comparison] Using device: {device}", file=sys.stderr)

    native_h, native_w = native_slice_shape(args.raw_dir, "DIFF", args.variant, strict_slice_match)
    square_pixel_budget = IMAGE_SIZE * IMAGE_SIZE
    aspect_h, aspect_w = compute_aspect_preserving_shape(native_h, native_w, args.pixel_budget)
    sq_reduced_h, sq_reduced_w = IMAGE_SIZE // 8, IMAGE_SIZE // 8
    asp_reduced_h, asp_reduced_w = aspect_h // 8, aspect_w // 8
    print(f"[aspect_ratio_comparison] Native slice shape (before resize): ({native_h}, {native_w}), "
          f"aspect ratio {native_w / native_h:.2f}:1")
    print(f"[aspect_ratio_comparison] Square baseline:       ({IMAGE_SIZE}, {IMAGE_SIZE}) = {square_pixel_budget} px, "
          f"ratio 1.00:1, post-pool feature map ({sq_reduced_h}, {sq_reduced_w})")
    print(f"[aspect_ratio_comparison] Aspect-preserving (pixel_budget={args.pixel_budget}): ({aspect_h}, {aspect_w}) = "
          f"{aspect_h * aspect_w} px, ratio {aspect_w / aspect_h:.2f}:1, "
          f"post-pool feature map ({asp_reduced_h}, {asp_reduced_w})")
    if asp_reduced_h <= 2:
        print(f"[aspect_ratio_comparison] WARNING: post-pool height {asp_reduced_h} is still near-degenerate "
              f"(<=2) -- increase --pixel-budget if this run is meant to test distortion, not this architecture's "
              f"floor.", file=sys.stderr)

    print("\n[aspect_ratio_comparison] Loading real Bissig DIFF cohort (square resize)...")
    sq_images_2d, sq_labels_2d, sq_patient_ids_2d = load_and_flatten(
        args.raw_dir, "DIFF", args.variant, IMAGE_SIZE, strict_slice_match
    )
    print("[aspect_ratio_comparison] Loading real Bissig DIFF cohort (aspect-preserving resize)...")
    asp_images_2d, asp_labels_2d, asp_patient_ids_2d = load_and_flatten(
        args.raw_dir, "DIFF", args.variant, (aspect_h, aspect_w), strict_slice_match
    )

    square_auroc, square_pct = run_one(
        f"SQUARE resize ({IMAGE_SIZE}x{IMAGE_SIZE}, distorting)",
        sq_images_2d, sq_labels_2d, sq_patient_ids_2d, args.n_permutations, device,
    )
    aspect_auroc, aspect_pct = run_one(
        f"ASPECT-PRESERVING resize ({aspect_h}x{aspect_w}, non-distorting)",
        asp_images_2d, asp_labels_2d, asp_patient_ids_2d, args.n_permutations, device,
    )

    print("\n" + "=" * 78)
    print("SIDE BY SIDE — patient-grouped 5-fold CV AUROC, real Bissig DIFF cohort")
    print("=" * 78)
    sq_line = f"  Square resize   ({IMAGE_SIZE}x{IMAGE_SIZE}):        {square_auroc:.3f}"
    asp_line = f"  Aspect-preserving ({aspect_h}x{aspect_w}): {aspect_auroc:.3f}"
    if square_pct is not None:
        sq_line += f"  (percentile in permuted null: {square_pct:.0f})"
    if aspect_pct is not None:
        asp_line += f"  (percentile in permuted null: {aspect_pct:.0f})"
    print(sq_line)
    print(asp_line)


if __name__ == "__main__":
    main()
