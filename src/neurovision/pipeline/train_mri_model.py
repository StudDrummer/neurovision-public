"""
Run an MRI-only CNN classifier on real ADNI MRI, with NO clinical fusion —
isolates whatever signal train_fusion_model.py's MRI+clinical result carries
into its MRI-only component, on the exact same real cohort
(adni_mri_reader.build_real_adni_mri_cohort) and the exact same 3
representative slices per patient (axial, sagittal, coronal —
extract_representative_slices).

Structure mirrors train_retina_model.py's --real path exactly: slices are
flattened to per-slice 2D examples via preprocessing.slices_to_2d_dataset
(same convention already used for Bissig OCT B-scans), patient-grouped CV
and training reuse train_retina_model.run_cnn_cv verbatim (which itself
reuses SmallRetinaCNN via models.retina_cnn.train_retina_cnn) rather than
reimplementing it, so this is the exact same tested CV/training code path,
just pointed at a different cohort with no clinical covariates in play.

Usage:
    python -m neurovision.pipeline.train_mri_model \
        --adnimerge /path/to/ADNIMERGE.csv --mri-dir /path/to/adni_mri_raw_dir
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from neurovision.config import IMAGE_SIZE, get_device
from neurovision.data.adni_mri_reader import build_real_adni_mri_cohort
from neurovision.data.preprocessing import slices_to_2d_dataset
from neurovision.pipeline.train_retina_model import run_cnn_cv


def load_real_mri_cohort(adnimerge_path: str, mri_dir: str, image_size: int = IMAGE_SIZE):
    """Real MRI-only cohort: build_real_adni_mri_cohort's (N_patients, 3, H, W)
    images (axial/sagittal/coronal per patient) + converted_to_ad labels,
    flattened to per-slice 2D examples (patient_id carried through per
    slice) via the same slices_to_2d_dataset convention used for OCT."""
    images, labels, manifest = build_real_adni_mri_cohort(mri_dir, adnimerge_path, image_size=image_size)
    patient_ids = manifest["patient_id"].values
    images_2d, labels_2d, patient_ids_2d = slices_to_2d_dataset(images, labels, list(patient_ids))
    return images_2d, labels_2d, patient_ids_2d, len(manifest)


def main():
    parser = argparse.ArgumentParser(
        description="MRI-only CNN classifier (real ADNI MRI, no clinical fusion)."
    )
    parser.add_argument("--adnimerge", type=str, required=True, help="Path to real ADNIMERGE.csv")
    parser.add_argument("--mri-dir", type=str, required=True, help="Path to real ADNI MRI raw_dir")
    parser.add_argument("--device", default=None, help="Force 'cpu' or 'cuda'. Default: auto-detect.")
    args = parser.parse_args()
    device = get_device(args.device)
    print(f"[train_mri_model] Using device: {device}", file=sys.stderr)

    print(
        f"[train_mri_model] Loading REAL ADNI MRI data: clinical={args.adnimerge}, "
        f"MRI={args.mri_dir}"
    )
    images_2d, labels_2d, patient_ids_2d, n_patients = load_real_mri_cohort(args.adnimerge, args.mri_dir)

    print(
        f"\n--- MRI-only CNN (REAL ADNI MRI, no clinical fusion) - patient-grouped CV ---"
    )
    print(
        f"n = {n_patients} real patients, {len(images_2d)} slices "
        f"(3/patient: axial, sagittal, coronal)"
    )
    fold_aucs = run_cnn_cv(images_2d, labels_2d, patient_ids_2d, image_size=IMAGE_SIZE, device=device)
    if fold_aucs:
        print(f"Mean CV AUROC: {np.mean(fold_aucs):.3f} +/- {np.std(fold_aucs):.3f} (n_folds={len(fold_aucs)})")
    print(
        f"\n*** SAMPLE SIZE CAVEAT: n={n_patients} real patients is illustrative/exploratory "
        f"only — NOT a statistically meaningful result. Do not report this as a scientific "
        f"result on its own; see run_mri_permutation_test.py for a permutation p-value. ***"
    )


if __name__ == "__main__":
    main()
