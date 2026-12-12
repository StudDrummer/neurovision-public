"""
Run Model 2 (retina-only CNN) with patient-level k-fold CV, plus Model 3
(classical retinal features) for comparison, end-to-end.

Usage (synthetic, default - works with zero setup):
    python -m neurovision.pipeline.train_retina_model --modality oct
    python -m neurovision.pipeline.train_retina_model --modality octa

Usage (REAL Bissig OCT data, once extracted to data/raw/bissig_oct/):
    python -m neurovision.pipeline.train_retina_model --modality oct --real

Real ROSE-1 support isn't wired in yet - that dataset hasn't arrived, and
this project doesn't guess at real folder structures before seeing them
(see how oct_reader.py was rewritten once the real Bissig layout was
confirmed, replacing an earlier wrong guess). The moment ROSE-1 data
lands, build_rose1_manifest() gets the same real-structure treatment
oct_reader.py already got, and --real --modality octa gets wired in then.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from neurovision.config import IMAGE_SIZE, SplitConfig, get_device
from neurovision.data.preprocessing import slices_to_2d_dataset
from neurovision.data.splits import group_kfold_by_patient
from neurovision.data.synthetic import synthetic_image_cohort
from neurovision.evaluation.metrics import auroc
from neurovision.models.retina_cnn import train_retina_cnn
from neurovision.models.retinal_features import build_feature_table
from neurovision.pipeline.run_leakage_audit import audit_manifest, print_audit_report


def run_cnn_cv(images_2d: np.ndarray, labels: np.ndarray, patient_ids: np.ndarray, image_size: int, device: str = "cpu"):
    fold_aucs = []
    cfg = SplitConfig()
    for fold_i, (train_idx, test_idx) in enumerate(group_kfold_by_patient(patient_ids, labels, cfg)):
        # images_2d/labels/patient_ids are per-SLICE (3 slices/patient - see
        # slices_to_2d_dataset), so len(train_idx) counts slices, not
        # patients. Report both: unique patient_id count (+ per-patient
        # label, since every slice of a patient shares one label) is what
        # "how many patients / what's the label balance" actually means,
        # alongside the slice-level counts train_retina_cnn is actually fed.
        train_pids, train_pid_first_idx = np.unique(patient_ids[train_idx], return_index=True)
        test_pids, test_pid_first_idx = np.unique(patient_ids[test_idx], return_index=True)
        train_patient_labels = labels[train_idx][train_pid_first_idx].astype(int)
        test_patient_labels = labels[test_idx][test_pid_first_idx].astype(int)
        train_patient_counts = np.bincount(train_patient_labels, minlength=2)
        test_patient_counts = np.bincount(test_patient_labels, minlength=2)
        train_slice_counts = np.bincount(labels[train_idx].astype(int), minlength=2)
        test_slice_counts = np.bincount(labels[test_idx].astype(int), minlength=2)
        print(
            f"  Fold {fold_i}: train n_patients={len(train_pids)} (neg={train_patient_counts[0]}, "
            f"pos={train_patient_counts[1]}), n_slices={len(train_idx)} "
            f"(neg={train_slice_counts[0]}, pos={train_slice_counts[1]}) "
            f"| test n_patients={len(test_pids)} (neg={test_patient_counts[0]}, "
            f"pos={test_patient_counts[1]}), n_slices={len(test_idx)} "
            f"(neg={test_slice_counts[0]}, pos={test_slice_counts[1]}) "
            f"| test patient_ids={sorted(test_pids.tolist())}"
        )
        result = train_retina_cnn(
            images_2d[train_idx], labels[train_idx].astype(np.float32), image_size=image_size, epochs=15, device=device
        )
        preds = result.predict_proba(images_2d[test_idx], device=device)
        if len(np.unique(labels[test_idx])) < 2:
            print(f"  Fold {fold_i}: skipped (test fold has only one class - expected with tiny N)")
            continue
        fold_auc = auroc(labels[test_idx], preds)
        fold_aucs.append(fold_auc)
        print(f"  Fold {fold_i}: n_train={len(train_idx)} n_test={len(test_idx)} AUROC={fold_auc:.3f}")
    return fold_aucs


def main():
    parser = argparse.ArgumentParser(description="Train Model 2 (retina CNN) and Model 3 (classical features).")
    parser.add_argument("--modality", choices=["oct", "octa"], default="oct")
    parser.add_argument("--n_ad", type=int, default=14)
    parser.add_argument("--n_hc", type=int, default=14)
    parser.add_argument("--real", action="store_true", help="Use real data instead of synthetic (OCT only, for now)")
    parser.add_argument("--condition", choices=["LIGHT", "DARK", "DIFF"], default="LIGHT", help="Real Bissig only. DIFF = light-minus-dark differential, testing the paper's actual hypothesis")
    parser.add_argument("--variant", choices=["raw", "flat", "flat_normed"], default="flat_normed", help="Real Bissig only")
    parser.add_argument("--allow-slice-mismatch", action="store_true",
                         help="DIFF only: robustness variant that recovers patients with mismatched LIGHT/DARK slice counts by truncating to shared slices, instead of skipping them. Report alongside the strict (default) result, don't replace it.")
    parser.add_argument("--device", default=None, help="Force 'cpu' or 'cuda'. Default: auto-detect (uses CUDA/GPU if available, e.g. on a Jetson - falls back to CPU otherwise).")
    args = parser.parse_args()
    device = get_device(args.device)
    print(f"[train_retina_model] Using device: {device}", file=sys.stderr)

    if args.real:
        if args.modality != "oct":
            print("--real is only wired in for --modality oct right now (ROSE-1 hasn't arrived yet).", file=sys.stderr)
            sys.exit(1)

        from neurovision.data.oct_reader import build_bissig_manifest, build_real_bissig_cohort

        print(f"[train_retina_model] Loading REAL Bissig OCT data (condition={args.condition}, variant={args.variant})")
        manifest = build_bissig_manifest()
        print("Running leakage audit before touching any model...")
        report = audit_manifest(manifest)
        print_audit_report(report)
        if not report["passed"]:
            print("Leakage audit FAILED - fix the issues above before training. Aborting.", file=sys.stderr)
            sys.exit(1)

        images, labels, kept_manifest = build_real_bissig_cohort(
            condition=args.condition, variant=args.variant, image_size=IMAGE_SIZE,
            strict_slice_match=not args.allow_slice_mismatch,
        )
        patient_ids = kept_manifest["patient_id"].values
        images_2d, labels_2d, patient_ids_2d = slices_to_2d_dataset(images, labels, list(patient_ids))
    else:
        print(
            "[train_retina_model] Using SYNTHETIC image data shaped like "
            f"{'Bissig OCT' if args.modality == 'oct' else 'ROSE-1 OCTA'}. "
            "Do not report these numbers as results.",
            file=sys.stderr,
        )
        images, labels, manifest = synthetic_image_cohort(
            n_ad=args.n_ad, n_hc=args.n_hc, modality=args.modality, image_size=IMAGE_SIZE
        )
        patient_ids = manifest["patient_id"].values
        if args.modality == "oct":
            images_2d, labels_2d, patient_ids_2d = slices_to_2d_dataset(images, labels, list(patient_ids))
        else:
            images_2d, labels_2d, patient_ids_2d = images, labels, patient_ids

    tag = "REAL" if args.real else "synthetic"
    print(f"\n--- Model 2: Retina-only CNN ({args.modality.upper()}, {tag}) - {SplitConfig().n_folds}-fold patient-grouped CV ---")
    fold_aucs = run_cnn_cv(images_2d, labels_2d, patient_ids_2d, image_size=IMAGE_SIZE, device=device)
    if fold_aucs:
        print(f"Mean CV AUROC: {np.mean(fold_aucs):.3f} +/- {np.std(fold_aucs):.3f} (n_folds={len(fold_aucs)})")
        if not args.real:
            print("NOTE: with N this small, expect wide fold-to-fold variance - this is a pipeline")
            print("validation result, not a population-level performance claim (see SAP).")
        else:
            print("This IS real data - but N is still small (~28 patients). Report with wide CIs")
            print("(see stats/bootstrap.py) and treat as preliminary, not a population claim, per the SAP.")

    print(f"\n--- Model 3: Classical retinal features ({args.modality.upper()}, {tag}) ---")
    feature_table = build_feature_table(images, list(patient_ids), labels, modality=args.modality)
    print(feature_table.describe())


if __name__ == "__main__":
    main()
