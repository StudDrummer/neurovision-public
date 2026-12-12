"""
Model 4 (frozen RETFound embeddings) for the REAL He et al. (2019) MS-OCT
dataset, compared against Model 3's GCIP-alone classical-feature model
(run_ms_oct_layer_thickness_test.py) on the SAME metric.

Pipeline for Model 4:
  1. data.ms_oct_reader.load_patient_volume -> real (49, 496, 1024) B-scan
     stack per patient.
  2. data.preprocessing.select_central_bscans(volume, 11) -> the central
     11 of 49 B-scans (indices 19..29, symmetric around index 24).
  3. data.preprocessing.pad_to_square_and_resize(slice, 224) -> ONE fixed,
     deterministic resize/pad rule applied to every slice (pads the
     shorter dimension with zeros to a square, then resizes to 224x224 --
     never a direct aspect-distorting stretch).
  4. models.retfound.extract_embeddings -> frozen 1024-dim CLS-token
     embedding per slice, via the real RETFound_mae_natureOCT checkpoint,
     NO fine-tuning (model is frozen + .eval(), every forward pass under
     torch.no_grad() -- see models/retfound.py).
  5. Average the 11 slice embeddings -> ONE 1024-dim row per patient.
  6. Inside each CV training fold only: StandardScaler -> PCA(<=5
     components) -> L2 logistic regression (stats.hardening.
     cv_pass_pca_logreg) -- never fit on data outside that fold.
  7. Patient-grouped 5-fold CV repeated 20x (different fold seeds) ->
     pooled out-of-fold AUROC per repeat; report mean/SD/min/max.
  8. Patient-level bootstrap 95% CI on the pooled OOF AUROC from one
     deterministic (unshuffled) 5-fold split.
  9. 1000-permutation test: shuffle patient-level labels, recompute the
     SAME 20x-repeated pooled-OOF-AUROC statistic on each shuffle, to
     build a null distribution matching exactly how the real statistic
     was computed (not a cheaper single-split approximation) -- see
     part_a_retfound_embeddings() for the resulting compute-time note.

Model 3 (GCIP-alone) is then recomputed with POOLED out-of-fold AUROC as
its test statistic (the original run_ms_oct_layer_thickness_test.py used
MEAN-OF-FOLD-AUROC instead) and a fresh 1000-permutation p-value under
that metric, using the existing real expert manual-delineation features
(no change to what Model 3 measures, only to how its CV score is
summarized) -- so the two models' p-values are finally comparable
side-by-side on identical footing.

Usage:
    python -m neurovision.pipeline.run_ms_oct_retfound_embedding_test
    python -m neurovision.pipeline.run_ms_oct_retfound_embedding_test \\
        --raw-dir ~/neurovision_data/ms_oct/OCT_Manual_Delineations-2018_June_29 \\
        --checkpoint ~/neurovision_data/models/retfound/RETFound_mae_natureOCT.pth
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.config import RETFOUND_MODEL_DIR, SplitConfig, get_device
from neurovision.data.ms_oct_reader import (
    DelineationReadError,
    build_ms_oct_manifest,
    load_patient_delineation,
    load_patient_volume,
)
from neurovision.data.preprocessing import pad_to_square_and_resize, select_central_bscans
from neurovision.data.splits import group_kfold_by_patient
from neurovision.evaluation.metrics import auroc
from neurovision.models.retfound import extract_embeddings, load_retfound_encoder
from neurovision.models.retinal_features import build_feature_table
from neurovision.pipeline.download_retfound_checkpoint import CHECKPOINT_FILENAME
from neurovision.pipeline.run_leakage_audit import audit_manifest, print_audit_report
from neurovision.stats.bootstrap import bootstrap_ci
from neurovision.stats.hardening import cv_pass, cv_pass_pca_logreg, repeated_cv_summary, repeated_pca_logreg_cv_summary

N_CENTRAL_BSCANS = 11
GCIP_ONLY_FEATURE_COLS = ["gcip_thickness_um"]


def build_patient_embeddings(
    manifest: pd.DataFrame,
    checkpoint_path: Path,
    device: str,
    n_central: int = N_CENTRAL_BSCANS,
    verbose: bool = True,
) -> np.ndarray:
    """
    Real volumes -> central n_central B-scans -> pad+resize to 224x224 ->
    frozen RETFound embeddings -> averaged per patient. Returns
    (n_patients, embed_dim) in manifest row order.
    """
    model = load_retfound_encoder(checkpoint_path, device=device)
    img_size = model.img_size

    all_slices, slice_owner = [], []
    for i, row in manifest.iterrows():
        volume = load_patient_volume(row["vol_path"])
        central = select_central_bscans(volume, n_central)
        for s in range(central.shape[0]):
            all_slices.append(pad_to_square_and_resize(central[s], img_size))
            slice_owner.append(i)
    all_slices = np.stack(all_slices).astype(np.float32)
    slice_owner = np.array(slice_owner)

    if verbose:
        print(f"  Extracting embeddings for {len(all_slices)} slices "
              f"({len(manifest)} patients x {n_central} central B-scans) on device={device}...")
    t0 = time.time()
    slice_embeddings = extract_embeddings(model, all_slices, device=device, batch_size=16)
    if verbose:
        print(f"  Done in {time.time() - t0:.1f}s.")

    embed_dim = slice_embeddings.shape[1]
    patient_embeddings = np.zeros((len(manifest), embed_dim), dtype=np.float32)
    for i in range(len(manifest)):
        patient_embeddings[i] = slice_embeddings[slice_owner == i].mean(axis=0)
    return patient_embeddings


def part_a_retfound_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    n_components: int,
    n_repeats: int,
    n_bootstrap: int,
    n_permutations: int,
    seed: int = 0,
) -> dict:
    print(f"\n=== Model 4: frozen RETFound embeddings -> PCA(<={n_components}) -> L2 logistic regression (seed={seed}) ===")

    print(f"--- Patient-grouped 5-fold CV repeated {n_repeats}x (pooled out-of-fold AUROC per repeat, base_seed={seed}) ---")
    repeated = repeated_pca_logreg_cv_summary(
        embeddings, labels, patient_ids, n_repeats=n_repeats, n_components=n_components, base_seed=seed,
    )
    pooled_summary = repeated["pooled_oof_auroc"]
    real_auroc = pooled_summary["mean"]
    print(f"Pooled OOF AUROC across {pooled_summary['n']} repeats: mean={pooled_summary['mean']:.3f}, "
          f"sd={pooled_summary['sd']:.3f}, range=[{pooled_summary['min']:.3f}, {pooled_summary['max']:.3f}]")

    print("--- Patient-level bootstrap 95% CI (one deterministic 5-fold split) ---")
    det_splits = list(group_kfold_by_patient(patient_ids, labels, SplitConfig()))
    _, det_oof = cv_pass_pca_logreg(embeddings, labels, patient_ids, det_splits, n_components=n_components, seed=seed)
    ci = bootstrap_ci(auroc, labels, det_oof, n_bootstrap=n_bootstrap, patient_ids=patient_ids, seed=seed)
    print(f"Pooled OOF AUROC (this split): {ci['point_estimate']:.3f}, "
          f"95% CI=[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] ({ci['n_bootstrap_valid']}/{n_bootstrap} valid resamples)")

    print(f"--- {n_permutations} permutations (each: {n_repeats}x repeated 5-fold CV, same recipe as the real statistic) ---")
    rng = np.random.default_rng(seed)
    unique_patients = np.unique(patient_ids)
    patient_label_map = {pid: labels[list(patient_ids).index(pid)] for pid in unique_patients}

    t0 = time.time()
    permuted_aurocs = []
    for i in range(n_permutations):
        shuffled_by_patient = dict(zip(unique_patients, rng.permutation([patient_label_map[p] for p in unique_patients])))
        shuffled_labels = np.array([shuffled_by_patient[pid] for pid in patient_ids])
        # base_seed is pinned to the same `seed` used for the real statistic
        # above (not re-drawn per permutation) so the SAME n_repeats
        # fold-seeds are reused here -- isolating the effect of the label
        # permutation itself, rather than also re-randomizing which
        # fold-seed sequence gets used.
        perm_summary = repeated_pca_logreg_cv_summary(
            embeddings, shuffled_labels, patient_ids, n_repeats=n_repeats, n_components=n_components, base_seed=seed,
        )["pooled_oof_auroc"]
        if perm_summary["n"] > 0:
            permuted_aurocs.append(perm_summary["mean"])
        if n_permutations <= 20 or i % 50 == 0 or i == n_permutations - 1:
            elapsed = time.time() - t0
            print(f"  Permutation {i}: pooled OOF AUROC = {perm_summary['mean']:.3f} "
                  f"(elapsed {elapsed:.0f}s)", flush=True)

    permuted_aurocs = np.array(permuted_aurocs)
    p_value = float(((permuted_aurocs >= real_auroc).sum() + 1) / (len(permuted_aurocs) + 1))
    print(f"Real pooled OOF AUROC (mean over {n_repeats} repeats): {real_auroc:.3f}")
    print(f"Permuted null distribution: mean={permuted_aurocs.mean():.3f}, std={permuted_aurocs.std():.3f}, "
          f"range=[{permuted_aurocs.min():.3f}, {permuted_aurocs.max():.3f}] (n={len(permuted_aurocs)})")
    print(f"One-sided permutation p-value (P[permuted >= real]): {p_value:.4f}")

    return {
        "label": "RETFound embeddings (PCA+L2 logreg)",
        "seed": seed,
        "pooled_oof_auroc": real_auroc,
        "pooled_oof_auroc_sd_across_repeats": pooled_summary["sd"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "p_value": p_value,
        "n_permutations": len(permuted_aurocs),
    }


def part_b_gcip_alone(
    manifest: pd.DataFrame,
    n_permutations: int,
    n_repeats: int = 100,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict:
    """Headline He-2019 GCIP-alone statistic: pooled-OOF AUROC averaged over
    `n_repeats` repeated patient-grouped 5-fold CV runs (fold seeds
    seed..seed+n_repeats-1) -- the same repeated-CV design run_ms_stats_hardening
    uses, NOT a single deterministic split's pooled-OOF AUROC (that number is
    sensitive to which one split happens to be drawn). The permutation null
    uses this same repeated-CV statistic. NOTE (2026-10-21 audit): the
    bootstrap CI is NOT on this statistic -- it resamples one deterministic
    GroupKFold split's out-of-fold predictions, so it is not centred on the
    reported mean. run_audit_corrections.py --part consistent-ci reports a
    matched point estimate and interval."""
    print(f"\n=== Model 3 recomputed: GCIP alone -> pooled-OOF AUROC averaged over "
          f"{n_repeats} repeated 5-fold CV runs (base_seed={seed}) ===")

    delineations, kept_rows = [], []
    for _, row in manifest.iterrows():
        try:
            delineations.append(load_patient_delineation(row["mat_path"]))
            kept_rows.append(row)
        except DelineationReadError as e:
            print(f"  SKIPPING {row['patient_id']}: {e}")
    kept_manifest = pd.DataFrame(kept_rows).reset_index(drop=True)
    common_n = min(d.shape[0] for d in delineations)
    stack = np.stack([d[:common_n] for d in delineations])

    labels = kept_manifest["label"].values
    patient_ids = kept_manifest["patient_id"].values
    feature_table = build_feature_table(stack, list(patient_ids), labels, modality="ms_oct_manual")

    repeated = repeated_cv_summary(
        feature_table, labels, patient_ids, GCIP_ONLY_FEATURE_COLS, n_repeats=n_repeats, base_seed=seed,
    )
    pooled_summary = repeated["pooled_oof_auroc"]
    real_auroc = pooled_summary["mean"]
    print(f"Pooled OOF AUROC across {pooled_summary['n']} repeats: mean={pooled_summary['mean']:.3f}, "
          f"sd={pooled_summary['sd']:.3f}, range=[{pooled_summary['min']:.3f}, {pooled_summary['max']:.3f}]")

    print(f"--- Patient-level bootstrap 95% CI (one deterministic 5-fold split, {n_bootstrap} resamples) ---")
    det_splits = list(group_kfold_by_patient(patient_ids, labels, SplitConfig()))
    _, det_oof = cv_pass(feature_table, labels, patient_ids, GCIP_ONLY_FEATURE_COLS, det_splits, seed=seed)
    ci = bootstrap_ci(auroc, labels, det_oof, n_bootstrap=n_bootstrap, patient_ids=patient_ids, seed=seed)
    print(f"Pooled OOF AUROC (this split): {ci['point_estimate']:.3f}, "
          f"95% CI=[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] ({ci['n_bootstrap_valid']}/{n_bootstrap} valid resamples)")

    print(f"--- {n_permutations} permutations (each: {n_repeats}x repeated 5-fold CV, same recipe as the real statistic) ---")
    rng = np.random.default_rng(seed)
    unique_patients = np.unique(patient_ids)
    patient_label_map = {pid: labels[list(patient_ids).index(pid)] for pid in unique_patients}

    permuted_aurocs = []
    for i in range(n_permutations):
        shuffled_by_patient = dict(zip(unique_patients, rng.permutation([patient_label_map[p] for p in unique_patients])))
        shuffled_labels = np.array([shuffled_by_patient[pid] for pid in patient_ids])
        # base_seed pinned to `seed` (not re-drawn per permutation). The folds
        # are label-stratified, so permuted labels still give different folds
        # than the real run; the test is valid either way, because the
        # statistic is a fixed function of (features, labels).
        perm_summary = repeated_cv_summary(
            feature_table, shuffled_labels, patient_ids, GCIP_ONLY_FEATURE_COLS, n_repeats=n_repeats, base_seed=seed,
        )["pooled_oof_auroc"]
        if perm_summary["n"] > 0:
            permuted_aurocs.append(perm_summary["mean"])
        if n_permutations <= 20 or i % 200 == 0 or i == n_permutations - 1:
            print(f"  Permutation {i}: pooled OOF AUROC = {perm_summary['mean']:.3f}", flush=True)

    permuted_aurocs = np.array(permuted_aurocs)
    p_value = float(((permuted_aurocs >= real_auroc).sum() + 1) / (len(permuted_aurocs) + 1))
    print(f"Real pooled OOF AUROC (mean over {n_repeats} repeats): {real_auroc:.3f}")
    print(f"Permuted null distribution: mean={permuted_aurocs.mean():.3f}, std={permuted_aurocs.std():.3f}, "
          f"range=[{permuted_aurocs.min():.3f}, {permuted_aurocs.max():.3f}] (n={len(permuted_aurocs)})")
    print(f"One-sided permutation p-value (P[permuted >= real]): {p_value:.4f}")

    return {
        "label": "GCIP alone (logistic regression)",
        "seed": seed,
        "pooled_oof_auroc": real_auroc,
        "pooled_oof_auroc_sd_across_repeats": pooled_summary["sd"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "p_value": p_value,
        "n_permutations": len(permuted_aurocs),
    }


def main():
    parser = argparse.ArgumentParser(description="Real RETFound-embedding MS-OCT classifier vs. GCIP-alone, same metric.")
    parser.add_argument("--raw-dir", type=Path, default=None,
                         help="MS-OCT raw dir (containing vol/, delineation/, demographics csv directly). "
                              "Default: ~/neurovision_data/ms_oct/OCT_Manual_Delineations-2018_June_29")
    parser.add_argument("--checkpoint", type=Path, default=RETFOUND_MODEL_DIR / CHECKPOINT_FILENAME)
    parser.add_argument("--device", default=None, help="Force 'cpu'/'mps'/'cuda'. Default: auto-detect.")
    parser.add_argument("--n-components", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=20,
                         help="Repeated-CV runs for the RETFound-embedding model (Model 4).")
    parser.add_argument("--n-repeats-gcip", type=int, default=100,
                         help="Repeated-CV runs for the GCIP-alone headline statistic (Model 3).")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0,
                         help="Base seed for all repeated-CV fold seeds, bootstrap resampling, "
                              "permutation-label shuffling, and CV model fits.")
    args = parser.parse_args()

    raw_dir = args.raw_dir.expanduser() if args.raw_dir else (
        Path.home() / "neurovision_data" / "ms_oct" / "OCT_Manual_Delineations-2018_June_29"
    )
    device = get_device(args.device)
    print(f"[run_ms_oct_retfound_embedding_test] raw_dir={raw_dir}, checkpoint={args.checkpoint}, "
          f"device={device}, seed={args.seed}")

    manifest = build_ms_oct_manifest(raw_dir=raw_dir)
    print("Running leakage audit before touching any model...")
    report = audit_manifest(manifest)
    print_audit_report(report)
    if not report["passed"]:
        raise SystemExit("Leakage audit FAILED - fix the issues above before training. Aborting.")

    labels = manifest["label"].values
    patient_ids = manifest["patient_id"].values
    print(f"Patients: {len(manifest)} ({int(labels.sum())} MS / {len(labels) - int(labels.sum())} HC)")

    embeddings = build_patient_embeddings(manifest, args.checkpoint, device=device)
    print(f"Per-patient embeddings: {embeddings.shape}")

    result_a = part_a_retfound_embeddings(
        embeddings, labels, patient_ids,
        n_components=args.n_components, n_repeats=args.n_repeats,
        n_bootstrap=args.n_bootstrap, n_permutations=args.n_permutations, seed=args.seed,
    )
    result_b = part_b_gcip_alone(
        manifest, n_permutations=args.n_permutations, n_repeats=args.n_repeats_gcip,
        n_bootstrap=args.n_bootstrap, seed=args.seed,
    )

    print(f"\n=== Side-by-side summary (same metric: pooled out-of-fold AUROC, averaged over repeated CV) ===")
    print(f"{'Model':<40} {'pooled OOF AUROC':>16} {'95% CI':>18} {'p-value':>10} {'n_perm':>8}")
    ci_a_str = f"[{result_a['ci_low']:.3f}, {result_a['ci_high']:.3f}]"
    ci_b_str = f"[{result_b['ci_low']:.3f}, {result_b['ci_high']:.3f}]"
    print(f"{result_a['label']:<40} {result_a['pooled_oof_auroc']:>16.3f} {ci_a_str:>18} "
          f"{result_a['p_value']:>10.4f} {result_a['n_permutations']:>8}")
    print(f"{result_b['label']:<40} {result_b['pooled_oof_auroc']:>16.3f} {ci_b_str:>18} "
          f"{result_b['p_value']:>10.4f} {result_b['n_permutations']:>8}")


if __name__ == "__main__":
    main()
