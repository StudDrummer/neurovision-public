"""
Model 3 (classical features) for the REAL MS-OCT dataset: test whether
expert-derived RNFL/GCIP thickness alone (no CNN, no raw pixels) predicts
MS vs. HC. Same patient-grouped 5-fold CV + label-permutation negative
control as pipeline/run_ms_oct_permutation_test.py's CNN run, so the two
are directly comparable.

Unlike models/retinal_features.py's extract_oct_layer_proxy_features
(a reflectivity PROXY, used for Bissig which has no expert segmentation),
this dataset ships real expert manual boundary delineations
(data/ms_oct_reader.py), so the features here are genuine measurements,
not a proxy.

Runs three checks in one pass, reported side by side:
  1. Combined RNFL+GCIP features -> logistic regression, CV + permutation test.
  2. GCIP alone -> logistic regression, CV + permutation test.
  3. Mann-Whitney U test on GCIP thickness, MS vs. HC — independent of any
     CV/ML pipeline, a check that doesn't rely on the classifier at all.

Usage:
    python -m neurovision.pipeline.run_ms_oct_layer_thickness_test
    python -m neurovision.pipeline.run_ms_oct_layer_thickness_test --n_permutations_combined 100 --n_permutations_gcip_only 50
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from neurovision.config import SplitConfig
from neurovision.data.ms_oct_reader import (
    PATIENT_ID_RE,
    DelineationReadError,
    build_ms_oct_manifest,
    load_patient_delineation,
)
from neurovision.data.preprocessing import apply_clinical_scaler, fit_clinical_scaler
from neurovision.data.splits import group_kfold_by_patient
from neurovision.evaluation.metrics import auroc
from neurovision.models.retinal_features import build_feature_table
from neurovision.pipeline.run_leakage_audit import audit_manifest, print_audit_report

COMBINED_FEATURE_COLS = ["rnfl_thickness_um", "gcip_thickness_um"]
GCIP_ONLY_FEATURE_COLS = ["gcip_thickness_um"]


def _cross_check_patient_ids(manifest: pd.DataFrame) -> None:
    """Independently re-derive each patient_id from its .mat filename (not
    trusting build_ms_oct_manifest's own bookkeeping) and assert it
    matches manifest['patient_id'] — an explicit, redundant check that the
    hc##/ms## naming convention was applied consistently between vol/ and
    delineation/."""
    mismatches = []
    for _, row in manifest.iterrows():
        mat_filename = row["mat_path"].split("/")[-1]
        m = PATIENT_ID_RE.match(mat_filename)
        derived_id = f"{m.group(1).lower()}{m.group(2)}" if m else None
        if derived_id != row["patient_id"]:
            mismatches.append((row["patient_id"], row["mat_path"]))
    if mismatches:
        raise ValueError(
            f"Patient-ID cross-check FAILED: {mismatches}. The delineation filename "
            f"doesn't match the manifest's patient_id — do not trust labels until reconciled."
        )
    print(f"[run_ms_oct_layer_thickness_test] Cross-checked {len(manifest)} patient IDs "
          f"against delineation filenames — all match.")


def mean_cv_auroc(
    feature_df: pd.DataFrame,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    feature_cols: list[str],
    seed: int = 0,
    verbose: bool = False,
) -> tuple[float, list[float]]:
    """One full 5-fold patient-grouped CV pass over a logistic classifier
    fit on `feature_cols`. Same fold-skip rule as the CNN run: a test fold
    with only one class is skipped."""
    fold_aucs = []
    for fold_i, (train_idx, test_idx) in enumerate(group_kfold_by_patient(patient_ids, labels, SplitConfig())):
        train_df, test_df = feature_df.iloc[train_idx], feature_df.iloc[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        scaler = fit_clinical_scaler(train_df, feature_cols)
        X_train = apply_clinical_scaler(train_df, feature_cols, scaler)
        X_test = apply_clinical_scaler(test_df, feature_cols, scaler)

        model = LogisticRegression(max_iter=1000, random_state=seed)
        model.fit(X_train, y_train)

        if len(np.unique(y_test)) < 2:
            if verbose:
                print(f"  Fold {fold_i}: skipped (test fold has only one class)")
            continue
        preds = model.predict_proba(X_test)[:, 1]
        fold_auc = auroc(y_test, preds)
        fold_aucs.append(fold_auc)
        if verbose:
            print(f"  Fold {fold_i}: n_train={len(train_idx)} n_test={len(test_idx)} AUROC={fold_auc:.3f}")
    return (float(np.mean(fold_aucs)) if fold_aucs else float("nan")), fold_aucs


def run_cv_permutation_test(
    feature_df: pd.DataFrame,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    feature_cols: list[str],
    n_permutations: int,
    label: str,
    seed: int = 0,
) -> dict:
    """Real (unshuffled) 5-fold CV, then n_permutations label-shuffled
    reruns of the exact same CV procedure. Returns a dict with everything
    needed for the side-by-side summary table."""
    print(f"\n=== {label}: features={feature_cols}, seed={seed} ===")
    print(f"--- Real (unshuffled) 5-fold patient-grouped CV ---")
    real_auroc, real_fold_aucs = mean_cv_auroc(feature_df, labels, patient_ids, feature_cols, seed=seed, verbose=True)
    print(f"Real mean CV AUROC: {real_auroc:.3f} (folds: {[f'{a:.3f}' for a in real_fold_aucs]})")

    print(f"--- {n_permutations} permutations (seed={seed}) ---")
    rng = np.random.default_rng(seed)
    unique_patients = np.unique(patient_ids)
    patient_label_map = {pid: labels[list(patient_ids).index(pid)] for pid in unique_patients}

    permuted_aurocs = []
    for i in range(n_permutations):
        shuffled_labels_by_patient = dict(
            zip(unique_patients, rng.permutation([patient_label_map[p] for p in unique_patients]))
        )
        shuffled_labels = np.array([shuffled_labels_by_patient[pid] for pid in patient_ids])
        perm_auroc, _ = mean_cv_auroc(feature_df, shuffled_labels, patient_ids, feature_cols, seed=seed)
        if not np.isnan(perm_auroc):
            permuted_aurocs.append(perm_auroc)
        if n_permutations <= 20 or i % 20 == 0 or i == n_permutations - 1:
            print(f"  Permutation {i}: mean AUROC = {perm_auroc:.3f}", flush=True)

    permuted_aurocs = np.array(permuted_aurocs)
    percentile = float((permuted_aurocs < real_auroc).mean() * 100)
    p_value = float(((permuted_aurocs >= real_auroc).sum() + 1) / (len(permuted_aurocs) + 1))
    print(f"Real mean AUROC:      {real_auroc:.3f}")
    print(f"Permuted distribution: mean={permuted_aurocs.mean():.3f}, std={permuted_aurocs.std():.3f}, "
          f"range=[{permuted_aurocs.min():.3f}, {permuted_aurocs.max():.3f}] (n={len(permuted_aurocs)})")
    print(f"Real result sits at the {percentile:.0f}th percentile of the permuted (null) distribution.")
    print(f"One-sided permutation p-value (P[permuted >= real]): {p_value:.4f}")

    return {
        "label": label,
        "feature_cols": feature_cols,
        "seed": seed,
        "n_permutations": n_permutations,
        "real_auroc": real_auroc,
        "real_fold_aucs": real_fold_aucs,
        "permuted_mean": float(permuted_aurocs.mean()),
        "permuted_std": float(permuted_aurocs.std()),
        "percentile": percentile,
        "p_value": p_value,
    }


def main():
    parser = argparse.ArgumentParser(description="Real MS-OCT expert layer-thickness classifier + 5-fold CV + permutation test.")
    parser.add_argument("--n_permutations_combined", type=int, default=1000,
                         help="Permutations for the combined RNFL+GCIP CV check.")
    parser.add_argument("--n_permutations_gcip_only", type=int, default=100,
                         help="Permutations for the GCIP-alone CV check.")
    parser.add_argument("--seed", type=int, default=0,
                         help="Seed for CV model fits and permutation-label shuffling.")
    args = parser.parse_args()

    print(f"[run_ms_oct_layer_thickness_test] seed={args.seed}")
    print("[run_ms_oct_layer_thickness_test] Loading REAL MS-OCT manifest")
    manifest = build_ms_oct_manifest()
    print("Running leakage audit before touching any model...")
    report = audit_manifest(manifest)
    print_audit_report(report)
    if not report["passed"]:
        raise SystemExit("Leakage audit FAILED - fix the issues above before training. Aborting.")

    _cross_check_patient_ids(manifest)
    # The 9 patients (hc01-hc09) affected by the demographics.csv ID
    # collision (see data.ms_oct_reader's docstring) are handled the same
    # way as the CNN run: build_ms_oct_manifest already printed its
    # warning above, and their group/label here still comes from the
    # filename prefix (not the CSV), so the collision cannot silently
    # affect this analysis either.

    print(f"\nLoading {len(manifest)} real expert delineations...")
    delineations, kept_rows = [], []
    for _, row in manifest.iterrows():
        try:
            delineations.append(load_patient_delineation(row["mat_path"]))
            kept_rows.append(row)
        except DelineationReadError as e:
            print(f"  SKIPPING {row['patient_id']}: {e}")
    if len(kept_rows) < len(manifest):
        print(f"Loaded {len(kept_rows)}/{len(manifest)} patients.")
    kept_manifest = pd.DataFrame(kept_rows).reset_index(drop=True)

    n_bscans_seen = sorted({d.shape[0] for d in delineations})
    common_n = min(n_bscans_seen)
    if len(n_bscans_seen) > 1:
        print(f"B-scan counts vary ({n_bscans_seen}) — truncating to {common_n} for stacking.")
    delineation_stack = np.stack([d[:common_n] for d in delineations])

    labels = kept_manifest["label"].values
    patient_ids = kept_manifest["patient_id"].values
    feature_table = build_feature_table(delineation_stack, list(patient_ids), labels, modality="ms_oct_manual")
    print(f"\nExpert layer-thickness features (N={len(feature_table)}):")
    print(feature_table[COMBINED_FEATURE_COLS + ["label"]].describe())
    print("\nPer-group means:")
    print(feature_table.groupby("label")[COMBINED_FEATURE_COLS].mean())

    # --- Check 1: combined RNFL+GCIP, CV + permutation test (n=1000) ---
    combined_result = run_cv_permutation_test(
        feature_table, labels, patient_ids, COMBINED_FEATURE_COLS,
        n_permutations=args.n_permutations_combined, label="Combined RNFL+GCIP", seed=args.seed,
    )

    # --- Check 2: GCIP alone, CV + permutation test ---
    gcip_only_result = run_cv_permutation_test(
        feature_table, labels, patient_ids, GCIP_ONLY_FEATURE_COLS,
        n_permutations=args.n_permutations_gcip_only, label="GCIP alone", seed=args.seed,
    )

    # --- Check 3: Mann-Whitney U test on GCIP, independent of the CV/ML pipeline ---
    print(f"\n=== Mann-Whitney U test: GCIP thickness, MS vs. HC (no CV, no ML) ===")
    hc_gcip = feature_table.loc[feature_table["label"] == 0, "gcip_thickness_um"].values
    ms_gcip = feature_table.loc[feature_table["label"] == 1, "gcip_thickness_um"].values
    mw = stats.mannwhitneyu(hc_gcip, ms_gcip, alternative="two-sided")
    print(f"HC (n={len(hc_gcip)}) median GCIP: {np.median(hc_gcip):.2f} um | "
          f"MS (n={len(ms_gcip)}) median GCIP: {np.median(ms_gcip):.2f} um")
    print(f"Mann-Whitney U = {mw.statistic:.1f}, two-sided p = {mw.pvalue:.4f}")

    # --- Side-by-side summary ---
    print(f"\n=== Side-by-side summary ===")
    print(f"{'Check':<38} {'AUROC':>8} {'p-value':>10} {'n_perm':>8}")
    print(f"{'Combined RNFL+GCIP (CV+perm)':<38} {combined_result['real_auroc']:>8.3f} {combined_result['p_value']:>10.4f} {combined_result['n_permutations']:>8}")
    print(f"{'GCIP alone (CV+perm)':<38} {gcip_only_result['real_auroc']:>8.3f} {gcip_only_result['p_value']:>10.4f} {gcip_only_result['n_permutations']:>8}")
    print(f"{'GCIP alone, Mann-Whitney U':<38} {'U=' + f'{mw.statistic:.1f}':>8} {mw.pvalue:>10.4f} {'-':>8}")
    print(f"{'Raw-pixel CNN (prior run)':<38} {0.523:>8.3f} {0.286:>10.4f} {20:>8}")


if __name__ == "__main__":
    main()
