"""
Two real-data analyses, both against the real Bissig cohort (N=28: 14 AD,
14 HC) rather than synthetic data.

Part 1 — does Model 3's automated pipeline measure real retinal structure,
or noise? Correlates the two classical OCT features Model 3 actually
extracts (models/retinal_features.extract_oct_layer_proxy_features:
mean_reflectivity, axial_profile_width_proxy) against the real
expert-measured RNFL and whole-retina thickness values for the SAME
patients, read from their .xlsx files via data/bissig_xlsx_reader.py. If
Model 3's automated numbers don't track the expert measurements at all,
that's evidence its "layer proxy" features aren't capturing real retinal
anatomy.

Part 2 — a simple, interpretable alternative to the CNN-based DIFF result
(oct_reader.load_patient_volume(condition="DIFF"), evaluated in
pipeline/run_real_data_permutation_test.py): a univariate logistic
regression of AD/HC status on light-minus-dark RNFL thickness, and
separately on light-minus-dark whole-retina thickness — using the real
expert measurements instead of raw CNN pixels. Reports the (unadjusted,
single-predictor) odds ratio via explainability/feature_association.py's
existing machinery, plus a leave-one-patient-out AUROC so it is directly
comparable to the CNN's cross-validated AUROC.

The real Bissig archive is split across two directory trees on this
machine (see docs/DATA_ACQUISITION.md): the ANALYZE image pairs live
under ~/neurovision_data/bissig_oct/, the per-patient .xlsx files live
under ~/neurovision_data/bissig_xlsx_temp/. Both default here to those
paths but are overridable, since nothing in this repo assumes data lives
at a fixed location.

Usage:
    python -m neurovision.pipeline.run_classical_vs_expert_validation
    python -m neurovision.pipeline.run_classical_vs_expert_validation \
        --oct-raw-dir /path/to/bissig_oct --xlsx-raw-dir /path/to/bissig_xlsx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression

from neurovision.config import SplitConfig
from neurovision.data.bissig_xlsx_reader import build_bissig_thickness_table
from neurovision.data.oct_reader import AnalyzeReadError, build_bissig_manifest, load_patient_volume
from neurovision.data.splits import group_kfold_by_patient
from neurovision.evaluation.metrics import auroc
from neurovision.explainability.feature_association import adjusted_association_test
from neurovision.models.retinal_features import extract_oct_layer_proxy_features

DEFAULT_OCT_RAW_DIR = Path.home() / "neurovision_data" / "bissig_oct"
DEFAULT_XLSX_RAW_DIR = Path.home() / "neurovision_data" / "bissig_xlsx_temp"

AUTO_FEATURES = ["mean_reflectivity", "axial_profile_width_proxy"]
EXPERT_MEASURES = ["expert_rnfl", "expert_whole"]


def build_automated_vs_expert_table(oct_raw_dir: Path, xlsx_raw_dir: Path) -> pd.DataFrame:
    """One row per (patient, condition) pairing Model 3's automated
    classical features against the expert-measured thickness values for
    that same patient/condition, so the two can be correlated directly
    rather than only at the per-patient-averaged level."""
    manifest = build_bissig_manifest(raw_dir=oct_raw_dir, include_excluded_groups=False)
    thickness = build_bissig_thickness_table(raw_dir=xlsx_raw_dir, include_excluded_groups=False)
    thickness_by_patient = thickness.set_index("patient_id")

    rows = []
    for _, row in manifest.iterrows():
        pid = row["patient_id"]
        if pid not in thickness_by_patient.index:
            print(f"[classical_vs_expert] SKIPPING {pid}: no expert thickness row (xlsx failed to load)")
            continue
        expert = thickness_by_patient.loc[pid]
        for condition in ("LIGHT", "DARK"):
            try:
                volume = load_patient_volume(row, condition=condition)
            except AnalyzeReadError as e:
                print(f"[classical_vs_expert] SKIPPING {pid}/{condition}: {e}")
                continue
            auto_feats = extract_oct_layer_proxy_features(volume)
            rows.append({
                "patient_id": pid,
                "group": row["group"],
                "label": row["label"],
                "condition": condition,
                "mean_reflectivity": auto_feats["mean_reflectivity"],
                "axial_profile_width_proxy": auto_feats["axial_profile_width_proxy"],
                "expert_rnfl": expert[f"rnfl_{condition.lower()}"],
                "expert_whole": expert[f"whole_{condition.lower()}"],
            })

    if not rows:
        raise RuntimeError(
            "No patient/condition pairs loaded on both sides (OCT volume AND "
            "expert xlsx) — check --oct-raw-dir / --xlsx-raw-dir."
        )
    return pd.DataFrame(rows)


def report_correlations(df: pd.DataFrame) -> None:
    def _print_block(sub: pd.DataFrame, label: str) -> None:
        print(f"\n-- {label} (n={len(sub)}) --")
        for auto_col in AUTO_FEATURES:
            for expert_col in EXPERT_MEASURES:
                r, p = pearsonr(sub[auto_col], sub[expert_col])
                rho, p_s = spearmanr(sub[auto_col], sub[expert_col])
                print(
                    f"  {auto_col:28s} vs {expert_col:14s}  "
                    f"Pearson r={r:+.3f} (p={p:.3f})   Spearman rho={rho:+.3f} (p={p_s:.3f})"
                )

    _print_block(df, "Pooled LIGHT+DARK")
    for condition in ("LIGHT", "DARK"):
        _print_block(df[df["condition"] == condition], condition)


def cv_auroc(
    df: pd.DataFrame,
    feature_cols: str | list[str],
    label_col: str = "label",
    patient_col: str = "patient_id",
) -> float:
    """Patient-grouped k-fold cross-validated AUROC for a logistic
    regression on `feature_cols`, using the exact same
    SplitConfig/group_kfold_by_patient machinery (data/splits.py) and
    per-fold-average convention as run_real_data_permutation_test.py's
    mean_cv_auroc for the CNN — so this number is directly comparable to
    the CNN's cross-validated AUROC on condition=DIFF, not just a
    similarly-named one. (An earlier leave-one-patient-out version of this
    produced a degenerate exact-0.000 AUROC: with a near-null coefficient,
    LOO's per-fold intercept drift is entirely determined by which class
    the single held-out patient belongs to, which is a known artifact of
    single-instance holdout for weak-signal single-feature models, not a
    real anti-predictive finding — k-fold with several patients per
    held-out fold avoids that failure mode.) Each feature is standardized
    independently on the training fold only. Folds with a single-class
    test set are skipped, matching the same rule used there.

    `feature_cols` may be a single column name (the univariate case this
    was originally written for) or a list of column names — e.g. every
    point of a spatial thickness profile fed in as one multivariate
    logistic regression (run_profile_shape_vs_ad.py). Same standardize-
    per-fold/skip-degenerate-fold logic either way."""
    feature_cols = [feature_cols] if isinstance(feature_cols, str) else list(feature_cols)
    X = df[feature_cols].values
    y = df[label_col].values
    patient_ids = df[patient_col].values
    fold_aucs = []
    for train_idx, test_idx in group_kfold_by_patient(patient_ids, y, SplitConfig()):
        if len(np.unique(y[test_idx])) < 2:
            continue
        mu = X[train_idx].mean(axis=0)
        sigma = X[train_idx].std(axis=0)
        sigma = np.where(sigma > 1e-8, sigma, 1.0)
        X_train = (X[train_idx] - mu) / sigma
        X_test = (X[test_idx] - mu) / sigma
        model = LogisticRegression().fit(X_train, y[train_idx])
        preds = model.predict_proba(X_test)[:, 1]
        fold_aucs.append(auroc(y[test_idx], preds))
    return float(np.mean(fold_aucs)) if fold_aucs else float("nan")


def in_sample_auroc(df: pd.DataFrame, feature_cols: str | list[str], label_col: str = "label") -> float:
    """In-sample fit quality (optimistic, no held-out patients) — reported
    alongside cv_auroc so the gap between the two is visible rather than
    only reporting the flattering number. `feature_cols`: see cv_auroc."""
    feature_cols = [feature_cols] if isinstance(feature_cols, str) else list(feature_cols)
    X = df[feature_cols].values
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma = np.where(sigma > 1e-8, sigma, 1.0)
    X = (X - mu) / sigma
    y = df[label_col].values
    model = LogisticRegression().fit(X, y)
    return auroc(y, model.predict_proba(X)[:, 1])


def main():
    parser = argparse.ArgumentParser(
        description="Model 3 classical-feature validation + light-minus-dark expert-measurement logistic regression on real Bissig data."
    )
    parser.add_argument("--oct-raw-dir", type=Path, default=DEFAULT_OCT_RAW_DIR)
    parser.add_argument("--xlsx-raw-dir", type=Path, default=DEFAULT_XLSX_RAW_DIR)
    args = parser.parse_args()

    print("=" * 78)
    print("PART 1: Model 3 automated classical features vs. real expert measurements")
    print("=" * 78)
    df = build_automated_vs_expert_table(args.oct_raw_dir, args.xlsx_raw_dir)
    report_correlations(df)

    print("\n" + "=" * 78)
    print("PART 2: light-minus-dark RNFL / whole-thickness as a single AD/HC predictor")
    print("=" * 78)
    thickness = build_bissig_thickness_table(raw_dir=args.xlsx_raw_dir, include_excluded_groups=False)
    thickness["rnfl_diff"] = thickness["rnfl_light"] - thickness["rnfl_dark"]
    thickness["whole_diff"] = thickness["whole_light"] - thickness["whole_dark"]

    for feature_col, name in [
        ("rnfl_diff", "RNFL (light - dark)"),
        ("whole_diff", "whole-thickness (light - dark)"),
    ]:
        result = adjusted_association_test(
            thickness, feature_col=feature_col, outcome_col="label", confounders=[]
        )
        print(f"\n-- {name} --")
        print(
            f"  n={result['n']}, odds ratio per SD={result['odds_ratio']:.3f} "
            f"[{result['ci_low']:.3f}, {result['ci_high']:.3f}], p={result['p_value']:.4f}"
        )
        print(f"  In-sample AUROC (optimistic):        {in_sample_auroc(thickness, feature_col):.3f}")
        print(f"  Patient-grouped 5-fold CV AUROC:     {cv_auroc(thickness, feature_col):.3f}")


if __name__ == "__main__":
    main()
