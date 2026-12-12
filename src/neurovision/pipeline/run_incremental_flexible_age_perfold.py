"""
Pre-specified correction of FINDINGS_LOG §22: the restricted cubic spline knots for age
are now estimated INSIDE each training fold instead of once on the whole cohort.

WHY (written 2026-11-27, before any result was seen):
  An external review of manuscript v4.1 noted that §22 placed the spline knots at the
  5th/35th/65th/95th age percentiles of the whole analysis cohort. Knot placement is
  label-blind, but it still uses the held-out participants' ages, so it is not fully
  contained in the training fold. The expected effect is small, but the paper should
  report the fully fold-contained version. This script is that version.

METHOD (fixed now; everything not listed is identical to §22 / §9):
  For every training fold: knots = percentiles (5, 35, 65, 95) of the TRAINING-FOLD ages;
  the Harrell rcs basis (age + 2 nonlinear terms, Hmisc norm=2 scaling) is computed for
  the training and test rows from those knots; then the scaler is fitted on the training
  fold only and a logistic regression (max_iter=1000) is fitted, as in hardening.cv_pass.
  Models: A = rcs(age) + sex [+ center for kraemer_center], B = A + GC-IPL, C = GC-IPL only
  (C has no age term and is unchanged from §22).
  20 repeats of patient-grouped stratified 5-fold CV (fold seeds 0..19), per-person mean
  held-out probability; patient-level paired bootstrap (1000, seed 0) for
  delta AUROC = B - A; one-sided permutation p (1000 shuffles of GC-IPL, seed 0, the
  whole per-fold recipe refitted each time).
  PRIMARY: Kraemer (GCIPL_new), n = 372 MS / 98 controls.
  Decision rule (same as §22): robust if the delta AUROC bootstrap CI lower bound is > 0.
  SECONDARY (descriptive): Kraemer + center; Boudriot 2022 (mgcipl); Boudriot 2024 (gcipl).
  The result is compared with §22 and reported whichever way it goes. Nothing else is computed.

Usage:
    python -m neurovision.pipeline.run_incremental_flexible_age_perfold --part {kraemer,kraemer_center,b22,b24} \\
        --kraemer-xlsx K --boudriot-csv B22 --boudriot2024-dir B24
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from neurovision.config import RANDOM_SEED
from neurovision.data.ms_oct_large_reader import AGE_COLUMN, GCIPL_COLUMN, PATIENT_ID_COLUMN, SEX_COLUMN
from neurovision.data.preprocessing import apply_clinical_scaler, fit_clinical_scaler
from neurovision.data.splits import assert_no_patient_leakage
from neurovision.evaluation.metrics import auroc
from neurovision.pipeline.run_incremental_flexible_age import KNOT_PERCENTILES, rcs_basis
from neurovision.pipeline.run_incremental_value_gcipl import BASE_SEED, N_BOOTSTRAP, N_PERMUTATIONS, N_REPEATS
from neurovision.pipeline.run_normative_gcipl_zscore import build_boudriot_cohort, build_kraemer_cohort, complete_cases
from neurovision.stats.bootstrap import bootstrap_ci, bootstrap_metric_difference
from neurovision.stats.hardening import seeded_group_splits
from neurovision.stats.incremental import brier_score

SPLINE_NAMES = ["age_rcs1", "age_rcs2"]


def _with_spline(df: pd.DataFrame, age_col: str, knots: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    basis = rcs_basis(out[age_col].to_numpy(dtype=float), knots)
    for j, n in enumerate(SPLINE_NAMES):
        out[n] = basis[:, j]
    return out


def cv_pass_perfold_spline(df, labels, patient_ids, cols, splits, age_col, knot_log=None):
    """hardening.cv_pass with the rcs basis built from training-fold knots. If `cols`
    contains no spline column the result equals hardening.cv_pass."""
    oof = np.full(len(labels), np.nan)
    uses_spline = any(c in SPLINE_NAMES for c in cols)
    for train_idx, test_idx in splits:
        assert_no_patient_leakage(patient_ids[train_idx], patient_ids[test_idx])
        tr, te = df.iloc[train_idx], df.iloc[test_idx]
        if uses_spline:
            knots = np.nanpercentile(tr[age_col].to_numpy(dtype=float), KNOT_PERCENTILES)
            if knot_log is not None:
                knot_log.append(knots)
            tr, te = _with_spline(tr, age_col, knots), _with_spline(te, age_col, knots)
        scaler = fit_clinical_scaler(tr, cols)
        Xtr, Xte = apply_clinical_scaler(tr, cols, scaler), apply_clinical_scaler(te, cols, scaler)
        model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED).fit(Xtr, labels[train_idx])
        oof[test_idx] = model.predict_proba(Xte)[:, 1]
    return oof


def repeated_oof(df, labels, pids, feature_sets, age_col, n_repeats=N_REPEATS, knot_log=None):
    sums = {k: np.zeros(len(labels)) for k in feature_sets}
    for r in range(n_repeats):
        splits = seeded_group_splits(labels, pids, seed=BASE_SEED + r)
        for k, cols in feature_sets.items():
            oof = cv_pass_perfold_spline(df, labels, pids, cols, splits, age_col,
                                         knot_log if k == "A" else None)
            if np.isnan(oof).any():
                raise ValueError(f"model {k}, repeat {r}: participant never held out")
            sums[k] += oof
    return {k: s / n_repeats for k, s in sums.items()}


def run(name, cohort, value_col, base_covs, pid_col, age_col, n_permutations):
    print(f"\n{'=' * 78}\n{name}\n{'=' * 78}")
    cohort = complete_cases(cohort, value_col, [age_col] + [c for c in base_covs if c not in SPLINE_NAMES])
    cohort = cohort.reset_index(drop=True)
    y = cohort["label"].to_numpy(dtype=int)
    pids = cohort[pid_col].to_numpy()
    print(f"  Analysis cohort: n={len(cohort)} ({int((y == 1).sum())} disease, {int((y == 0).sum())} control)")
    A = [age_col] + SPLINE_NAMES + [c for c in base_covs if c not in SPLINE_NAMES and c != age_col]
    sets = {"A": A, "B": A + [value_col], "C": [value_col]}
    print(f"  A = {' + '.join(A)} (spline knots from each training fold)")
    knot_log: list[np.ndarray] = []
    probs = repeated_oof(cohort, y, pids, sets, age_col, knot_log=knot_log)
    kl = np.array(knot_log)
    print(f"  Training-fold knots over {len(kl)} folds: min {np.round(kl.min(0), 1).tolist()}, "
          f"max {np.round(kl.max(0), 1).tolist()}")
    res = {}
    for m in ("A", "B", "C"):
        ci = bootstrap_ci(auroc, y, probs[m], n_bootstrap=N_BOOTSTRAP, patient_ids=pids, seed=BASE_SEED)
        res[m] = ci["point_estimate"]
        print(f"  AUROC {m}: {ci['point_estimate']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")
    d = bootstrap_metric_difference(auroc, y, probs["B"], probs["A"], n_bootstrap=N_BOOTSTRAP,
                                    patient_ids=pids, seed=BASE_SEED)
    rng = np.random.default_rng(BASE_SEED)
    base_auc = auroc(y, probs["A"])
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        sh = cohort.copy()
        sh[value_col] = rng.permutation(sh[value_col].to_numpy())
        pb = repeated_oof(sh, y, pids, {"B": sets["B"]}, age_col)["B"]
        null[i] = auroc(y, pb) - base_auc
    p = (1 + int((null >= d["point_diff"]).sum())) / (1 + n_permutations)
    print(f"  delta AUROC (B - A): {d['point_diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}], "
          f"excludes 0: {d['excludes_zero']}")
    print(f"  Permutation p (one-sided, {n_permutations} shuffles of {value_col}): {p:.4f} "
          f"(null mean {null.mean():+.3f}, sd {null.std(ddof=1):.3f})")
    bd = bootstrap_metric_difference(brier_score, y, probs["B"], probs["A"], n_bootstrap=N_BOOTSTRAP,
                                     patient_ids=pids, seed=BASE_SEED)
    print(f"  Brier A: {brier_score(y, probs['A']):.4f}  Brier B: {brier_score(y, probs['B']):.4f}  "
          f"B - A: {bd['point_diff']:+.4f} [{bd['ci_low']:+.4f}, {bd['ci_high']:+.4f}]")
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True, choices=["kraemer", "kraemer_center", "b22", "b24"])
    p.add_argument("--kraemer-xlsx", type=Path)
    p.add_argument("--boudriot-csv", type=Path)
    p.add_argument("--boudriot2024-dir", type=Path)
    p.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS)
    a = p.parse_args()
    print(f"[run_incremental_flexible_age_perfold] part={a.part}, {a.n_permutations} permutations")
    if a.part.startswith("kraemer"):
        k, k_ext = build_kraemer_cohort(a.kraemer_xlsx)
        covs = [SEX_COLUMN] + ([c for c in k_ext if c.startswith("center_")] if a.part == "kraemer_center" else [])
        name = ("SECONDARY Kraemer, rcs(age) + sex + center" if a.part == "kraemer_center"
                else "PRIMARY Kraemer, rcs(age) + sex")
        d = run(name, k, GCIPL_COLUMN, covs, PATIENT_ID_COLUMN, AGE_COLUMN, a.n_permutations)
    elif a.part == "b22":
        b, _ = build_boudriot_cohort(a.boudriot_csv)
        d = run("SECONDARY Boudriot 2022, rcs(age) + sex", b, "mgcipl", ["is_female"], "id", "age", a.n_permutations)
    else:
        from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import load_cohort
        b = load_cohort(a.boudriot2024_dir)
        d = run("SECONDARY Boudriot 2024, rcs(age) + sex", b, "gcipl", ["is_female"], "id", "age", a.n_permutations)
    if a.part == "kraemer":
        print(f"\n  Decision rule (pre-specified): delta CI lower bound > 0 -> "
              f"{'ROBUST' if d['ci_low'] > 0 else 'NOT robust'} "
              f"(delta {d['point_diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}])")


if __name__ == "__main__":
    main()
