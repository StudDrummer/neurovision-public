"""Small-N statistical hardening helpers: analytic minimum-detectable effect
sizes, family-wise p-value adjustment, and repeated patient-grouped CV with
varied fold seeds.

Used by pipeline/run_ms_stats_hardening.py. Kept in the library (not the
pipeline script) so the maths is unit-tested.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from neurovision.config import N_CV_FOLDS, RANDOM_SEED
from neurovision.data.preprocessing import apply_clinical_scaler, fit_clinical_scaler
from neurovision.data.splits import assert_no_patient_leakage
from neurovision.evaluation.metrics import auroc


def min_detectable_correlation(n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest |r| detectable at `power` by a two-sided test of rho=0 at
    `alpha`, via the Fisher z approximation: r = tanh((z_{1-a/2} + z_power) / sqrt(n-3))."""
    if n <= 3:
        return float("nan")
    return float(np.tanh((norm.ppf(1 - alpha / 2) + norm.ppf(power)) / np.sqrt(n - 3)))


def _hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return float(np.sqrt(var))


def min_detectable_auroc(n_pos: int, n_neg: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest true AUROC (> 0.5) detectable at `power` by a two-sided test
    of AUROC=0.5 (equivalently Mann-Whitney) at `alpha`.

    Normal approximation: the null SE is sqrt((n1+n2+1)/(12 n1 n2)); the
    alternative SE is Hanley & McNeil (1982). Solves
        A - 0.5 = z_{1-a/2} * SE0 + z_power * SE1(A).
    Returns the effect as an AUROC > 0.5 (a true AUROC < 0.5 is symmetric:
    use 1 - result)."""
    if n_pos < 2 or n_neg < 2:
        return float("nan")
    se0 = np.sqrt((n_pos + n_neg + 1) / (12 * n_pos * n_neg))
    z_a, z_b = norm.ppf(1 - alpha / 2), norm.ppf(power)

    def gap(a: float) -> float:
        return (a - 0.5) - (z_a * se0 + z_b * _hanley_mcneil_se(a, n_pos, n_neg))

    hi = 1 - 1e-9
    if gap(hi) < 0:
        return float("nan")
    return float(brentq(gap, 0.5 + 1e-9, hi))


def adjust_pvalues(pvals: Sequence[float], method: str) -> np.ndarray:
    """Family-wise adjusted p-values (method: 'holm' or 'bonferroni')."""
    return multipletests(np.asarray(pvals, dtype=float), alpha=0.05, method=method)[1]


def cv_pass(
    feature_df: pd.DataFrame,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    feature_cols: list[str],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    seed: int = RANDOM_SEED,
) -> tuple[list[float], np.ndarray]:
    """One logistic-regression pass over `splits`, with the scaler fit on the
    training fold only (same recipe as run_ms_oct_layer_thickness_test).
    Returns (per-fold AUROCs, out-of-fold scores aligned to rows). Test folds
    with a single class are skipped, as in the existing pipeline."""
    oof = np.full(len(labels), np.nan)
    fold_aucs = []
    for train_idx, test_idx in splits:
        assert_no_patient_leakage(patient_ids[train_idx], patient_ids[test_idx])
        train_df, test_df = feature_df.iloc[train_idx], feature_df.iloc[test_idx]
        scaler = fit_clinical_scaler(train_df, feature_cols)
        X_train = apply_clinical_scaler(train_df, feature_cols, scaler)
        X_test = apply_clinical_scaler(test_df, feature_cols, scaler)
        model = LogisticRegression(max_iter=1000, random_state=seed).fit(X_train, labels[train_idx])
        preds = model.predict_proba(X_test)[:, 1]
        oof[test_idx] = preds
        if len(np.unique(labels[test_idx])) < 2:
            continue
        fold_aucs.append(auroc(labels[test_idx], preds))
    return fold_aucs, oof


def seeded_group_splits(labels: np.ndarray, patient_ids: np.ndarray, seed: int, n_folds: int = N_CV_FOLDS):
    """Shuffled, label-stratified, patient-grouped folds for a given seed."""
    n_folds = min(n_folds, len(np.unique(patient_ids)))
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels, groups=patient_ids))


def repeated_cv_summary(
    feature_df: pd.DataFrame,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    feature_cols: list[str],
    n_repeats: int = 100,
    base_seed: int = 0,
    pooled_metric_fn: Callable[[np.ndarray, np.ndarray], float] = auroc,
) -> dict:
    """Repeat patient-grouped k-fold CV `n_repeats` times with different fold
    seeds (base_seed .. base_seed+n_repeats-1). Per repeat records the mean
    fold AUROC and the pooled out-of-fold AUROC; returns mean/SD/min/max of
    each across repeats. The SD reflects fold-assignment variability only,
    NOT sampling uncertainty from the finite patient sample."""
    mean_fold, pooled = [], []
    for r in range(n_repeats):
        splits = seeded_group_splits(labels, patient_ids, seed=base_seed + r)
        fold_aucs, oof = cv_pass(feature_df, labels, patient_ids, feature_cols, splits)
        if fold_aucs:
            mean_fold.append(float(np.mean(fold_aucs)))
        if not np.isnan(oof).any():
            pooled.append(float(pooled_metric_fn(labels, oof)))

    def summarize(vals: list[float]) -> dict:
        a = np.asarray(vals)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else float("nan"),
                "min": float(a.min()), "max": float(a.max()), "n": int(len(a))}

    return {"mean_fold_auroc": summarize(mean_fold), "pooled_oof_auroc": summarize(pooled)}


def cv_pass_pca_logreg(
    embeddings: np.ndarray,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    n_components: int = 5,
    seed: int = RANDOM_SEED,
) -> tuple[list[float], np.ndarray]:
    """
    One StandardScaler + PCA(<=n_components) + L2 logistic-regression pass
    over `splits`, for high-dimensional embedding features (e.g. frozen
    RETFound embeddings) rather than the handful of named clinical columns
    cv_pass() takes. The scaler AND the PCA are both fit on the TRAINING
    fold only (same train-only-fit discipline as cv_pass's clinical
    scaler) -- fitting either on the full dataset would leak held-out
    structure into the reduced components. n_components is clipped to the
    smaller of the requested value, (n_train - 1), and the embedding
    dimensionality, since PCA cannot produce more components than that.
    Returns (per-fold AUROCs, out-of-fold scores aligned to rows), same
    contract as cv_pass.
    """
    oof = np.full(len(labels), np.nan)
    fold_aucs = []
    for train_idx, test_idx in splits:
        assert_no_patient_leakage(patient_ids[train_idx], patient_ids[test_idx])
        X_train_raw, X_test_raw = embeddings[train_idx], embeddings[test_idx]

        scaler = StandardScaler().fit(X_train_raw)
        X_train_scaled = scaler.transform(X_train_raw)
        X_test_scaled = scaler.transform(X_test_raw)

        n_comp = min(n_components, X_train_scaled.shape[0] - 1, X_train_scaled.shape[1])
        pca = PCA(n_components=n_comp, random_state=seed).fit(X_train_scaled)
        X_train = pca.transform(X_train_scaled)
        X_test = pca.transform(X_test_scaled)

        # sklearn's LogisticRegression defaults to L2 regularization already
        # (passing penalty="l2" explicitly triggers a FutureWarning on
        # sklearn>=1.8, which deprecated the param in favor of l1_ratio/C) --
        # this IS the L2 logistic regression the task calls for, just via
        # the default rather than a now-deprecated explicit kwarg.
        model = LogisticRegression(max_iter=1000, random_state=seed)
        model.fit(X_train, labels[train_idx])
        preds = model.predict_proba(X_test)[:, 1]
        oof[test_idx] = preds
        if len(np.unique(labels[test_idx])) < 2:
            continue
        fold_aucs.append(auroc(labels[test_idx], preds))
    return fold_aucs, oof


def repeated_pca_logreg_cv_summary(
    embeddings: np.ndarray,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    n_repeats: int = 20,
    base_seed: int = 0,
    n_folds: int = N_CV_FOLDS,
    n_components: int = 5,
    pooled_metric_fn: Callable[[np.ndarray, np.ndarray], float] = auroc,
) -> dict:
    """
    Same repeated-CV-with-varied-fold-seeds design as repeated_cv_summary
    (see that function's docstring for what the SD does and doesn't
    capture), using cv_pass_pca_logreg instead of cv_pass -- i.e. for
    embedding features that need a per-fold PCA step rather than a
    handful of named clinical columns.
    """
    mean_fold, pooled = [], []
    for r in range(n_repeats):
        splits = seeded_group_splits(labels, patient_ids, seed=base_seed + r, n_folds=n_folds)
        fold_aucs, oof = cv_pass_pca_logreg(
            embeddings, labels, patient_ids, splits, n_components=n_components, seed=base_seed + r,
        )
        if fold_aucs:
            mean_fold.append(float(np.mean(fold_aucs)))
        if not np.isnan(oof).any():
            pooled.append(float(pooled_metric_fn(labels, oof)))

    def summarize(vals: list[float]) -> dict:
        a = np.asarray(vals)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else float("nan"),
                "min": float(a.min()), "max": float(a.max()), "n": int(len(a))}

    return {"mean_fold_auroc": summarize(mean_fold), "pooled_oof_auroc": summarize(pooled)}
