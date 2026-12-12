"""Incremental-value helpers: does adding one feature (GC-IPL) to a
covariate-only logistic model improve held-out discrimination?

Both models are always scored on the IDENTICAL patient-grouped folds, so
their out-of-fold predictions are paired person by person and the
difference can be bootstrapped jointly (stats/bootstrap.
bootstrap_metric_difference) and permutation-tested by shuffling only the
added feature.

Used by pipeline/run_incremental_value_gcipl.py. Kept in the library (not
the pipeline script) so the maths is unit-tested.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from neurovision.evaluation.metrics import auroc
from neurovision.stats.hardening import cv_pass, seeded_group_splits


def brier_score(labels: np.ndarray, probs: np.ndarray) -> float:
    """Mean squared error of predicted probabilities (lower = better)."""
    return float(np.mean((np.asarray(probs, dtype=float) - np.asarray(labels, dtype=float)) ** 2))


def repeated_oof_probabilities(
    df: pd.DataFrame,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    feature_sets: dict[str, list[str]],
    n_repeats: int = 20,
    base_seed: int = 0,
) -> dict[str, np.ndarray]:
    """
    For each repeat r (fold seed base_seed + r), build ONE set of
    patient-grouped stratified folds and fit every model in `feature_sets`
    on those same folds (scaler and logistic fit on the training fold only,
    via hardening.cv_pass). Returns {model name: per-person mean
    out-of-fold probability across the n_repeats repeats}. Every person is
    held out exactly once per repeat, so each mean is over n_repeats
    genuinely held-out predictions.
    """
    sums = {name: np.zeros(len(labels)) for name in feature_sets}
    for r in range(n_repeats):
        splits = seeded_group_splits(labels, patient_ids, seed=base_seed + r)
        for name, cols in feature_sets.items():
            _, oof = cv_pass(df, labels, patient_ids, cols, splits)
            if np.isnan(oof).any():
                raise ValueError(f"model {name!r}, repeat {r}: some participant was never held out")
            sums[name] += oof
    return {name: s / n_repeats for name, s in sums.items()}


def permutation_delta_auroc(
    df: pd.DataFrame,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    base_cols: list[str],
    added_col: str,
    observed_delta: float,
    base_probs: np.ndarray,
    n_permutations: int = 1000,
    n_repeats: int = 20,
    base_seed: int = 0,
) -> dict:
    """
    Null distribution for delta AUROC = AUROC(base + added) - AUROC(base).
    Each permutation shuffles ONLY `added_col` across participants (labels
    and base covariates untouched), refits the augmented model with the
    identical repeated-CV recipe, and recomputes the delta against the
    unchanged base-model predictions `base_probs`. One-sided p (the
    hypothesis is that the added feature helps):
        p = (1 + #{null delta >= observed}) / (1 + n_permutations).
    """
    rng = np.random.default_rng(base_seed)
    base_auc = auroc(labels, base_probs)
    aug_cols = base_cols + [added_col]
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = df.copy()
        shuffled[added_col] = rng.permutation(shuffled[added_col].to_numpy())
        probs = repeated_oof_probabilities(
            shuffled, labels, patient_ids, {"aug": aug_cols}, n_repeats=n_repeats, base_seed=base_seed,
        )["aug"]
        null[i] = auroc(labels, probs) - base_auc
    p = (1 + int((null >= observed_delta).sum())) / (1 + n_permutations)
    return {"p_value": float(p), "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
            "n_permutations": int(n_permutations)}


def conditional_permutation_delta_auroc(
    df: pd.DataFrame,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    base_cols: list[str],
    added_col: str,
    observed_delta: float,
    base_probs: np.ndarray,
    n_permutations: int = 1000,
    n_repeats: int = 20,
    base_seed: int = 0,
) -> dict:
    """
    Freedman-Lane version of permutation_delta_auroc. The marginal shuffle
    there also breaks the added feature's correlation with the base
    covariates, so it tests unconditional independence. Here the added
    feature is regressed on the base covariates (OLS with intercept, full
    sample; no labels are used), and only the RESIDUALS are shuffled:
        added* = fitted + permuted(residuals)
    This keeps the feature-covariate relationship intact, so the null is
    "no information about the label beyond the covariates". Everything else
    (identical folds, refit of the augmented model, one-sided p) is as in
    permutation_delta_auroc.
    """
    rng = np.random.default_rng(base_seed)
    base_auc = auroc(labels, base_probs)
    aug_cols = base_cols + [added_col]
    X = np.column_stack([np.ones(len(df)), df[base_cols].to_numpy(dtype=float)])
    y = df[added_col].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    resid = y - fitted
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = df.copy()
        shuffled[added_col] = fitted + rng.permutation(resid)
        probs = repeated_oof_probabilities(
            shuffled, labels, patient_ids, {"aug": aug_cols}, n_repeats=n_repeats, base_seed=base_seed,
        )["aug"]
        null[i] = auroc(labels, probs) - base_auc
    p = (1 + int((null >= observed_delta).sum())) / (1 + n_permutations)
    return {"p_value": float(p), "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
            "n_permutations": int(n_permutations), "r2_added_on_base": float(1 - resid.var() / y.var())}


def refit_bootstrap_auroc(
    df: pd.DataFrame,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    feature_sets: dict[str, list[str]],
    delta_pairs: list[tuple[str, str]] | None = None,
    n_bootstrap: int = 1000,
    n_repeats: int = 5,
    seed: int = 0,
) -> dict:
    """
    Bootstrap that refits the whole cross-validation, unlike stats/bootstrap.
    bootstrap_ci, which resamples one fixed set of held-out predictions. Each
    resample draws participants with replacement (rng seeded by `seed`),
    keeps every copy of a participant in the same fold (groups are the
    ORIGINAL patient ids, so a person is never in both training and test),
    reruns repeated_oof_probabilities with n_repeats repeats (fold seeds
    b*n_repeats .. b*n_repeats+n_repeats-1 for resample b), and records the
    AUROC of each model and of each (augmented, base) delta. A resample is
    skipped (counted in n_failed) if it has one class or any fold fit fails.
    Returns {name: {ci_low, ci_high, mean, n_valid}} with percentile 95% CIs.
    """
    delta_pairs = delta_pairs or []
    rng = np.random.default_rng(seed)
    unique_ids = pd.unique(patient_ids)
    rows_by_id = {pid: np.flatnonzero(patient_ids == pid) for pid in unique_ids}
    stats = {name: [] for name in feature_sets}
    stats.update({f"{a}-{b}": [] for a, b in delta_pairs})
    n_failed = 0
    for b in range(n_bootstrap):
        draw = rng.choice(unique_ids, size=len(unique_ids), replace=True)
        idx = np.concatenate([rows_by_id[pid] for pid in draw])
        y = labels[idx]
        if len(np.unique(y)) < 2:
            n_failed += 1
            continue
        try:
            probs = repeated_oof_probabilities(df.iloc[idx].reset_index(drop=True), y, patient_ids[idx],
                                               feature_sets, n_repeats=n_repeats, base_seed=b * n_repeats)
        except ValueError:
            n_failed += 1
            continue
        aucs = {name: auroc(y, p) for name, p in probs.items()}
        for name, v in aucs.items():
            stats[name].append(v)
        for a, c in delta_pairs:
            stats[f"{a}-{c}"].append(aucs[a] - aucs[c])
    out = {}
    for name, vals in stats.items():
        v = np.asarray(vals)
        out[name] = {"ci_low": float(np.percentile(v, 2.5)), "ci_high": float(np.percentile(v, 97.5)),
                     "mean": float(v.mean()), "n_valid": int(len(v))}
    out["n_failed"] = n_failed
    return out
