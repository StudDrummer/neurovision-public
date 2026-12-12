"""
Negative controls (Research Blueprint Part I, Section 14).

Two checks every trained model in this project should pass before its
result is trusted:
  1. Label permutation: shuffle the outcome and re-fit/re-evaluate. A
     model that still "predicts" well on shuffled labels indicates a
     leakage bug, not real signal — performance should collapse to
     roughly chance (AUROC ~ 0.5).
  2. Confounder-stripped refit: does performance survive when an obvious
     shortcut (e.g. imaging site, camera model, or even just age) is
     removed from the inputs? If performance depends entirely on a
     confounder, that's a finding worth knowing before a judge asks about it.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from neurovision.config import RANDOM_SEED


def label_permutation_test(
    fit_fn: Callable[[pd.DataFrame], object],
    predict_fn: Callable[[object, pd.DataFrame], np.ndarray],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    outcome_col: str,
    n_permutations: int = 20,
    seed: int = RANDOM_SEED,
) -> dict:
    """
    Fit `n_permutations` models on TRAIN data with the outcome column
    shuffled, evaluate each on the real (unshuffled) TEST outcome, and
    report the resulting AUROC distribution. Expect it to center near 0.5;
    if it doesn't, something in fit_fn/predict_fn is leaking the true
    label into training some other way.
    """
    rng = np.random.default_rng(seed)
    permuted_aucs = []
    for _ in range(n_permutations):
        shuffled_train = train_df.copy()
        shuffled_train[outcome_col] = rng.permutation(shuffled_train[outcome_col].values)
        model = fit_fn(shuffled_train)
        preds = predict_fn(model, test_df)
        if test_df[outcome_col].nunique() < 2:
            continue
        permuted_aucs.append(roc_auc_score(test_df[outcome_col], preds))

    arr = np.array(permuted_aucs)
    return {
        "mean_auc_under_permutation": float(arr.mean()),
        "std_auc_under_permutation": float(arr.std()),
        "n_permutations": int(len(arr)),
        "collapsed_to_chance": bool(abs(arr.mean() - 0.5) < 0.10),
    }


def confounder_stripped_refit(
    fit_fn: Callable[[pd.DataFrame, list[str]], object],
    predict_fn: Callable[[object, pd.DataFrame], np.ndarray],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_covariates: list[str],
    confounders_to_strip: list[str],
    outcome_col: str,
) -> dict:
    """
    Compare AUROC with vs. without `confounders_to_strip` in the
    covariate list. A large drop when stripping a confounder suggests the
    model was leaning heavily on it rather than on retinal/disease signal.
    """
    stripped_covariates = [c for c in full_covariates if c not in confounders_to_strip]

    model_full = fit_fn(train_df, full_covariates)
    model_stripped = fit_fn(train_df, stripped_covariates)

    auc_full = roc_auc_score(test_df[outcome_col], predict_fn(model_full, test_df))
    auc_stripped = roc_auc_score(test_df[outcome_col], predict_fn(model_stripped, test_df))

    return {
        "auc_with_confounders": float(auc_full),
        "auc_without_confounders": float(auc_stripped),
        "auc_drop": float(auc_full - auc_stripped),
        "stripped_covariates_removed": confounders_to_strip,
    }
