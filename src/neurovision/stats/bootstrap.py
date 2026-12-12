"""Generic patient-level bootstrap for confidence intervals on any metric."""
from __future__ import annotations

from typing import Callable

import numpy as np

from neurovision.config import N_BOOTSTRAP, RANDOM_SEED


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    labels: np.ndarray,
    scores: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    ci: float = 0.95,
    seed: int = RANDOM_SEED,
    patient_ids: np.ndarray | None = None,
) -> dict:
    """
    Resample WITH replacement at the patient level (not the row level) if
    `patient_ids` is given — required whenever a patient contributes more
    than one row (e.g. multiple OCT slices), or the bootstrap will treat
    correlated slices as independent and understate the true CI width.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    point_estimate = metric_fn(labels, scores)

    boot_values = []
    if patient_ids is not None:
        unique_ids = np.unique(patient_ids)
        for _ in range(n_bootstrap):
            sampled_ids = rng.choice(unique_ids, size=len(unique_ids), replace=True)
            idx = np.concatenate([np.where(patient_ids == pid)[0] for pid in sampled_ids])
            if len(np.unique(labels[idx])) < 2:
                continue
            boot_values.append(metric_fn(labels[idx], scores[idx]))
    else:
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, n)
            if len(np.unique(labels[idx])) < 2:
                continue
            boot_values.append(metric_fn(labels[idx], scores[idx]))

    boot_values = np.array(boot_values)
    alpha = (1 - ci) / 2
    lower, upper = np.quantile(boot_values, [alpha, 1 - alpha])
    return {
        "point_estimate": float(point_estimate),
        "ci_low": float(lower),
        "ci_high": float(upper),
        "n_bootstrap_valid": int(len(boot_values)),
        "ci_level": ci,
    }


def bootstrap_metric_difference(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    ci: float = 0.95,
    seed: int = RANDOM_SEED,
    patient_ids: np.ndarray | None = None,
) -> dict:
    """
    Bootstrap CI on (metric(model_a) - metric(model_b)), resampled jointly
    so the paired correlation between the two models' scores (same
    patients) is preserved — mirrors what DeLong's test does analytically,
    as a non-parametric cross-check.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    point_diff = metric_fn(labels, scores_a) - metric_fn(labels, scores_b)

    diffs = []
    if patient_ids is not None:
        unique_ids = np.unique(patient_ids)
        for _ in range(n_bootstrap):
            sampled_ids = rng.choice(unique_ids, size=len(unique_ids), replace=True)
            idx = np.concatenate([np.where(patient_ids == pid)[0] for pid in sampled_ids])
            if len(np.unique(labels[idx])) < 2:
                continue
            diffs.append(metric_fn(labels[idx], scores_a[idx]) - metric_fn(labels[idx], scores_b[idx]))
    else:
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, n)
            if len(np.unique(labels[idx])) < 2:
                continue
            diffs.append(metric_fn(labels[idx], scores_a[idx]) - metric_fn(labels[idx], scores_b[idx]))

    diffs = np.array(diffs)
    alpha = (1 - ci) / 2
    lower, upper = np.quantile(diffs, [alpha, 1 - alpha])
    return {
        "point_diff": float(point_diff),
        "ci_low": float(lower),
        "ci_high": float(upper),
        "excludes_zero": bool(lower > 0 or upper < 0),
        "n_bootstrap_valid": int(len(diffs)),
    }
