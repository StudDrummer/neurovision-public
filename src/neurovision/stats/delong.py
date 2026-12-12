"""
DeLong's test for comparing two correlated ROC AUCs (DeLong et al. 1988).

This is THE test the Statistical Analysis Plan specifies for the primary
comparison (clinical-only vs. clinical+retina model). "Correlated" matters
here: both models are evaluated on the SAME held-out patients, so a plain
two-sample test would be wrong — DeLong's test accounts for that
correlation via the structure of its covariance estimate.

Implementation follows the fast O(n log n) formulation (Sun & Xu, 2014,
"Fast Implementation of DeLong's Algorithm"), which is the standard,
widely-used approach.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Midranks, handling ties (required by the DeLong covariance formula)."""
    order = np.argsort(x, kind="mergesort")
    ranked = np.empty(len(x))
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j < len(x) - 1 and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranked[i : j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    out = np.empty(len(x))
    out[order] = ranked
    return out


def _fast_delong_variance(predictions: np.ndarray, labels: np.ndarray):
    """
    predictions: (n_models, n_samples) array of predicted scores.
    labels: (n_samples,) binary array.
    Returns (auc per model, covariance matrix between models' AUCs).
    """
    pos = predictions[:, labels == 1]
    neg = predictions[:, labels == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = predictions.shape[0]

    # IMPORTANT: tz must rank the label-GROUPED concatenation [pos, neg],
    # not `predictions` in its original (arbitrary) order. The slices
    # tz[:, :m] / tz[:, m:] below assume the first m entries are the
    # positive class - that's only true after this explicit regrouping.
    grouped = np.concatenate([pos, neg], axis=1)

    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _compute_midrank(pos[r])
        ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(grouped[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)

    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, np.atleast_2d(delongcov)


def delong_roc_test(
    labels: np.ndarray,
    scores_model_a: np.ndarray,
    scores_model_b: np.ndarray,
) -> dict:
    """
    Two-sided DeLong test for H0: AUC(model_a) == AUC(model_b), on the
    SAME set of patients/labels (paired design — e.g. clinical-only vs.
    clinical+retina evaluated on the same held-out fold).
    """
    labels = np.asarray(labels)
    predictions = np.vstack([scores_model_a, scores_model_b])
    aucs, cov = _fast_delong_variance(predictions, labels)

    auc_diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        # Degenerate case (e.g. identical predictions) — report exactly that.
        return {
            "auc_a": float(aucs[0]),
            "auc_b": float(aucs[1]),
            "auc_diff": float(auc_diff),
            "z": 0.0,
            "p_value": 1.0,
            "note": "Non-positive variance estimate (predictions likely near-identical).",
        }
    z = auc_diff / np.sqrt(var)
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "auc_diff": float(auc_diff),
        "z": float(z),
        "p_value": float(p_value),
    }
