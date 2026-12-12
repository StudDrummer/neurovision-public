"""Thin, consistent wrappers around metric implementations used everywhere else."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def c_index(duration: np.ndarray, event: np.ndarray, risk_scores: np.ndarray) -> float:
    """Concordance index for survival predictions. Higher risk score = higher predicted hazard."""
    return float(concordance_index(duration, -np.asarray(risk_scores), event))


def calibration_table(labels: np.ndarray, predicted_probs: np.ndarray, n_bins: int = 5) -> pd.DataFrame:
    """
    Bin predictions into `n_bins` quantile groups and compare mean
    predicted probability to observed event rate per bin — the basic
    building block for a calibration plot (Research Blueprint Part I,
    Section 13: "Among people predicted 20% risk, do ~20% actually convert?").

    Uses RANK-based quantile binning, not raw-value quantile binning.
    This matters for a real, previously-silent bug: with many tied
    predicted values (e.g. a small-N model producing few distinct risk
    scores), plain `pd.qcut` on the raw values doesn't raise an error at
    all - it silently returns all-NaN bin assignments, which then vanish
    entirely from the output via groupby, producing an empty table with
    zero warning. Binning by rank instead guarantees valid, non-degenerate
    bins regardless of how many ties are present.
    """
    df = pd.DataFrame({"label": labels, "predicted": predicted_probs})
    n_bins_used = min(n_bins, df["predicted"].nunique())
    if n_bins_used < 1:
        n_bins_used = 1
    df["bin"] = pd.qcut(df["predicted"].rank(method="first"), q=n_bins_used, duplicates="drop")
    summary = (
        df.groupby("bin", observed=True)
        .agg(mean_predicted=("predicted", "mean"), observed_rate=("label", "mean"), n=("label", "size"))
        .reset_index()
    )
    return summary
