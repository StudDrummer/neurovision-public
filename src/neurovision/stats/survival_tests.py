"""
Survival-specific significance tests, wrapping `lifelines` rather than
reimplementing well-established survival statistics from scratch.
"""
from __future__ import annotations

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index


def logrank_between_groups(
    df: pd.DataFrame,
    group_col: str,
    duration_col: str = "time_to_event_years",
    event_col: str = "converted_to_ad",
) -> dict:
    """
    Compare conversion-free survival between two groups (e.g. high vs.
    low predicted-risk tertile from a fitted model) via the log-rank test.
    """
    groups = df[group_col].unique()
    if len(groups) != 2:
        raise ValueError(f"logrank_between_groups expects exactly 2 groups, got {len(groups)}: {groups}")
    g0, g1 = df[df[group_col] == groups[0]], df[df[group_col] == groups[1]]
    result = logrank_test(
        g0[duration_col], g1[duration_col], event_observed_A=g0[event_col], event_observed_B=g1[event_col]
    )
    return {"test_statistic": float(result.test_statistic), "p_value": float(result.p_value)}


def nested_cox_likelihood_ratio_test(
    df: pd.DataFrame,
    reduced_covariates: list[str],
    full_covariates: list[str],
    duration_col: str = "time_to_event_years",
    event_col: str = "converted_to_ad",
    penalizer: float = 0.1,
) -> dict:
    """
    Likelihood-ratio test comparing a REDUCED Cox model (e.g. clinical
    only) against a FULL nested model (e.g. clinical + retinal features).
    `full_covariates` must be a superset of `reduced_covariates` — this is
    the model comparison the Statistical Analysis Plan's primary
    hypothesis test is actually built on for the survival framework.
    """
    if not set(reduced_covariates).issubset(full_covariates):
        raise ValueError("full_covariates must be a superset of reduced_covariates for a valid LRT.")

    reduced = CoxPHFitter(penalizer=penalizer)
    reduced.fit(df[reduced_covariates + [duration_col, event_col]], duration_col=duration_col, event_col=event_col)

    full = CoxPHFitter(penalizer=penalizer)
    full.fit(df[full_covariates + [duration_col, event_col]], duration_col=duration_col, event_col=event_col)

    lr_stat = 2 * (full.log_likelihood_ - reduced.log_likelihood_)
    df_diff = len(full_covariates) - len(reduced_covariates)
    from scipy.stats import chi2

    p_value = float(chi2.sf(lr_stat, df_diff)) if df_diff > 0 else float("nan")

    return {
        "reduced_log_likelihood": float(reduced.log_likelihood_),
        "full_log_likelihood": float(full.log_likelihood_),
        "reduced_concordance": float(reduced.concordance_index_),
        "full_concordance": float(full.concordance_index_),
        "lr_statistic": float(lr_stat),
        "df_diff": int(df_diff),
        "p_value": p_value,
    }


def concordance_index_delta(
    duration: pd.Series,
    event: pd.Series,
    risk_scores_a: pd.Series,
    risk_scores_b: pd.Series,
) -> dict:
    """Raw C-index for two competing risk-score vectors on the same patients."""
    c_a = concordance_index(duration, -risk_scores_a, event)
    c_b = concordance_index(duration, -risk_scores_b, event)
    return {"c_index_a": float(c_a), "c_index_b": float(c_b), "delta": float(c_a - c_b)}
