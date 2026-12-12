"""Small-sample standardized-difference effect sizes, for comparing the
same biomarker across cohorts that differ in device/segmentation method
(no raw-unit comparison is meaningful across them)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def hedges_g(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Hedges' g (bias-corrected Cohen's d) for group_a vs. group_b:
    (mean_a - mean_b) / pooled_sd, times the small-sample correction
    factor J = 1 - 3/(4*(n_a+n_b-2) - 1) (Hedges & Olkin, 1985)."""
    a, b = np.asarray(group_a, dtype=float), np.asarray(group_b, dtype=float)
    n_a, n_b = len(a), len(b)
    pooled_sd = np.sqrt(((n_a - 1) * a.var(ddof=1) + (n_b - 1) * b.var(ddof=1)) / (n_a + n_b - 2))
    d = (a.mean() - b.mean()) / pooled_sd
    j = 1 - 3 / (4 * (n_a + n_b - 2) - 1)
    return float(d * j)


def hedges_g_metric(labels: np.ndarray, scores: np.ndarray) -> float:
    """hedges_g wrapped as a (labels, scores) metric_fn, for direct reuse
    with stats/bootstrap.py's bootstrap_ci (label==1 vs. label==0)."""
    labels = np.asarray(labels)
    return hedges_g(scores[labels == 1], scores[labels == 0])


def age_adjusted_standardized_difference(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    age_col: str,
) -> dict:
    """Standardized difference in `value_col` between group_col==1 and
    group_col==0, adjusted for age: z-score both value_col and age_col,
    then fit OLS z(value) ~ group + z(age). The group coefficient is the
    adjusted difference in SD units of value_col -- directly comparable
    to hedges_g's unadjusted SD-unit effect size. Complete-case on all
    three columns; raises if group_col has fewer than 2 levels after
    dropping NaNs (nothing to compare)."""
    sub = df[[value_col, group_col, age_col]].dropna()
    n = len(sub)
    if sub[group_col].nunique() < 2:
        raise ValueError(f"'{group_col}' has fewer than 2 levels after dropping NaNs (n={n}) -- cannot fit.")

    value_z = (sub[value_col] - sub[value_col].mean()) / sub[value_col].std()
    age_z = (sub[age_col] - sub[age_col].mean()) / sub[age_col].std()
    X = sm.add_constant(pd.DataFrame({group_col: sub[group_col].values, "age_z": age_z.values}, index=sub.index))
    model = sm.OLS(value_z, X).fit()

    ci_low, ci_high = model.conf_int().loc[group_col]
    return {
        "std_diff": float(model.params[group_col]),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(model.pvalues[group_col]),
        "n": n,
    }
