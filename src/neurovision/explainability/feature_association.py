"""
Convert a saliency map into a testable biological hypothesis.

Research Blueprint Part I, Section 9: "AI interpretation is not biological
discovery on its own." This module is where that discipline is enforced
in code: it takes a saliency-derived scalar feature (e.g. vessel density
computed only within the top-salient region) and tests its association
with the outcome using logistic regression ADJUSTED for confounders,
rather than reporting a raw correlation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from neurovision.config import CONFOUNDERS


def masked_region_features(image: np.ndarray, mask: np.ndarray) -> dict:
    """Basic intensity statistics computed only within the salient region."""
    region_pixels = image[mask]
    if region_pixels.size == 0:
        return {"region_mean_intensity": np.nan, "region_std_intensity": np.nan}
    return {
        "region_mean_intensity": float(region_pixels.mean()),
        "region_std_intensity": float(region_pixels.std()),
    }


def adjusted_association_test(
    df: pd.DataFrame,
    feature_col: str,
    outcome_col: str = "label",
    confounders: list[str] | None = None,
    standardize: bool = True,
) -> dict:
    """
    Fit outcome ~ feature + confounders via logistic regression and return
    the feature's adjusted odds ratio, 95% CI, and p-value.

    This is deliberately a simple, transparent GLM rather than anything
    fancier — for an N in the tens to hundreds, an interpretable adjusted
    logistic regression is both more defensible to a judge and less prone
    to its own overfitting than a complex adjustment model would be.

    `standardize=True` (default) z-scores every continuous covariate
    before fitting, so the reported odds ratio is "per 1-SD increase,"
    not "per 1-unit increase." This matters a lot here: a feature like
    mean pixel intensity naturally only ranges over ~0.05, so a per-unit
    OR is either astronomically large or astronomically small regardless
    of whether the underlying fit is any good. Per-SD odds ratios are
    the standard, comparable way to report this in the literature.
    """
    confounders = [c for c in CONFOUNDERS if c in df.columns] if confounders is None else confounders
    cols = [feature_col] + confounders
    sub = df[cols + [outcome_col]].dropna().copy()
    if sub[outcome_col].nunique() < 2:
        raise ValueError(f"Outcome column '{outcome_col}' has fewer than 2 classes after dropping NaNs.")

    # A zero-variance CONFOUNDER (e.g. a comorbidity with zero cases in
    # this particular cohort, confirmed real for the schizophrenia-OCT
    # dataset's t1d column) is NOT auto-dropped by statsmodels -- fitting
    # sm.Logit with a constant column present raises LinAlgError: Singular
    # matrix (confirmed directly; an earlier version of this function
    # assumed statsmodels handled this gracefully, which it does not).
    # Drop it from the design matrix here instead, reporting it in
    # dropped_constant_confounders so the caller can see WHY the model
    # effectively adjusted for fewer covariates than requested. feature_col
    # itself is never silently dropped this way -- if THAT has zero
    # variance, the whole analysis is meaningless, so it raises instead.
    dropped_constant_confounders = []
    for c in cols:
        std = sub[c].std()
        if std <= 1e-8:
            if c == feature_col:
                raise ValueError(f"feature_col '{feature_col}' has zero variance in this data (n={len(sub)}) -- cannot fit.")
            dropped_constant_confounders.append(c)
        elif standardize:
            sub[c] = (sub[c] - sub[c].mean()) / std
    fit_cols = [c for c in cols if c not in dropped_constant_confounders]

    X = sm.add_constant(sub[fit_cols])
    y = sub[outcome_col]
    # method="bfgs" (not statsmodels' default Newton-Raphson): confirmed
    # directly on real data with 8 confounders (schizophrenia-OCT
    # confounder check) that Newton's default convergence criterion can
    # fail to formally trigger (ConvergenceWarning) even though its
    # estimate is numerically identical (same coefficient to 4+ decimal
    # places) to a converged bfgs/lbfgs fit -- bfgs just reaches that same
    # point without the spurious warning, for this many-covariate, modest-n regime.
    model = sm.Logit(y, X).fit(disp=0, method="bfgs", maxiter=1000)

    coef = model.params[feature_col]
    ci_low, ci_high = model.conf_int().loc[feature_col]
    return {
        "feature": feature_col,
        "odds_ratio": float(np.exp(coef)),
        "ci_low": float(np.exp(ci_low)),
        "ci_high": float(np.exp(ci_high)),
        "p_value": float(model.pvalues[feature_col]),
        "n": int(len(sub)),
        "confounders_adjusted": confounders,
        "dropped_constant_confounders": dropped_constant_confounders,
        "odds_ratio_per_sd": standardize,
    }


def stability_across_folds(per_fold_odds_ratios: list[float], tolerance: float = 1.5) -> dict:
    """
    Research Blueprint Part I, Section 9: "Do the same retinal regions
    repeatedly appear [across folds/seeds]?" Here as a numeric proxy: if
    the adjusted odds ratio for the same feature swings by more than
    `tolerance`-fold across folds, flag it as unstable rather than
    reporting a single fold's result as if it were robust.
    """
    arr = np.array(per_fold_odds_ratios)
    ratio_spread = float(arr.max() / max(arr.min(), 1e-8))
    return {
        "mean_odds_ratio": float(arr.mean()),
        "std_odds_ratio": float(arr.std()),
        "max_over_min_ratio": ratio_spread,
        "stable": ratio_spread <= tolerance,
    }
