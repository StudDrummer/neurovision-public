"""
Normative-model z-scores: how far a person's retinal-layer thickness sits
from what a CONTROL-ONLY model predicts for someone of their age/sex
(/center), in units of the control residual SD.

The point of a normative model, versus feeding raw thickness to a
classifier, is that the reference distribution is defined by controls
alone: a z-score is interpretable on its own ("this person is 2.1 SD
below the control mean for their age/sex") and its cutoffs carry an
intended specificity without re-fitting anything per cohort. Nothing in
here is specific to GC-IPL -- `value_col` is whatever measurement the
caller passes.

Two disciplines this module enforces, both of which are easy to get
wrong and both of which would silently inflate the result:
  - The normative model is fit on TRAINING-FOLD CONTROLS ONLY. Disease
    cases in the training fold are not used to fit it (they would pull
    the reference distribution toward disease and shrink the very
    deviation the z-score is meant to measure), and held-out people of
    either group are never used to fit anything.
  - The residual SD that converts a raw deviation into a z-score comes
    from those same training-fold controls, not from the held-out people
    and not from the whole cohort.

Both the model and the residual SD therefore change from fold to fold;
`normative_zscore_cv_pass` returns one out-of-fold z per person, each
produced by a model that never saw that person.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm

CONTROL_LABEL = 0

# The z below which a standard normal places 5% of its mass -- i.e. the
# cutoff a correctly-calibrated normative model should need in order to
# flag 5% of controls (95% specificity). Reported alongside the
# empirically-derived cutoff precisely so the two can be compared: if the
# model is well calibrated on held-out controls, they land in the same
# place, and if it is not, the gap is the evidence.
NORMATIVE_Z_CUTOFF = -1.645


class NormativeModelError(RuntimeError):
    pass


@dataclass
class FittedNormativeModel:
    """A control-only OLS fit plus the residual SD used to standardize."""

    params: pd.Series
    covariate_cols: list[str]
    residual_sd: float
    n_train_controls: int
    dropped_constant_covariates: list[str]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = sm.add_constant(df[self.covariate_cols], has_constant="add")
        return np.asarray(X[self.params.index] @ self.params, dtype=float)

    def zscore(self, df: pd.DataFrame, value_col: str) -> np.ndarray:
        return (df[value_col].to_numpy(dtype=float) - self.predict(df)) / self.residual_sd


def fit_normative_model(
    train_df: pd.DataFrame,
    value_col: str,
    covariate_cols: Sequence[str],
    label_col: str,
) -> FittedNormativeModel:
    """
    OLS of `value_col` on `covariate_cols` fit to the CONTROLS of
    `train_df` only (label_col == CONTROL_LABEL), with the residual SD
    taken as sqrt(RSS / (n - k)) of that same control fit (statsmodels'
    `scale`), i.e. the usual unbiased residual SD, not the population SD
    of the raw values.

    A covariate that is constant among this fold's training controls
    (e.g. a center dummy for a center with no controls in this fold) is
    dropped for THIS fit only and recorded in
    `dropped_constant_covariates` -- leaving it in makes the design
    matrix singular, and silently keeping a singular fit would produce
    arbitrary coefficients rather than an honest "this fold could not
    identify that term".
    """
    controls = train_df[train_df[label_col] == CONTROL_LABEL]
    cols = list(covariate_cols)

    dropped = [c for c in cols if controls[c].std(ddof=0) <= 1e-12]
    fit_cols = [c for c in cols if c not in dropped]

    if len(controls) <= len(fit_cols) + 1:
        raise NormativeModelError(
            f"Only {len(controls)} training control(s) for {len(fit_cols) + 1} parameter(s) "
            f"({fit_cols} + intercept) -- cannot fit a normative model on this fold."
        )

    X = sm.add_constant(controls[fit_cols], has_constant="add")
    model = sm.OLS(controls[value_col].astype(float), X).fit()
    residual_sd = float(np.sqrt(model.scale))

    # Compared against the controls' own spread, not against zero: a
    # perfectly-collinear control fit returns a residual SD like 3e-15
    # rather than an exact 0, which passes a `> 0` check and then divides
    # every deviation into a z in the billions. The guard has to be
    # scale-relative to catch that.
    value_scale = float(controls[value_col].astype(float).std(ddof=0))
    if not np.isfinite(residual_sd) or residual_sd <= 1e-8 * max(value_scale, 1e-12):
        raise NormativeModelError(
            f"Degenerate residual SD ({residual_sd:.3g}) against a control spread of {value_scale:.3g} "
            f"from {len(controls)} training controls -- the control fit is (near-)exact, so no "
            f"meaningful z-score is defined."
        )

    return FittedNormativeModel(
        params=model.params,
        covariate_cols=fit_cols,
        residual_sd=residual_sd,
        n_train_controls=int(len(controls)),
        dropped_constant_covariates=dropped,
    )


def normative_zscore_cv_pass(
    df: pd.DataFrame,
    value_col: str,
    covariate_cols: Sequence[str],
    label_col: str,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, list[FittedNormativeModel]]:
    """
    One CV pass: for every (train_idx, test_idx) split, fit the normative
    model on the training fold's controls and z-score the held-out people
    (both groups) against it. Returns (out-of-fold z per row, per-fold
    fitted models).

    Rows never assigned to a test fold stay NaN -- the caller decides
    whether that is acceptable rather than having it hidden here.
    """
    z_oof = np.full(len(df), np.nan)
    models = []
    for train_idx, test_idx in splits:
        model = fit_normative_model(df.iloc[train_idx], value_col, covariate_cols, label_col)
        z_oof[test_idx] = model.zscore(df.iloc[test_idx], value_col)
        models.append(model)
    return z_oof, models


def repeated_normative_zscore_cv(
    df: pd.DataFrame,
    value_col: str,
    covariate_cols: Sequence[str],
    label_col: str,
    split_fn,
    n_repeats: int,
    base_seed: int = 0,
) -> dict:
    """
    Repeat `normative_zscore_cv_pass` over `n_repeats` fold assignments
    (seeds base_seed .. base_seed+n_repeats-1, via `split_fn(seed)`), and
    return both:
      - "z_mean": each person's out-of-fold z averaged across repeats.
        Every person is held out exactly once per repeat, so this averages
        `n_repeats` genuinely out-of-fold values per person. This is the
        pooled held-out z the headline metrics are computed on; averaging
        removes the fold-assignment lottery that a single 5-fold split
        would otherwise bake into every reported number.
      - "z_per_repeat": the (n_repeats, n_people) matrix behind it, so a
        caller can report across-repeat spread rather than only the mean.
    """
    z_per_repeat = np.vstack([
        normative_zscore_cv_pass(df, value_col, covariate_cols, label_col, split_fn(base_seed + r))[0]
        for r in range(n_repeats)
    ])
    return {
        "z_mean": z_per_repeat.mean(axis=0),
        "z_per_repeat": z_per_repeat,
        "n_repeats": n_repeats,
        "base_seed": base_seed,
    }


def cutoff_at_specificity(control_scores: np.ndarray, specificity: float = 0.95) -> float:
    """
    The z cutoff at which `specificity` of CONTROLS are NOT flagged, for a
    "flag if z < cutoff" rule: the (1 - specificity) quantile of control
    z-scores. At specificity=0.95 this is the 5th percentile of controls.
    """
    control_scores = np.asarray(control_scores, dtype=float)
    if len(control_scores) == 0:
        return float("nan")
    return float(np.quantile(control_scores, 1 - specificity))


def sensitivity_at_cutoff(labels: np.ndarray, z: np.ndarray, cutoff: float) -> float:
    """Fraction of DISEASE (label==1) people with z < cutoff."""
    labels, z = np.asarray(labels), np.asarray(z, dtype=float)
    disease = z[labels == 1]
    if len(disease) == 0:
        return float("nan")
    return float((disease < cutoff).mean())


def specificity_at_cutoff(labels: np.ndarray, z: np.ndarray, cutoff: float) -> float:
    """Fraction of CONTROLS (label==0) with z >= cutoff, i.e. not flagged."""
    labels, z = np.asarray(labels), np.asarray(z, dtype=float)
    controls = z[labels == CONTROL_LABEL]
    if len(controls) == 0:
        return float("nan")
    return float((controls >= cutoff).mean())


def sensitivity_at_empirical_specificity_metric(specificity: float = 0.95):
    """
    A (labels, z) -> sensitivity metric for stats/bootstrap.bootstrap_ci
    that RE-DERIVES the cutoff from the controls of whatever sample it is
    handed. Passed to the bootstrap, this propagates the uncertainty in
    the cutoff itself into the interval -- holding the cutoff fixed at its
    full-sample value would report a sensitivity CI that pretends the
    cutoff was known in advance, which it was not.
    """

    def metric(labels: np.ndarray, z: np.ndarray) -> float:
        labels, z = np.asarray(labels), np.asarray(z, dtype=float)
        return sensitivity_at_cutoff(labels, z, cutoff_at_specificity(z[labels == CONTROL_LABEL], specificity))

    return metric


def sensitivity_at_fixed_cutoff_metric(cutoff: float = NORMATIVE_Z_CUTOFF):
    """A (labels, z) -> sensitivity metric at a cutoff fixed in advance."""

    def metric(labels: np.ndarray, z: np.ndarray) -> float:
        return sensitivity_at_cutoff(labels, z, cutoff)

    return metric


def specificity_at_fixed_cutoff_metric(cutoff: float = NORMATIVE_Z_CUTOFF):
    """A (labels, z) -> specificity metric at a cutoff fixed in advance."""

    def metric(labels: np.ndarray, z: np.ndarray) -> float:
        return specificity_at_cutoff(labels, z, cutoff)

    return metric
