"""
Model 1 — Clinical Baseline.

Purpose (from the locked Research Blueprint, Part I Section 8): establish
"what can existing clinical information predict?" before any retinal data
enters the picture. Every other model in this project is judged against
what this file produces.

Three model families, one common interface (`fit_*` returns an object with
`.predict_risk(df) -> np.ndarray`), so evaluation/metrics.py and
stats/delong.py never need to know which one produced a prediction:

  - Logistic regression on binary conversion (simple, interpretable)
  - Cox proportional hazards (primary — survival/time-to-event, per the
    Statistical Analysis Plan)
  - XGBoost (nonlinear benchmark)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from neurovision.config import CLINICAL_COVARIATES, RANDOM_SEED
from neurovision.data.preprocessing import apply_clinical_scaler, fit_clinical_scaler

# Covariates now span wildly different raw scales (e.g. ICV ~10^6 mm^3 vs.
# age ~10^1 years, mmse ~10^1) since MRI volumetrics were added — without
# standardizing first, penalized LogisticRegression/CoxPHFitter effectively
# ignore small-scale covariates and can fail to converge, dominated by
# whichever covariate happens to have the largest raw magnitude. Every
# fit_* function below scales with a scaler fit on TRAIN data only (never
# on the data being predicted), matching data/preprocessing.py's existing
# fit_clinical_scaler/apply_clinical_scaler contract used by the fusion
# model. XGBoost's split-finding is scale-invariant per feature, but it's
# scaled too for a uniform interface across all three model types.


@dataclass
class FittedLogisticBaseline:
    model: LogisticRegression
    covariates: list[str]
    scaler: StandardScaler

    def predict_risk(self, df: pd.DataFrame) -> np.ndarray:
        X = apply_clinical_scaler(df, self.covariates, self.scaler)
        return self.model.predict_proba(X)[:, 1]


@dataclass
class FittedCoxBaseline:
    model: CoxPHFitter
    covariates: list[str]
    scaler: StandardScaler

    def predict_risk(self, df: pd.DataFrame) -> np.ndarray:
        """Higher = higher predicted hazard (risk) of conversion."""
        X = apply_clinical_scaler(df, self.covariates, self.scaler)
        scaled_df = pd.DataFrame(X, columns=self.covariates, index=df.index)
        return self.model.predict_partial_hazard(scaled_df).values.ravel()

    def concordance_index_(self) -> float:
        return self.model.concordance_index_


@dataclass
class FittedXgboostBaseline:
    model: XGBClassifier
    covariates: list[str]
    scaler: StandardScaler

    def predict_risk(self, df: pd.DataFrame) -> np.ndarray:
        X = apply_clinical_scaler(df, self.covariates, self.scaler)
        return self.model.predict_proba(X)[:, 1]


def _available_covariates(df: pd.DataFrame, requested: list[str]) -> list[str]:
    available = [c for c in requested if c in df.columns]
    missing = set(requested) - set(available)
    if missing:
        # Loud, not silent: e.g. ADNI's core export lacks diabetes/hypertension
        # until MEDHIST/VITALS are merged in (see adni_loader.py docstring).
        print(f"[clinical_baseline] Skipping unavailable covariates: {sorted(missing)}")
    return available


def _complete_cases(df: pd.DataFrame, fit_cols: list[str]) -> pd.DataFrame:
    """Drop rows with a NaN in any column the model is about to be fit on.
    _available_covariates only checks that a column EXISTS (e.g. after a
    real-ADNI patient has no MEDHIST/VITALS record, diabetes/bmi/etc. exist
    as columns but are NaN for that row) — it does not check completeness,
    so this is the actual complete-case filter models need."""
    complete = df[fit_cols].notna().all(axis=1)
    n_dropped = int((~complete).sum())
    if n_dropped:
        nan_cols = df[fit_cols].columns[df[fit_cols].isna().any()].tolist()
        print(
            f"[clinical_baseline] Dropping {n_dropped} patients with missing "
            f"values in {nan_cols}"
        )
    return df.loc[complete]


def fit_logistic_baseline(
    df: pd.DataFrame,
    outcome_col: str = "converted_to_ad",
    covariates: list[str] | None = None,
) -> FittedLogisticBaseline:
    cols = _available_covariates(df, covariates or CLINICAL_COVARIATES)
    df = _complete_cases(df, cols + [outcome_col])
    scaler = fit_clinical_scaler(df, cols)
    X = apply_clinical_scaler(df, cols, scaler)
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    model.fit(X, df[outcome_col].values)
    return FittedLogisticBaseline(model=model, covariates=cols, scaler=scaler)


def fit_cox_baseline(
    df: pd.DataFrame,
    duration_col: str = "time_to_event_years",
    event_col: str = "converted_to_ad",
    covariates: list[str] | None = None,
    penalizer: float = 0.1,
    context: str = "",
    near_zero_variance_threshold: float = 1e-8,
) -> FittedCoxBaseline:
    cols = _available_covariates(df, covariates or CLINICAL_COVARIATES)
    df = _complete_cases(df, cols + [duration_col, event_col])

    # A covariate that's (near-)constant within THIS training slice divides
    # by (near-)zero in fit_clinical_scaler's standardization, producing NaN
    # that then crashes CoxPHFitter's Newton-Raphson step with
    # "delta contains nan value(s)" - a real small-N issue (a fold that
    # happens to draw patients all of one sex, say), not something a bigger
    # penalizer papers over. Drop the offending covariate(s) for THIS fit
    # only, loudly, rather than let lifelines crash on it.
    variances = df[cols].var(ddof=0)
    near_constant = sorted(c for c in cols if variances[c] < near_zero_variance_threshold)
    if near_constant:
        where = f" for {context}" if context else ""
        print(
            f"[clinical_baseline] Dropping {near_constant}{where}: near-constant "
            f"(variance < {near_zero_variance_threshold}) in this {len(df)}-patient "
            f"training slice."
        )
        cols = [c for c in cols if c not in near_constant]

    scaler = fit_clinical_scaler(df, cols)
    scaled_df = pd.DataFrame(apply_clinical_scaler(df, cols, scaler), columns=cols, index=df.index)
    scaled_df[duration_col] = df[duration_col].values
    scaled_df[event_col] = df[event_col].values
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(scaled_df[cols + [duration_col, event_col]], duration_col=duration_col, event_col=event_col)
    return FittedCoxBaseline(model=cph, covariates=cols, scaler=scaler)


def fit_xgboost_baseline(
    df: pd.DataFrame,
    outcome_col: str = "converted_to_ad",
    covariates: list[str] | None = None,
) -> FittedXgboostBaseline:
    cols = _available_covariates(df, covariates or CLINICAL_COVARIATES)
    df = _complete_cases(df, cols + [outcome_col])
    scaler = fit_clinical_scaler(df, cols)
    X = apply_clinical_scaler(df, cols, scaler)
    model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
    )
    model.fit(X, df[outcome_col].values)
    return FittedXgboostBaseline(model=model, covariates=cols, scaler=scaler)
