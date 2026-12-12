"""
Does one logistic model of GC-IPL + inter-eye difference + age + sex + center
beat GC-IPL + age + sex + center alone? Requested by an outside review on
2026-10-29 ("test simple ML models combining GCIPL, eye asymmetry, age, sex").

METHOD (fixed before running, 2026-10-29):
  Kraemer only (the only cohort where the inter-eye flag worked, section 18).
  People in the section 8 cohort (ON-history eyes excluded, remaining eyes
  averaged) who also have both baseline eyes measured, for the inter-eye
  difference (IED, all eyes, as in section 18 A).
    Model 1: logistic(age + sex + center + GC-IPL)          (section 9 model)
    Model 2: logistic(age + sex + center + GC-IPL + IED)
  Standardized features, L2 logistic regression (C = 1), patient-grouped
  stratified 5-fold CV, 20 repeats (fold seeds 0..19); each person's score is
  the mean held-out probability. Reported: AUROC of each model and the paired
  person-level bootstrap of the difference (1000 resamples, seed 0); and the
  held-out sensitivity of each model at the probability cut-off that gives
  95% specificity among TRAINING controls in each fold, pooled over repeats.
  Pre-declared reading: Model 2 adds value only if the bootstrap 95% CI of the
  AUROC difference excludes 0. Caveat stated in advance: in Kraemer, IED >= 4
  is the same as HistoryofON_GCIPL (section 18), so Model 2 partly encodes a
  recorded optic neuritis history.

Usage:
    python -m neurovision.pipeline.run_combined_model --kraemer-xlsx K
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neurovision.data.ms_oct_large_reader import (
    EYE_SIDE_COLUMN,
    GCIPL_COLUMN,
    PATIENT_ID_COLUMN,
    load_main_data,
    select_baseline_included_rows,
)
from neurovision.evaluation.metrics import auroc
from neurovision.pipeline.run_asymmetry_longitudinal import inter_eye
from neurovision.pipeline.run_normative_gcipl_zscore import (
    DEFAULT_KRAEMER_XLSX,
    build_kraemer_cohort,
    complete_cases,
)
from neurovision.stats.bootstrap import bootstrap_metric_difference
from neurovision.stats.hardening import seeded_group_splits

N_REPEATS = 20
N_BOOTSTRAP = 1000
SEED = 0
TARGET_SPEC = 0.95


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats: list[str]) -> tuple[np.ndarray, float]:
    """Held-out probabilities and the cut-off giving TARGET_SPEC on training controls."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    model.fit(train[feats].astype(float), train["label"])
    p_train = model.predict_proba(train.loc[train["label"] == 0, feats].astype(float))[:, 1]
    return model.predict_proba(test[feats].astype(float))[:, 1], float(np.quantile(p_train, TARGET_SPEC))


def evaluate(df: pd.DataFrame, models: dict[str, list[str]]) -> tuple[dict, dict]:
    labels, pids = df["label"].to_numpy(dtype=int), df[PATIENT_ID_COLUMN].to_numpy()
    prob = {m: np.zeros((N_REPEATS, len(df))) for m in models}
    flag = {m: np.zeros((N_REPEATS, len(df)), dtype=bool) for m in models}
    for seed in range(N_REPEATS):
        for train_idx, test_idx in seeded_group_splits(labels, pids, seed=seed):
            for m, feats in models.items():
                p, cut = fit_predict(df.iloc[train_idx], df.iloc[test_idx], feats)
                prob[m][seed, test_idx] = p
                flag[m][seed, test_idx] = p > cut
    return {m: v.mean(axis=0) for m, v in prob.items()}, flag


def main():
    parser = argparse.ArgumentParser(description="GC-IPL + inter-eye difference logistic model.")
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    args = parser.parse_args()
    print(f"[run_combined_model] {N_REPEATS} repeats, {N_BOOTSTRAP} bootstrap, seed {SEED}")
    k, covs = build_kraemer_cohort(args.kraemer_xlsx)
    k = complete_cases(k, GCIPL_COLUMN, covs)
    ied = inter_eye(select_baseline_included_rows(load_main_data(args.kraemer_xlsx)),
                    PATIENT_ID_COLUMN, EYE_SIDE_COLUMN, GCIPL_COLUMN)
    df = k.merge(ied[[PATIENT_ID_COLUMN, "ied"]], on=PATIENT_ID_COLUMN, how="inner").reset_index(drop=True)
    print(f"  {len(df)} people with both eyes ({int(df['label'].sum())} MS, {int((df['label'] == 0).sum())} controls)")
    models = {"1 age+sex+center+GCIPL": covs + [GCIPL_COLUMN],
              "2 ... + inter-eye difference": covs + [GCIPL_COLUMN, "ied"]}
    prob, flag = evaluate(df, models)
    labels = df["label"].to_numpy(dtype=int)
    for m in models:
        f = flag[m]
        print(f"  Model {m}: AUROC {auroc(labels, prob[m]):.3f}; at 95% training specificity: "
              f"held-out sensitivity {f[:, labels == 1].mean():.3f}, specificity {1 - f[:, labels == 0].mean():.3f}")
    m1, m2 = models
    d = bootstrap_metric_difference(auroc, labels, prob[m2], prob[m1], n_bootstrap=N_BOOTSTRAP, seed=SEED,
                                    patient_ids=df[PATIENT_ID_COLUMN].to_numpy())
    print(f"  AUROC difference (2 - 1) {d['point_diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")
    print(f"  Model 2 adds value by the pre-declared rule: {d['ci_low'] > 0}")


if __name__ == "__main__":
    main()
