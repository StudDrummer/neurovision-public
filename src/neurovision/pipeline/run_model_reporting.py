"""
Model-reporting items TRIPOD+AI asks for that the logged analyses did not
print: calibration of the held-out logistic predictions, the final fitted
models, and (exploratory) discrimination by Kraemer study center.

METHOD (fixed before running, 2026-10-21; no result of this script seen):
  Cohorts, columns and complete-case rules as FINDINGS_LOG sections 9-11.
  Models: GCIPL alone ("C"), age + sex ("A"), age + sex + GCIPL ("B").
  Held-out predictions: each person's mean out-of-fold probability over 20
  repeats of patient-grouped stratified 5-fold CV, seeds 0-19
  (stats/incremental.repeated_oof_probabilities), as in section 11.

  (1) Calibration of those held-out probabilities, per model and cohort:
      calibration slope (logistic regression of the label on logit(p)) and
      calibration-in-the-large (intercept of a logistic regression with
      logit(p) as offset), with patient-level bootstrap 95% CIs (1000,
      seed 0, fixed predictions). Perfect calibration is slope 1,
      intercept 0. Brier score as in section 9.
  (2) Final models: the same scaler + logistic regression as cv_pass
      (scikit-learn default L2 penalty, C = 1) fit once on the whole
      cohort; prints intercept, per-SD coefficients, and the scaler mean
      and SD of each input, so the model can be rebuilt.
  (3) EXPLORATORY, Kraemer only: AUROC of the GCIPL-alone held-out
      probabilities within each study center that has at least 5 patients
      and 5 controls, with patient-level bootstrap 95% CIs. No test.
  Cohorts: he (GCIPL alone only; no covariates for all 35), kraemer,
  boudriot2022, boudriot2024. Nothing else is computed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression

from neurovision.config import MS_OCT_RAW_DIR, RANDOM_SEED
from neurovision.data.ms_oct_large_reader import AGE_COLUMN, CENTER_COLUMN, GCIPL_COLUMN, PATIENT_ID_COLUMN, SEX_COLUMN
from neurovision.data.preprocessing import apply_clinical_scaler, fit_clinical_scaler
from neurovision.evaluation.metrics import auroc
from neurovision.pipeline.run_audit_corrections import he_cohort
from neurovision.pipeline.run_normative_gcipl_zscore import (
    DEFAULT_BOUDRIOT_CSV,
    DEFAULT_KRAEMER_XLSX,
    build_boudriot_cohort,
    build_kraemer_cohort,
    complete_cases,
)
from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import DEFAULT_DATA_DIR, load_cohort
from neurovision.stats.bootstrap import bootstrap_ci
from neurovision.stats.incremental import brier_score, repeated_oof_probabilities

N_REPEATS = 20
N_BOOTSTRAP = 1000
SEED = 0
EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration_slope(labels: np.ndarray, probs: np.ndarray) -> float:
    x = sm.add_constant(_logit(probs))
    return float(sm.GLM(labels, x, family=sm.families.Binomial()).fit().params[1])


def calibration_in_the_large(labels: np.ndarray, probs: np.ndarray) -> float:
    ones = np.ones((len(labels), 1))
    fit = sm.GLM(labels, ones, family=sm.families.Binomial(), offset=_logit(probs)).fit()
    return float(fit.params[0])


def report_calibration(name: str, labels: np.ndarray, probs: np.ndarray, pids: np.ndarray) -> None:
    slope = bootstrap_ci(calibration_slope, labels, probs, n_bootstrap=N_BOOTSTRAP, patient_ids=pids, seed=SEED)
    citl = bootstrap_ci(calibration_in_the_large, labels, probs, n_bootstrap=N_BOOTSTRAP, patient_ids=pids,
                        seed=SEED)
    print(f"  {name}: AUROC {auroc(labels, probs):.3f}; Brier {brier_score(labels, probs):.4f}; "
          f"calibration slope {slope['point_estimate']:.2f} [{slope['ci_low']:.2f}, {slope['ci_high']:.2f}]; "
          f"calibration-in-the-large {citl['point_estimate']:+.3f} [{citl['ci_low']:+.3f}, {citl['ci_high']:+.3f}]")


def report_final_model(name: str, df: pd.DataFrame, labels: np.ndarray, cols: list[str]) -> None:
    scaler = fit_clinical_scaler(df, cols)
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED).fit(apply_clinical_scaler(df, cols, scaler),
                                                                             labels)
    terms = ", ".join(f"{c} {b:+.3f} per SD (mean {m:.3f}, SD {s:.3f})"
                      for c, b, m, s in zip(cols, model.coef_[0], scaler.mean_, scaler.scale_))
    print(f"  final model {name} (n={len(df)}): intercept {model.intercept_[0]:+.3f}; {terms}")


def run(name: str, df: pd.DataFrame, value_col: str, covariates: list[str] | None, pid_col: str) -> pd.DataFrame:
    print(f"\n=== {name} ===")
    c_df = df.dropna(subset=[value_col, "label"]).reset_index(drop=True)
    labels, pids = c_df["label"].to_numpy(dtype=int), c_df[pid_col].to_numpy()
    c_probs = repeated_oof_probabilities(c_df, labels, pids, {"C": [value_col]}, n_repeats=N_REPEATS,
                                         base_seed=SEED)["C"]
    print(f"GCIPL alone: n={len(c_df)} ({int(labels.sum())}/{int((labels == 0).sum())})")
    report_calibration("C (GCIPL alone)", labels, c_probs, pids)
    report_final_model("C", c_df, labels, [value_col])
    c_df["prob_C"] = c_probs
    if covariates is None:
        return c_df

    ab = complete_cases(df, value_col, covariates)
    l2, p2 = ab["label"].to_numpy(dtype=int), ab[pid_col].to_numpy()
    probs = repeated_oof_probabilities(ab, l2, p2, {"A": covariates, "B": covariates + [value_col]},
                                       n_repeats=N_REPEATS, base_seed=SEED)
    print(f"Age + sex models: n={len(ab)}")
    report_calibration("A (age + sex)", l2, probs["A"], p2)
    report_calibration("B (age + sex + GCIPL)", l2, probs["B"], p2)
    report_final_model("A", ab, l2, covariates)
    report_final_model("B", ab, l2, covariates + [value_col])
    return c_df


def by_center(c_df: pd.DataFrame) -> None:
    print("\n=== EXPLORATORY: Kraemer GCIPL-alone held-out AUROC by study center ===")
    for center, sub in c_df.groupby(CENTER_COLUMN):
        n_pat, n_con = int(sub["label"].sum()), int((sub["label"] == 0).sum())
        if n_pat < 5 or n_con < 5:
            print(f"  center {center}: {n_pat} MS / {n_con} controls (too few; not estimated)")
            continue
        ci = bootstrap_ci(auroc, sub["label"].to_numpy(dtype=int), sub["prob_C"].to_numpy(),
                          n_bootstrap=N_BOOTSTRAP, patient_ids=sub[PATIENT_ID_COLUMN].to_numpy(), seed=SEED)
        print(f"  center {center}: {n_pat} MS / {n_con} controls; AUROC {ci['point_estimate']:.3f} "
              f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")


def main():
    parser = argparse.ArgumentParser(description="Calibration, final models and by-center AUROC.")
    parser.add_argument("--cohort", choices=["he", "kraemer", "boudriot2022", "boudriot2024"], required=True)
    parser.add_argument("--he-raw-dir", type=Path, default=MS_OCT_RAW_DIR)
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    parser.add_argument("--boudriot2024-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    print(f"[run_model_reporting] cohort={args.cohort}; {N_REPEATS} repeats, {N_BOOTSTRAP} bootstrap, seed {SEED}")
    if args.cohort == "he":
        df, col = he_cohort(args.he_raw_dir)
        run("He 2019", df, col, None, "pid")
    elif args.cohort == "kraemer":
        df, _ = build_kraemer_cohort(args.kraemer_xlsx)
        c_df = run("Kraemer 2024", df, GCIPL_COLUMN, [AGE_COLUMN, SEX_COLUMN], PATIENT_ID_COLUMN)
        by_center(c_df)
    elif args.cohort == "boudriot2022":
        df, _ = build_boudriot_cohort(args.boudriot_csv)
        run("Boudriot 2022", df, "mgcipl", ["age", "is_female"], "id")
    else:
        run("Boudriot 2024", load_cohort(args.boudriot2024_dir), "gcipl", ["age", "is_female"], "id")


if __name__ == "__main__":
    main()
