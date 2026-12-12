"""
Does a distribution-free normative cut-off beat the Gaussian z-score?
Requested by an outside review on 2026-10-28 ("explore nonlinear normative
curves, e.g. quantile regression, rather than assuming normality").

METHOD (fixed before running, 2026-10-28):
  Same cohorts as section 8: Kraemer (GCIPL_new ~ age + sex + center) and
  Boudriot 2022 (mgcipl ~ age + sex). Same patient-grouped, stratified
  5-fold CV, 20 repeats, fold seeds 0..19. In each training fold, using
  training CONTROLS only, three rules flag a held-out person:
    A  Gaussian: OLS residual / residual SD < -1.645 (the section 8 rule).
    B  Quantile regression: GCIPL below the fitted 5th-percentile line
       (linear quantile regression, tau = 0.05, same covariates).
    C  Empirical residual: OLS residual below the 5th percentile of the
       training controls' own residuals (no normality assumption).
  Reported per rule: held-out specificity and sensitivity pooled over all
  20 repeats (each person counted once per repeat), with the range across
  repeats; plus a Shapiro-Wilk test of the full-sample control residuals
  (descriptive). Pre-declared reading: a rule is better than A only if its
  pooled specificity is closer to 0.95 than A's by more than 0.02 with
  sensitivity no more than 0.02 lower. Nothing else is computed.

Usage:
    python -m neurovision.pipeline.run_quantile_norms --kraemer-xlsx K --boudriot-csv B
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from neurovision.data.ms_oct_large_reader import GCIPL_COLUMN, PATIENT_ID_COLUMN
from neurovision.pipeline.run_normative_gcipl_zscore import (
    DEFAULT_BOUDRIOT_CSV,
    DEFAULT_KRAEMER_XLSX,
    build_boudriot_cohort,
    build_kraemer_cohort,
    complete_cases,
)
from neurovision.stats.hardening import seeded_group_splits

N_REPEATS = 20
TAU = 0.05
Z_CUT = -1.645
RULES = ("A Gaussian z", "B quantile regression", "C empirical residual")


def design(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return sm.add_constant(df[cols].astype(float), has_constant="add")


def flags_for_fold(train: pd.DataFrame, test: pd.DataFrame, value: str, covs: list[str]) -> dict:
    controls = train[train["label"] == 0]
    cols = [c for c in covs if controls[c].std(ddof=0) > 1e-12]
    Xc, Xt = design(controls, cols), design(test, cols)
    y = controls[value].astype(float)
    ols = sm.OLS(y, Xc).fit()
    resid_t = test[value].to_numpy(dtype=float) - Xt[ols.params.index].to_numpy() @ ols.params.to_numpy()
    sd = float(np.sqrt(ols.scale))
    qr = sm.QuantReg(y, Xc).fit(q=TAU, max_iter=5000)
    q_line = Xt[qr.params.index].to_numpy() @ qr.params.to_numpy()
    resid_cut = float(np.quantile(ols.resid, TAU))
    return {
        RULES[0]: resid_t / sd < Z_CUT,
        RULES[1]: test[value].to_numpy(dtype=float) < q_line,
        RULES[2]: resid_t < resid_cut,
    }


def evaluate(df: pd.DataFrame, value: str, covs: list[str], pid: str) -> pd.DataFrame:
    labels, pids = df["label"].to_numpy(dtype=int), df[pid].to_numpy()
    per_repeat = {r: [] for r in RULES}
    pooled = {r: [] for r in RULES}
    for seed in range(N_REPEATS):
        flags = {r: np.zeros(len(df), dtype=bool) for r in RULES}
        for train_idx, test_idx in seeded_group_splits(labels, pids, seed=seed):
            f = flags_for_fold(df.iloc[train_idx], df.iloc[test_idx], value, covs)
            for r in RULES:
                flags[r][test_idx] = f[r]
        for r in RULES:
            spec, sens = 1 - flags[r][labels == 0].mean(), flags[r][labels == 1].mean()
            per_repeat[r].append((spec, sens))
            pooled[r].append(flags[r])
    rows = []
    for r in RULES:
        allf = np.concatenate(pooled[r])
        alll = np.tile(labels, N_REPEATS)
        pr = np.array(per_repeat[r])
        rows.append({"rule": r, "specificity": 1 - allf[alll == 0].mean(), "spec_min": pr[:, 0].min(),
                     "spec_max": pr[:, 0].max(), "sensitivity": allf[alll == 1].mean(),
                     "sens_min": pr[:, 1].min(), "sens_max": pr[:, 1].max()})
    return pd.DataFrame(rows)


def run(name: str, df: pd.DataFrame, value: str, covs: list[str], pid: str) -> None:
    df = complete_cases(df, value, covs)
    con = df[df["label"] == 0]
    cols = [c for c in covs if con[c].std(ddof=0) > 1e-12]
    resid = sm.OLS(con[value].astype(float), design(con, cols)).fit().resid
    w, p = stats.shapiro(resid)
    print(f"\n=== {name}: {int((df['label'] == 1).sum())} patients / {len(con)} controls ===")
    print(f"  Control residuals: Shapiro-Wilk W = {w:.3f}, p = {p:.3g}; skew {stats.skew(resid):+.2f}")
    res = evaluate(df, value, covs, pid)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    base = res.iloc[0]
    for _, row in res.iloc[1:].iterrows():
        better = (abs(base["specificity"] - 0.95) - abs(row["specificity"] - 0.95) > 0.02
                  and base["sensitivity"] - row["sensitivity"] <= 0.02)
        print(f"  {row['rule']} better than A by the pre-declared rule: {better}")


def main():
    parser = argparse.ArgumentParser(description="Gaussian vs quantile normative cut-offs.")
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    args = parser.parse_args()
    print(f"[run_quantile_norms] tau {TAU}, {N_REPEATS} repeats, fold seeds 0..{N_REPEATS - 1}")
    k, kc = build_kraemer_cohort(args.kraemer_xlsx)
    run("Kraemer 2024", k, GCIPL_COLUMN, kc, PATIENT_ID_COLUMN)
    b, bc = build_boudriot_cohort(args.boudriot_csv)
    run("Boudriot 2022", b, "mgcipl", bc, "id")


if __name__ == "__main__":
    main()
