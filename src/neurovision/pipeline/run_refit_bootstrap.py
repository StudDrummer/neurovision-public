"""
Refit-bootstrap confidence intervals for the headline GC-IPL results.

Every bootstrap interval in FINDINGS_LOG sections 3-11 resamples ONE fixed
set of held-out predictions (stats/bootstrap.bootstrap_ci). That captures
which participants were sampled but not how much the fitted models would
change on a different sample, so those intervals are likely too narrow.
The paper says so; this script measures by how much.

METHOD (fixed before running, 2026-10-21; no result of this script seen):
  stats/incremental.refit_bootstrap_auroc: 1000 resamples of participants
  with replacement (seed 0); in each, the whole patient-grouped stratified
  5-fold CV is rerun with 5 repeats (fewer than the logged 20, to fit the
  compute budget; extra fold noise can only widen the interval), copies of
  a participant always share a fold, and the AUROC of each person's mean
  held-out probability is recorded. 95% percentile intervals.

  Rows (the same cohorts, columns and complete-case rules as the logged
  analyses):
    --cohort he           GCIP alone (He 2019, 21 MS / 14 HC).
    --cohort kraemer      GCIPL alone; incremental A = age + sex vs
                          B = A + GCIPL (FINDINGS_LOG section 9).
    --cohort boudriot2022 same, mgcipl (sections 5 and 9).
    --cohort boudriot2024 same, gcipl (section 10).
  For reference each row also prints the matched point estimate (AUROC of
  the mean held-out probability over 20 repeats, as in section 11) and the
  fixed-prediction interval it is compared with.
  Interpretation fixed in advance: report the refit intervals next to the
  logged ones and the ratio of widths. A conclusion changes only if a
  logged "excludes 0.5" (AUROC) or "excludes 0" (delta) no longer holds.
  Nothing else is computed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from neurovision.config import MS_OCT_RAW_DIR
from neurovision.data.ms_oct_large_reader import AGE_COLUMN, GCIPL_COLUMN, PATIENT_ID_COLUMN, SEX_COLUMN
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
from neurovision.stats.bootstrap import bootstrap_ci, bootstrap_metric_difference
from neurovision.stats.incremental import refit_bootstrap_auroc, repeated_oof_probabilities

N_BOOTSTRAP = 1000
N_REPEATS_BOOT = 5
N_REPEATS_POINT = 20
SEED = 0


def width(lo: float, hi: float) -> float:
    return hi - lo


def alone(name: str, df: pd.DataFrame, value_col: str, pid_col: str, n_bootstrap: int) -> None:
    df = df.dropna(subset=[value_col, "label"]).reset_index(drop=True)
    labels, pids = df["label"].to_numpy(dtype=int), df[pid_col].to_numpy()
    probs = repeated_oof_probabilities(df, labels, pids, {"m": [value_col]}, n_repeats=N_REPEATS_POINT,
                                       base_seed=SEED)["m"]
    fixed = bootstrap_ci(auroc, labels, probs, n_bootstrap=1000, patient_ids=pids, seed=SEED)
    r = refit_bootstrap_auroc(df, labels, pids, {"m": [value_col]}, n_bootstrap=n_bootstrap,
                              n_repeats=N_REPEATS_BOOT, seed=SEED)
    m = r["m"]
    print(f"{name} {value_col} alone: n={len(df)} ({int(labels.sum())}/{int((labels == 0).sum())})")
    print(f"  point (mean prob, {N_REPEATS_POINT} repeats): {fixed['point_estimate']:.3f}")
    print(f"  fixed-prediction 95% CI: [{fixed['ci_low']:.3f}, {fixed['ci_high']:.3f}]")
    print(f"  REFIT 95% CI: [{m['ci_low']:.3f}, {m['ci_high']:.3f}] (bootstrap mean {m['mean']:.3f}; "
          f"{m['n_valid']} valid, {r['n_failed']} failed)")
    print(f"  width ratio refit/fixed: {width(m['ci_low'], m['ci_high']) / width(fixed['ci_low'], fixed['ci_high']):.2f}; "
          f"refit excludes 0.5: {m['ci_low'] > 0.5}")


def incremental(name: str, df: pd.DataFrame, value_col: str, covariates: list[str], pid_col: str,
                n_bootstrap: int) -> None:
    df = complete_cases(df, value_col, covariates)
    labels, pids = df["label"].to_numpy(dtype=int), df[pid_col].to_numpy()
    sets = {"A": covariates, "B": covariates + [value_col]}
    probs = repeated_oof_probabilities(df, labels, pids, sets, n_repeats=N_REPEATS_POINT, base_seed=SEED)
    fixed = bootstrap_metric_difference(auroc, labels, probs["B"], probs["A"], n_bootstrap=1000,
                                        patient_ids=pids, seed=SEED)
    r = refit_bootstrap_auroc(df, labels, pids, sets, delta_pairs=[("B", "A")], n_bootstrap=n_bootstrap,
                              n_repeats=N_REPEATS_BOOT, seed=SEED)
    d = r["B-A"]
    print(f"{name} incremental, A = {' + '.join(covariates)}: n={len(df)}")
    print(f"  point delta (mean prob, {N_REPEATS_POINT} repeats): {fixed['point_diff']:+.3f}")
    print(f"  fixed-prediction 95% CI: [{fixed['ci_low']:+.3f}, {fixed['ci_high']:+.3f}]")
    print(f"  REFIT 95% CI: [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] (bootstrap mean {d['mean']:+.3f}; "
          f"{d['n_valid']} valid, {r['n_failed']} failed)")
    print(f"  REFIT AUROC A [{r['A']['ci_low']:.3f}, {r['A']['ci_high']:.3f}], "
          f"B [{r['B']['ci_low']:.3f}, {r['B']['ci_high']:.3f}]")
    print(f"  width ratio refit/fixed: {width(d['ci_low'], d['ci_high']) / width(fixed['ci_low'], fixed['ci_high']):.2f}; "
          f"refit excludes 0: {d['ci_low'] > 0}")


def main():
    parser = argparse.ArgumentParser(description="Refit-bootstrap CIs for the headline GC-IPL results.")
    parser.add_argument("--cohort", choices=["he", "kraemer", "boudriot2022", "boudriot2024"], required=True)
    parser.add_argument("--he-raw-dir", type=Path, default=MS_OCT_RAW_DIR)
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    parser.add_argument("--boudriot2024-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args()
    print(f"[run_refit_bootstrap] cohort={args.cohort}; {args.n_bootstrap} resamples x {N_REPEATS_BOOT} "
          f"repeats, seed {SEED}")

    if args.cohort == "he":
        df, col = he_cohort(args.he_raw_dir)
        alone("He 2019", df, col, "pid", args.n_bootstrap)
        return
    if args.cohort == "kraemer":
        df, _ = build_kraemer_cohort(args.kraemer_xlsx)
        col, cov, pid = GCIPL_COLUMN, [AGE_COLUMN, SEX_COLUMN], PATIENT_ID_COLUMN
    elif args.cohort == "boudriot2022":
        df, _ = build_boudriot_cohort(args.boudriot_csv)
        col, cov, pid = "mgcipl", ["age", "is_female"], "id"
    else:
        df = load_cohort(args.boudriot2024_dir)
        col, cov, pid = "gcipl", ["age", "is_female"], "id"
    alone(args.cohort, df, col, pid, args.n_bootstrap)
    incremental(args.cohort, df, col, cov, pid, args.n_bootstrap)


if __name__ == "__main__":
    main()
