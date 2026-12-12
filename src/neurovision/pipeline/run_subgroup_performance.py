"""
Pre-specified subgroup check: does GC-IPL work equally well for women and
men, and for younger and older participants? ACCESS2 (Wolf et al., Nat
Commun 2026) reported its AI's accuracy across patient subgroups; TRIPOD+AI
item 14e asks for the same. None of the open datasets released race or
ethnicity, so only sex and age can be checked.

METHOD (fixed before looking at any result, 2026-10-24):
  Cohorts and columns as FINDINGS_LOG section 13: kraemer (Age,
  Geschlecht; 0 = female), boudriot2022 (age, is_female), boudriot2024
  (age, is_female). He 2019 is left out (n = 35, too small to split).
  Complete cases on GC-IPL, age and sex.
  (1) Held-out GC-IPL-alone probabilities: mean out-of-fold probability
      over 20 repeats of patient-grouped stratified 5-fold CV, seeds 0-19,
      fit on the whole cohort (stats/incremental.repeated_oof_probabilities).
      AUROC within women, men, age <= cohort median and age > median, with
      patient-level bootstrap 95% CIs (1000, seed 0). Descriptive.
  (2) Interaction test per cohort and factor (female; older = age above
      the cohort median): logistic regression
        label ~ z(gcipl) + age + female + z(gcipl) x factor
      and the Wald p of the interaction term; Holm over the 6 tests
      (3 cohorts x 2 factors). GC-IPL's association with diagnosis counts
      as differing by subgroup if Holm p < 0.05.
  Nothing else is computed.

Usage:
    python -m neurovision.pipeline.run_subgroup_performance --kraemer-xlsx K --boudriot-csv B22 \\
        --boudriot2024-dir B24
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from neurovision.data.ms_oct_large_reader import AGE_COLUMN, GCIPL_COLUMN, PATIENT_ID_COLUMN, SEX_COLUMN
from neurovision.evaluation.metrics import auroc
from neurovision.pipeline.run_normative_gcipl_zscore import (
    DEFAULT_BOUDRIOT_CSV,
    DEFAULT_KRAEMER_XLSX,
    build_boudriot_cohort,
    build_kraemer_cohort,
    complete_cases,
)
from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import DEFAULT_DATA_DIR, load_cohort
from neurovision.stats.bootstrap import bootstrap_ci
from neurovision.stats.hardening import adjust_pvalues
from neurovision.stats.incremental import repeated_oof_probabilities

N_REPEATS = 20
N_BOOTSTRAP = 1000
SEED = 0


def standardize(name: str, df: pd.DataFrame, value_col: str, age_col: str, female: pd.Series,
                pid_col: str) -> pd.DataFrame:
    out = pd.DataFrame({"pid": df[pid_col], "label": df["label"], "gcipl": df[value_col], "age": df[age_col],
                        "female": female})
    out = complete_cases(out, "gcipl", ["age", "female"]).reset_index(drop=True)
    out["older"] = (out["age"] > out["age"].median()).astype(float)
    out["cohort"] = name
    return out


def subgroup_auroc(df: pd.DataFrame) -> None:
    labels, pids = df["label"].to_numpy(dtype=int), df["pid"].to_numpy()
    df = df.assign(prob=repeated_oof_probabilities(df, labels, pids, {"C": ["gcipl"]}, n_repeats=N_REPEATS,
                                                   base_seed=SEED)["C"])
    median = df["age"].median()
    print(f"  all: n={len(df)} ({int(labels.sum())} patients); AUROC {auroc(labels, df['prob'].to_numpy()):.3f}; "
          f"median age {median:.1f}")
    for label, mask in [("women", df["female"] == 1), ("men", df["female"] == 0),
                        (f"age <= {median:.1f}", df["older"] == 0), (f"age > {median:.1f}", df["older"] == 1)]:
        sub = df[mask]
        n_pat, n_con = int(sub["label"].sum()), int((sub["label"] == 0).sum())
        ci = bootstrap_ci(auroc, sub["label"].to_numpy(dtype=int), sub["prob"].to_numpy(), n_bootstrap=N_BOOTSTRAP,
                          patient_ids=sub["pid"].to_numpy(), seed=SEED)
        print(f"  {label}: {n_pat} patients / {n_con} controls; AUROC {ci['point_estimate']:.3f} "
              f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")


def interaction_p(df: pd.DataFrame, factor: str) -> tuple[float, float]:
    z = (df["gcipl"] - df["gcipl"].mean()) / df["gcipl"].std()
    x = pd.DataFrame({"z": z, "age": df["age"], "female": df["female"], "inter": z * df[factor]})
    if factor == "older":
        x["older"] = df["older"]
    fit = sm.GLM(df["label"].to_numpy(dtype=float), sm.add_constant(x), family=sm.families.Binomial()).fit()
    return float(np.exp(fit.params["inter"])), float(fit.pvalues["inter"])


def main():
    parser = argparse.ArgumentParser(description="GC-IPL discrimination by sex and age.")
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    parser.add_argument("--boudriot2024-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    print(f"[run_subgroup_performance] {N_REPEATS} repeats, {N_BOOTSTRAP} bootstrap, seed {SEED}")

    k, _ = build_kraemer_cohort(args.kraemer_xlsx)
    b22, _ = build_boudriot_cohort(args.boudriot_csv)
    b24 = load_cohort(args.boudriot2024_dir)
    cohorts = [
        standardize("Kraemer 2024", k, GCIPL_COLUMN, AGE_COLUMN, (k[SEX_COLUMN] == 0).astype(float), PATIENT_ID_COLUMN),
        standardize("Boudriot 2022", b22, "mgcipl", "age", b22["is_female"], "id"),
        standardize("Boudriot 2024", b24, "gcipl", "age", b24["is_female"], "id"),
    ]

    print("\n=== (1) GC-IPL-alone held-out AUROC by subgroup (descriptive) ===")
    for df in cohorts:
        print(f"{df['cohort'].iloc[0]}:")
        subgroup_auroc(df)

    print("\n=== (2) Interaction tests (Holm over 6) ===")
    rows = [(df["cohort"].iloc[0], f, *interaction_p(df, f)) for df in cohorts for f in ["female", "older"]]
    holm = adjust_pvalues([r[3] for r in rows], "holm")
    for (name, factor, ratio, p), h in zip(rows, holm):
        print(f"  {name}, gcipl x {factor}: ratio of ORs per SD {ratio:.3f}, p {p:.4f}, Holm p {h:.4f} -> "
              f"{'DIFFERS' if h < 0.05 else 'no difference shown'}")


if __name__ == "__main__":
    main()
