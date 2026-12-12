"""
Diabetes sensitivity check for the schizophrenia GC-IPL association.

Diabetes thins the GC-IPL on its own (paper refs 27, 28), and in both
Boudriot releases it occurs only in patients (type 2 diabetes in about
8-11% of patients and no controls), so a logistic adjustment for it rests
on very few people. This check removes everyone with diabetes instead of
adjusting for it. Motivated by the ACCESS2 study (Wolf et al., Nat Commun
2026), which places retinal imaging in diabetes care.

METHOD (fixed before running, 2026-10-24; no result of this script seen):
  Cohorts: Boudriot 2022 (FINDINGS_LOG section 5 cohort) and Boudriot 2024
  (section 10 cohort), one row per participant, eyes averaged.
  Exclusion: anyone with t1d == 1 or t2d == 1 (missing diabetes status is
  also excluded).
  Tests, on what remains:
    (a) Mann-Whitney U, control vs patient, two-sided.
    (b) Adjusted OR per SD of GC-IPL, the logged primary model minus the
        diabetes terms: 2022 age, sex, mac_signal_strength, hypertension,
        smoking, bmi; 2024 the same without mac_signal_strength (not
        released).
  Interpretation fixed in advance: the association is called robust to
  diabetes in a release if (b) has OR < 1 with p < 0.05. No CV, no
  incremental value, nothing else.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from neurovision.explainability.feature_association import adjusted_association_test
from neurovision.pipeline.run_normative_gcipl_zscore import DEFAULT_BOUDRIOT_CSV, build_boudriot_cohort
from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import DEFAULT_DATA_DIR, load_cohort
from neurovision.pipeline.run_schizophrenia_oct_mgcipl_analysis import mann_whitney_with_medians, print_mw_result

COVARIATES_2022 = ["age", "is_female", "mac_signal_strength", "hypertension", "smoking", "bmi"]
COVARIATES_2024 = ["age", "is_female", "hypertension", "smoking", "bmi"]


def without_diabetes(df: pd.DataFrame, name: str) -> pd.DataFrame:
    has = (df["t1d"] == 1) | (df["t2d"] == 1)
    unknown = df["t1d"].isna() | df["t2d"].isna()
    print(f"{name}: n={len(df)}; diabetes in {int((has & (df['label'] == 1)).sum())} patients and "
          f"{int((has & (df['label'] == 0)).sum())} controls; diabetes status missing for {int(unknown.sum())}")
    kept = df[~has & ~unknown].reset_index(drop=True)
    print(f"  after excluding them: n={len(kept)} ({int(kept['label'].sum())} patients, "
          f"{int((kept['label'] == 0).sum())} controls)")
    return kept


def run(name: str, df: pd.DataFrame, value_col: str, covariates: list[str]) -> None:
    print(f"\n=== {name} ===")
    df = df.copy()
    df["group_binary"] = df["label"]
    kept = without_diabetes(df, name)
    print_mw_result(value_col, mann_whitney_with_medians(kept, value_col))
    r = adjusted_association_test(kept, feature_col=value_col, outcome_col="group_binary",
                                  confounders=covariates, standardize=True)
    print(f"  adjusted OR per SD ({', '.join(covariates)}): n={r['n']}, OR={r['odds_ratio']:.3f} "
          f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}], p={r['p_value']:.4f}; "
          f"dropped as constant: {r['dropped_constant_confounders']}")
    robust = r["odds_ratio"] < 1 and r["p_value"] < 0.05
    print(f"  pre-specified criterion (OR < 1 and p < 0.05): {'MET' if robust else 'NOT MET'}")


def main():
    parser = argparse.ArgumentParser(description="Schizophrenia GC-IPL association without participants with diabetes.")
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    parser.add_argument("--boudriot2024-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    b22, _ = build_boudriot_cohort(args.boudriot_csv)
    run("Boudriot 2022", b22, "mgcipl", COVARIATES_2022)
    run("Boudriot 2024", load_cohort(args.boudriot2024_dir), "gcipl", COVARIATES_2024)


if __name__ == "__main__":
    main()
