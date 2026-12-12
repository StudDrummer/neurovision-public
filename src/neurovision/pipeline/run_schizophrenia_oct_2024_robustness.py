"""
Pre-specified ROBUSTNESS CHECK of the Boudriot 2022 GC-IPL finding on the
Boudriot et al. 2024 release (Zenodo 7510469). This is the SAME Munich
cohort (DRKS00024177), expanded to ~233 participants and re-segmented
with the Iowa Reference Algorithms instead of the device software. It is
NOT an independent replication: most 2022 participants are presumably
included again, and the two releases use different pseudonymous ids
(0 of 137 2022 ids appear in the 2024 file, checked 2026-10-20), so the
new participants cannot be separated out. What it can show is whether the
2022 result survives a larger sample from the same study and an
independent segmentation algorithm.

METHOD (fixed before looking at any result, 2026-10-20):
  Cohort: data/schizophrenia_oct_2024_reader.build_participant_cohort --
  one row per participant, both usable eyes averaged (never one row per
  eye), schizophrenia + schizoaffective disorder vs healthy control, brief
  psychotic disorder excluded (as in 2022), complete-case per analysis.
  Primary measure: gcipl = GCL + IPL thickness, ETDRS-area-weighted mean
  over the 9 subfields of the 6 mm grid.

  PRIMARY (the same battery as the 2022 primary, run_schizophrenia_oct_
  mgcipl_analysis.py (a)-(c)):
    (a) Mann-Whitney U, control vs patient, two-sided.
    (b) gcipl-alone logistic, patient-grouped stratified 5-fold CV
        repeated 20x, pooled out-of-fold AUROC, patient-level bootstrap
        95% CI (1000), one-sided label-permutation p (1000).
    (c) Adjusted OR per SD of gcipl: diagnosis ~ gcipl + age + sex + t1d
        + t2d + hypertension + smoking + bmi. This is the 2022 confounder
        set minus mac_signal_strength, which the 2024 release does not
        include. t1d is 0 for everyone, so adjusted_association_test drops
        it and reports that.
    The 2022 result counts as ROBUST if (c) has OR < 1 with p < 0.05.
    Otherwise it is reported as not reproduced. (a) and (b) are reported
    alongside.
  SECONDARY:
    - GCL and IPL separately, adjusted ORs with the (c) model, Holm over 2.
    - Incremental value (pipeline/run_incremental_value_gcipl.run_comparison,
      identical recipe to FINDINGS_LOG section 9): age + sex vs age + sex
      + gcipl ("demographic"), and the extended set age + sex + t1d + t2d
      + hypertension + smoking + bmi vs that + gcipl ("extended").
      Uncorrected.
  Nothing else is computed here. ERG, MRI, PANSS, polygenic score and the
  ophthalmic-examination file are not used.

Each part can be run on its own (--part) so that every job fits the
cloud job time limit; the parts share no state.

Usage:
    python -m neurovision.pipeline.run_schizophrenia_oct_2024_robustness \\
        --data-dir ~/neurovision_data/schizophrenia_oct_2024 --part all
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from neurovision.data.schizophrenia_oct_2024_reader import build_participant_cohort, load_clinical, load_oct
from neurovision.explainability.feature_association import adjusted_association_test
from neurovision.pipeline.run_incremental_value_gcipl import run_comparison
from neurovision.pipeline.run_schizophrenia_oct_mgcipl_analysis import (
    mann_whitney_with_medians,
    mgcipl_cv_auroc,
    print_confounder_result,
    print_cv_result,
    print_mw_result,
)
from neurovision.stats.hardening import adjust_pvalues

DEFAULT_DATA_DIR = Path.home() / "neurovision_data" / "schizophrenia_oct_2024"
N_REPEATS = 20
N_BOOTSTRAP = 1000
N_PERMUTATIONS = 1000

CONFOUNDERS = ["age", "is_female", "t1d", "t2d", "hypertension", "smoking", "bmi"]
DEMOGRAPHIC = ["age", "is_female"]
EXTENDED = ["age", "is_female", "t1d", "t2d", "hypertension", "smoking", "bmi"]


def load_cohort(data_dir: Path) -> pd.DataFrame:
    clinical = load_clinical(data_dir / "clinical.csv")
    oct_df = load_oct(data_dir / "oct.csv")
    df = build_participant_cohort(clinical, oct_df)
    df["label"] = df["group_binary"]
    print(f"Participant-level cohort: n={len(df)} "
          f"({int((df['group'] == 'patient').sum())} patient, {int((df['group'] == 'control').sum())} control); "
          f"eyes per participant: {df['n_eyes'].value_counts().to_dict()}")
    return df


def adjusted_or(df: pd.DataFrame, feature_col: str) -> dict:
    r = adjusted_association_test(df, feature_col=feature_col, outcome_col="group_binary",
                                  confounders=CONFOUNDERS, standardize=True)
    r["n_total"] = len(df)
    r["n_missing"] = len(df) - r["n"]
    return r


def run_primary(df: pd.DataFrame, n_permutations: int) -> None:
    print(f"\n{'=' * 78}\nPRIMARY (a) Mann-Whitney, gcipl\n{'=' * 78}")
    print_mw_result("gcipl", mann_whitney_with_medians(df, "gcipl"))

    print(f"\n{'=' * 78}\nPRIMARY (b) gcipl-alone repeated-CV AUROC\n{'=' * 78}")
    cv_df = df.rename(columns={"gcipl": "mgcipl"})
    print_cv_result(mgcipl_cv_auroc(cv_df, n_repeats=N_REPEATS, n_bootstrap=N_BOOTSTRAP,
                                    n_permutations=n_permutations))

    print(f"\n{'=' * 78}\nPRIMARY (c) adjusted OR per SD, gcipl\n{'=' * 78}")
    c = adjusted_or(df, "gcipl")
    print_confounder_result(c)
    print(f"Dropped as constant: {c['dropped_constant_confounders']}")
    robust = c["odds_ratio"] < 1 and c["p_value"] < 0.05
    print(f"Pre-specified robustness criterion (OR < 1 and p < 0.05): {'MET' if robust else 'NOT MET'}")

    print(f"\n{'=' * 78}\nSECONDARY GCL and IPL separately (Holm over 2)\n{'=' * 78}")
    layers = [adjusted_or(df, col) for col in ("gcl", "ipl")]
    holm = adjust_pvalues([r["p_value"] for r in layers], "holm")
    for r, h in zip(layers, holm):
        print(f"{r['feature']}: n={r['n']}, OR/SD={r['odds_ratio']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}], "
              f"p={r['p_value']:.4f}, Holm p={float(h):.4f}")


def main():
    parser = argparse.ArgumentParser(description="Pre-specified Boudriot 2024 robustness check (same cohort as 2022).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--part", choices=["primary", "incremental-demographic", "incremental-extended", "all"],
                        default="all")
    parser.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS)
    args = parser.parse_args()

    print(f"[run_schizophrenia_oct_2024_robustness] part={args.part}; {N_REPEATS} repeats, "
          f"{N_BOOTSTRAP} bootstrap resamples, {args.n_permutations} permutations.")
    df = load_cohort(args.data_dir)
    kw = {"n_permutations": args.n_permutations}

    if args.part in ("primary", "all"):
        run_primary(df, args.n_permutations)
    results = []
    if args.part in ("incremental-demographic", "all"):
        results.append(run_comparison("SECONDARY Boudriot 2024 (gcipl), demographic", df, "gcipl", DEMOGRAPHIC, "id",
                                      **kw))
    if args.part in ("incremental-extended", "all"):
        results.append(run_comparison("SECONDARY Boudriot 2024 (gcipl), extended", df, "gcipl", EXTENDED, "id", **kw))
    if results:
        pd.set_option("display.width", 220)
        print(pd.DataFrame(results)[[
            "analysis", "n_disease", "n_control", "auroc_A", "auroc_B", "auroc_C",
            "delta_auroc", "delta_ci_low", "delta_ci_high", "perm_p", "brier_A", "brier_B", "brier_delta",
            "brier_delta_ci_low", "brier_delta_ci_high",
        ]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
