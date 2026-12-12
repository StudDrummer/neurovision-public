"""
Pre-specified robustness check of the incremental-value result (FINDINGS_LOG §9):
does GC-IPL still add held-out discrimination when age enters the covariate-only
model as a flexible (restricted cubic spline) term instead of a straight line?

WHY (written 2026-11-26, before any result was seen):
  In Kraemer the MS group mixes young RRMS patients (median 34 y) with older
  progressive patients (PPMS 51 y, SPMS 53 y) around controls (40.5 y). A linear
  age term cannot represent "patients are both younger and older than controls",
  which may explain why age + sex alone reached only AUROC 0.558. If so, the §9
  gain of +0.126 partly reflects a mis-specified comparator, and the headline
  "GC-IPL adds 0.13 AUROC over age and sex" would be overstated. This analysis
  gives the comparator model its best fair chance with a nonlinear age term.

METHOD (fixed now):
  Age basis: Harrell restricted cubic spline, 4 knots at the 5th, 35th, 65th and
  95th percentiles of age in the whole analysis cohort (label-blind; knots use
  no diagnosis information), giving age + 2 nonlinear terms.
  Models, logistic, training-fold-only scaler, identical folds (the §9 recipe via
  run_incremental_value_gcipl.run_comparison):
      A = rcs(age) + sex          B = A + GC-IPL          C = GC-IPL only
  20 repeats of patient-grouped stratified 5-fold CV (seeds 0..19), per-person mean
  held-out probability; patient-level paired bootstrap (1000, seed 0) for
  delta AUROC = B - A; one-sided permutation p (1000 shuffles of GC-IPL, seed 0).
  PRIMARY: Kraemer (GCIPL_new), same cohort as §9 (n = 372 MS / 98 controls).
  Decision rule: the §9 MS increment is called robust to flexible age if the
  delta AUROC bootstrap CI lower bound is > 0.
  SECONDARY (uncorrected, descriptive): Kraemer with center dummies added;
  Boudriot 2022 (mgcipl) and Boudriot 2024 (gcipl) with rcs(age) + sex.
  Nothing else is computed.

Usage:
    python -m neurovision.pipeline.run_incremental_flexible_age --part {kraemer,kraemer_center,b22,b24} \\
        --kraemer-xlsx K --boudriot-csv B22 --boudriot2024-dir B24
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.data.ms_oct_large_reader import AGE_COLUMN, GCIPL_COLUMN, PATIENT_ID_COLUMN, SEX_COLUMN
from neurovision.pipeline.run_incremental_value_gcipl import N_PERMUTATIONS, run_comparison
from neurovision.pipeline.run_normative_gcipl_zscore import build_boudriot_cohort, build_kraemer_cohort

KNOT_PERCENTILES = (5, 35, 65, 95)


def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Harrell restricted cubic spline nonlinear terms (k knots -> k-2 columns),
    scaled by (t_k - t_1)^2 as in Hmisc::rcspline.eval(norm=2)."""
    x = np.asarray(x, dtype=float)
    t = np.asarray(knots, dtype=float)
    k = len(t)
    norm = (t[-1] - t[0]) ** 2
    pos3 = lambda v: np.clip(v, 0, None) ** 3  # noqa: E731
    cols = []
    for j in range(k - 2):
        term = (pos3(x - t[j])
                - pos3(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
                + pos3(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2]))
        cols.append(term / norm)
    return np.column_stack(cols)


def add_age_spline(df: pd.DataFrame, age_col: str) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    ages = df[age_col].to_numpy(dtype=float)
    knots = np.nanpercentile(ages, KNOT_PERCENTILES)
    basis = rcs_basis(ages, knots)
    names = [f"age_rcs{j + 1}" for j in range(basis.shape[1])]
    for j, n in enumerate(names):
        df[n] = basis[:, j]
    print(f"  Age knots (percentiles {KNOT_PERCENTILES}, label-blind): {np.round(knots, 1).tolist()}")
    return df, [age_col] + names


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--part", required=True, choices=["kraemer", "kraemer_center", "b22", "b24"])
    p.add_argument("--kraemer-xlsx", type=Path)
    p.add_argument("--boudriot-csv", type=Path)
    p.add_argument("--boudriot2024-dir", type=Path)
    p.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS)
    a = p.parse_args()
    kw = {"n_permutations": a.n_permutations}
    print(f"[run_incremental_flexible_age] part={a.part}, {a.n_permutations} permutations")

    if a.part.startswith("kraemer"):
        k, k_ext = build_kraemer_cohort(a.kraemer_xlsx)
        k, age_terms = add_age_spline(k, AGE_COLUMN)
        covs = age_terms + [SEX_COLUMN]
        if a.part == "kraemer_center":
            covs = covs + [c for c in k_ext if c.startswith("center_")]
            name = "SECONDARY Kraemer, rcs(age) + sex + center"
        else:
            name = "PRIMARY Kraemer, rcs(age) + sex"
        r = run_comparison(name, k, GCIPL_COLUMN, covs, PATIENT_ID_COLUMN, **kw)
    elif a.part == "b22":
        b, _ = build_boudriot_cohort(a.boudriot_csv)
        b, age_terms = add_age_spline(b, "age")
        r = run_comparison("SECONDARY Boudriot 2022, rcs(age) + sex", b, "mgcipl", age_terms + ["is_female"], "id", **kw)
    else:
        from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import load_cohort
        b = load_cohort(a.boudriot2024_dir)
        b, age_terms = add_age_spline(b, "age")
        r = run_comparison("SECONDARY Boudriot 2024, rcs(age) + sex", b, "gcipl", age_terms + ["is_female"], "id", **kw)

    if a.part == "kraemer":
        print(f"\n  Decision rule (pre-specified): delta CI lower bound > 0 -> "
              f"{'ROBUST' if r['delta_ci_low'] > 0 else 'NOT robust'} "
              f"(delta {r['delta_auroc']:+.3f} [{r['delta_ci_low']:+.3f}, {r['delta_ci_high']:+.3f}])")


if __name__ == "__main__":
    main()
