"""
Does the SHAPE of the light-minus-dark reflectivity-vs-depth profile
predict AD/HC — not just its scalar mean (already tested as
rnfl_diff/whole_diff in run_classical_vs_expert_validation.py Part 2)?

CORRECTED 2026-09-14: this script (and bissig_xlsx_reader.py's docstring,
now also fixed) previously called profile_dark/profile_light a "spatial
thickness profile". That was wrong — checked directly against the
archive's own data dictionary (PROFILE_DATA_for_Dryad_Experiments_1_3_4
.xlsx, sheet COLUMN_INFO): these 90 columns are documented there as
"Reflectivity at X%Depth", an axial reflectivity (A-scan intensity)
curve, not a thickness measurement. "Shape" below still means the same
thing mechanically (90 elementwise light-minus-dark values tested as
individual/grouped features), but what a positive result would mean is
different: a reflectivity/brightness pattern difference, not a thickness
pattern difference. See bissig_xlsx_reader.py's module docstring and
estimate_gcipl_thickness() for the corrected description and how this
same reflectivity curve is used (together with the real whole/RNFL/
RPEtoOLM scalars) to approximate GC-IPL thickness specifically.

data/bissig_xlsx_reader.py's read_patient_thickness already returns
profile_dark / profile_light: a 90-point reflectivity-vs-%-depth profile
per condition per patient (rows 7-96 of the BRIGHT sheet). This script
builds profile_diff = profile_light -
profile_dark (elementwise, 90 points) for all 28 real primary-group
patients and tests it three ways, all against the real Bissig cohort
(N=28: 14 AD, 14 HC), all reported with the exact same odds-ratio /
in-sample-AUROC / patient-grouped-5-fold-CV-AUROC machinery as Part 2 of
run_classical_vs_expert_validation.py (cv_auroc/in_sample_auroc there are
now generalized to accept a list of feature columns, not just one, so
this script imports and reuses them directly rather than re-implementing):

  (a) Whole-profile mean diff — the "just the mean" baseline for
      comparison (profile_mean_diff): a single scalar, same treatment as
      rnfl_diff/whole_diff.
  (b) Full profile SHAPE as 90 simultaneous features — one multivariate
      logistic regression over every point of profile_diff, standardized
      per-feature on the training fold only. No odds ratio is reported
      here (not a meaningful single number for 90 coefficients); AUROC is
      the metric. With N=28 and 90 features this is a p>>n regime, so the
      gap between in-sample and cross-validated AUROC is the important
      number, not either one alone.
  (c) Specific regions tested separately — the 90 points split into 5
      equal, contiguous, ORDER-preserving bins (18 points each) rather
      than the single whole-profile average. These are %-depth bins of
      the reflectivity curve (see CORRECTED note above), not lateral
      eccentricity regions, so these bins are labeled by index order
      (profile_region_1..5, row-index-ascending) rather than named
      anatomical regions — that mapping isn't confirmed anywhere in this
      codebase and asserting one here would be an unverified claim, not a
      real one. 5 regions + 1 whole-profile-mean = 6 tests on N=28 is a
      real multiple-comparisons exposure; a Bonferroni-style
      alpha/6 ≈ 0.0083 threshold is printed alongside the raw p-values as
      a caution, not applied to suppress or filter anything.

Usage:
    python -m neurovision.pipeline.run_profile_shape_vs_ad
    python -m neurovision.pipeline.run_profile_shape_vs_ad --xlsx-raw-dir /path/to/bissig_xlsx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.data.bissig_xlsx_reader import PROFILE_ROWS, build_bissig_thickness_table
from neurovision.explainability.feature_association import adjusted_association_test
from neurovision.pipeline.run_classical_vs_expert_validation import (
    DEFAULT_XLSX_RAW_DIR,
    cv_auroc,
    in_sample_auroc,
)

N_PROFILE_POINTS = len(PROFILE_ROWS)  # 90, confirmed real (see bissig_xlsx_reader.py)
N_REGIONS = 5
BONFERRONI_ALPHA = 0.05 / (N_REGIONS + 1)


def build_profile_diff_table(xlsx_raw_dir: Path) -> pd.DataFrame:
    """One row per patient: patient_id/label plus profile_diff_00..89
    (light-minus-dark, elementwise) and the region/whole-mean summaries
    tested below, all derived from the SAME real per-patient 90-point
    profiles already returned by build_bissig_thickness_table — no new
    data source, just a different way of looking at what's already
    loaded."""
    thickness = build_bissig_thickness_table(raw_dir=xlsx_raw_dir, include_excluded_groups=False)

    profile_diffs = np.stack(
        [light - dark for light, dark in zip(thickness["profile_light"], thickness["profile_dark"])]
    )
    if profile_diffs.shape[1] != N_PROFILE_POINTS:
        raise RuntimeError(
            f"Expected {N_PROFILE_POINTS} profile points (bissig_xlsx_reader.PROFILE_ROWS), "
            f"got {profile_diffs.shape[1]} — the real layout may have changed."
        )
    if np.isnan(profile_diffs).any():
        raise RuntimeError(
            "NaN in profile_diff for at least one of the 28 primary-group patients "
            "(none observed when this was written) — a partial spatial-profile gap "
            "slipped through; adjusted_association_test/cv_auroc below assume complete "
            "profiles, so investigate before trusting the numbers."
        )

    df = thickness[["patient_id", "group", "label"]].copy()
    profile_cols = [f"profile_diff_{i:02d}" for i in range(N_PROFILE_POINTS)]
    df[profile_cols] = profile_diffs

    df["profile_mean_diff"] = profile_diffs.mean(axis=1)

    region_bounds = np.linspace(0, N_PROFILE_POINTS, N_REGIONS + 1, dtype=int)
    region_cols = []
    for i in range(N_REGIONS):
        lo, hi = region_bounds[i], region_bounds[i + 1]
        col = f"profile_region_{i + 1}"
        df[col] = profile_diffs[:, lo:hi].mean(axis=1)
        region_cols.append(col)

    return df, profile_cols, region_cols


def _report_univariate(df: pd.DataFrame, feature_col: str, name: str) -> None:
    result = adjusted_association_test(df, feature_col=feature_col, outcome_col="label", confounders=[])
    flag = " *** below Bonferroni threshold ***" if result["p_value"] < BONFERRONI_ALPHA else ""
    print(f"\n-- {name} --")
    print(
        f"  n={result['n']}, odds ratio per SD={result['odds_ratio']:.3f} "
        f"[{result['ci_low']:.3f}, {result['ci_high']:.3f}], p={result['p_value']:.4f}{flag}"
    )
    print(f"  In-sample AUROC (optimistic):        {in_sample_auroc(df, feature_col):.3f}")
    print(f"  Patient-grouped 5-fold CV AUROC:     {cv_auroc(df, feature_col):.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="Does the SHAPE of the light-minus-dark spatial thickness profile predict AD/HC, not just its mean?"
    )
    parser.add_argument("--xlsx-raw-dir", type=Path, default=DEFAULT_XLSX_RAW_DIR)
    args = parser.parse_args()

    df, profile_cols, region_cols = build_profile_diff_table(args.xlsx_raw_dir)

    print("=" * 78)
    print("(a) Whole-profile MEAN diff — the 'just the mean' baseline")
    print("=" * 78)
    _report_univariate(df, "profile_mean_diff", "profile_mean_diff (90-point average, light - dark)")

    print("\n" + "=" * 78)
    print(f"(b) Full profile SHAPE as {N_PROFILE_POINTS} simultaneous features (one multivariate logistic regression)")
    print("=" * 78)
    print(f"  n={len(df)}, {N_PROFILE_POINTS} features (p >> n — read the CV/in-sample gap, not either alone)")
    print(f"  In-sample AUROC (optimistic):        {in_sample_auroc(df, profile_cols):.3f}")
    print(f"  Patient-grouped 5-fold CV AUROC:     {cv_auroc(df, profile_cols):.3f}")

    print("\n" + "=" * 78)
    print(f"(c) {N_REGIONS} contiguous profile regions tested separately (index-ordered bins, not named anatomy)")
    print(f"    Bonferroni-style caution threshold for {N_REGIONS + 1} tests total (including (a)): p < {BONFERRONI_ALPHA:.4f}")
    print("=" * 78)
    for i, col in enumerate(region_cols):
        lo = i * (N_PROFILE_POINTS // N_REGIONS) + 1
        hi = (i + 1) * (N_PROFILE_POINTS // N_REGIONS)
        _report_univariate(df, col, f"{col} (profile points {lo}-{hi} of {N_PROFILE_POINTS}, light - dark)")


if __name__ == "__main__":
    main()
