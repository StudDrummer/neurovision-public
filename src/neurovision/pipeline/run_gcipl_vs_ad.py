"""
Does GC-IPL (ganglion cell + inner plexiform layer) thickness predict
AD/HC in the real Bissig cohort -- the layer a large, current published
study implicates specifically in Alzheimer's risk, distinct from RNFL
and whole-retina thickness (already tested in
run_classical_vs_expert_validation.py Part 2)?

GC-IPL is NOT directly present anywhere in the real Bissig .xlsx files --
checked directly against the archive's own data dictionary before writing
any of this (see data/bissig_xlsx_reader.py's module docstring). The file
only tabulates three expert-measured scalars (whole, RPEtoOLM, RNFL) plus
a reflectivity-vs-%-depth curve, rows 7-96, which was previously
mislabeled in this codebase as a "spatial thickness profile" (now
corrected -- see bissig_xlsx_reader.py and run_profile_shape_vs_ad.py).
data/bissig_xlsx_reader.estimate_gcipl_thickness() APPROXIMATES GC-IPL by
locating the IPL reflectivity peak and the following IPL/INL trough
within that curve, anchored by the real whole/RNFL/RPEtoOLM scalars. This
is NOT clinical-grade segmentation and there is no manually-segmented
GC-IPL ground truth anywhere in this archive to validate it against --
its only validation is internal consistency: across all 56 real
(patient, condition) profiles, the detected boundary lands at depth
31.8% +/- 0.7 SD (peak) and 42.8% +/- 0.6 SD (IPL/INL transition), and the
within-patient LIGHT-vs-DARK difference is small (median 0.6 microns)
even though light/dark is a physiological manipulation that should not
change retinal layer structure at all -- both are exactly what a real,
stable anatomical landmark should look like, not noise. Read the printed
diagnostics below before trusting any single number.

Tests three GC-IPL summaries, each with the EXACT same real,
patient-grouped machinery already used for the other real Bissig
findings in this codebase (adjusted_association_test's odds ratio + CI +
p-value, in_sample_auroc, and cv_auroc's patient-grouped 5-fold CV AUROC
-- imported from run_classical_vs_expert_validation.py, not
re-implemented):
  - gcipl_dark: absolute GC-IPL thickness in the standard (dark/no extra
    light) condition -- the one most comparable to a typical clinical OCT
    exam, and the most direct analogue of what the published finding
    measures.
  - gcipl_light: absolute GC-IPL thickness under the light condition.
  - gcipl_diff: light-minus-dark, for consistency with the existing
    rnfl_diff/whole_diff/profile_mean_diff paradigm in this codebase.

N=28 real primary-group patients (14 AD, 14 HC) if every patient's
estimate succeeds; patients where estimate_gcipl_thickness() couldn't
locate a confident boundary for either condition are dropped and reported
explicitly, not silently.

Usage:
    python -m neurovision.pipeline.run_gcipl_vs_ad
    python -m neurovision.pipeline.run_gcipl_vs_ad --xlsx-raw-dir /path/to/bissig_xlsx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.data.bissig_xlsx_reader import build_bissig_thickness_table
from neurovision.explainability.feature_association import adjusted_association_test
from neurovision.pipeline.run_classical_vs_expert_validation import (
    DEFAULT_XLSX_RAW_DIR,
    cv_auroc,
    in_sample_auroc,
)

GCIPL_FEATURES = [
    ("gcipl_dark", "GC-IPL, dark condition (absolute)"),
    ("gcipl_light", "GC-IPL, light condition (absolute)"),
    ("gcipl_diff", "GC-IPL (light - dark)"),
]


def build_gcipl_table(xlsx_raw_dir: Path) -> pd.DataFrame:
    """One row per real primary-group patient with gcipl_dark/gcipl_light
    (already computed by build_bissig_thickness_table via
    estimate_gcipl_thickness) plus gcipl_diff. Patients where estimation
    failed for either condition are dropped and reported by name, not
    silently -- same "skip and print why" convention as the rest of this
    codebase, since forcing a value here would hide a real estimation
    failure inside what looks like a normal number."""
    thickness = build_bissig_thickness_table(raw_dir=xlsx_raw_dir, include_excluded_groups=False)

    failed = thickness[
        thickness["gcipl_dark_reason"].ne("ok") | thickness["gcipl_light_reason"].ne("ok")
    ]
    for _, row in failed.iterrows():
        reasons = []
        if row["gcipl_dark_reason"] != "ok":
            reasons.append(f"dark: {row['gcipl_dark_reason']}")
        if row["gcipl_light_reason"] != "ok":
            reasons.append(f"light: {row['gcipl_light_reason']}")
        print(f"[run_gcipl_vs_ad] DROPPING {row['patient_id']}: " + "; ".join(reasons))

    df = thickness[~thickness.index.isin(failed.index)].copy()
    if df.empty:
        raise RuntimeError("GC-IPL estimation failed for every patient -- nothing to test.")
    df["gcipl_diff"] = df["gcipl_light"] - df["gcipl_dark"]
    return df


def print_boundary_diagnostics(xlsx_raw_dir: Path) -> None:
    """Print the detected peak/boundary depth-% for every (patient,
    condition) so a reader can sanity-check the approximation is landing
    on a consistent anatomical location before trusting the numbers below
    -- rather than asking them to trust a bare thickness value."""
    from neurovision.data.bissig_xlsx_reader import DEPTH_POSITIONS, estimate_gcipl_thickness

    thickness = build_bissig_thickness_table(raw_dir=xlsx_raw_dir, include_excluded_groups=False)
    print(f"{'patient':10s} {'cond':6s} {'IPL peak %':>11s} {'GC-IPL end %':>13s} {'OLM %':>7s} {'GC-IPL um':>10s}")
    peak_depths, end_depths = [], []
    for _, row in thickness.iterrows():
        for cond in ("dark", "light"):
            r = estimate_gcipl_thickness(
                row[f"whole_{cond}"], row[f"rnfl_{cond}"], row[f"rpetoolm_{cond}"],
                row[f"profile_{cond}"], DEPTH_POSITIONS,
            )
            if r["reason"] != "ok":
                print(f"{row['patient_id']:10s} {cond:6s} FAILED: {r['reason']}")
                continue
            print(
                f"{row['patient_id']:10s} {cond:6s} {r['d_rnfl_end']:11.1f} "
                f"{r['d_gcipl_end']:13.1f} {r['d_olm']:7.1f} {r['gcipl']:10.1f}"
            )
            peak_depths.append(r["d_gcipl_end"])
    if peak_depths:
        print(
            f"\nGC-IPL/INL boundary depth: mean={np.mean(peak_depths):.1f}% "
            f"sd={np.std(peak_depths):.1f}% across {len(peak_depths)} (patient, condition) pairs"
        )


def main():
    parser = argparse.ArgumentParser(
        description="GC-IPL (approximated) vs AD/HC on the real Bissig cohort, same real patient-grouped test as the rest of this codebase."
    )
    parser.add_argument("--xlsx-raw-dir", type=Path, default=DEFAULT_XLSX_RAW_DIR)
    args = parser.parse_args()

    print("=" * 78)
    print("DIAGNOSTIC: detected GC-IPL boundary depth per (patient, condition)")
    print("Read this before trusting the numbers below -- a tight, consistent")
    print("cluster is what a real anatomical landmark looks like; scatter means")
    print("the approximation is unreliable for this cohort.")
    print("=" * 78)
    print_boundary_diagnostics(args.xlsx_raw_dir)

    print("\n" + "=" * 78)
    print("GC-IPL (approximated) vs AD/HC -- real, patient-grouped test")
    print("(NOT clinical-grade segmentation -- see module docstring)")
    print("=" * 78)
    df = build_gcipl_table(args.xlsx_raw_dir)
    print(f"n={len(df)} (of 28 real primary-group patients)")

    for feature_col, name in GCIPL_FEATURES:
        result = adjusted_association_test(df, feature_col=feature_col, outcome_col="label", confounders=[])
        print(f"\n-- {name} --")
        print(
            f"  n={result['n']}, odds ratio per SD={result['odds_ratio']:.3f} "
            f"[{result['ci_low']:.3f}, {result['ci_high']:.3f}], p={result['p_value']:.4f}"
        )
        print(f"  In-sample AUROC (optimistic):        {in_sample_auroc(df, feature_col):.3f}")
        print(f"  Patient-grouped 5-fold CV AUROC:     {cv_auroc(df, feature_col):.3f}")


if __name__ == "__main__":
    main()
