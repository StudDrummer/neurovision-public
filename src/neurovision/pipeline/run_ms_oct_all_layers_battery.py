"""
Extend the real MS-OCT expert layer-thickness analysis
(pipeline/run_ms_oct_layer_thickness_test.py, which tested RNFL and GCIP)
to the remaining 6 delineated layers: INL, OPL, ONL, IS, OS, RPE (see
data/ms_oct_reader.LAYER_NAMES — the 8 real layers this dataset supports;
RNFL and GCIP were the two pre-specified by real MS-OCT clinical
literature and are already covered elsewhere).

For each of the 6, runs the SAME two checks GCIP got:
  1. Univariate 5-fold patient-grouped CV + label-permutation test
     (reusing run_ms_oct_layer_thickness_test.mean_cv_auroc/
     run_cv_permutation_test — same procedure, same code).
  2. Mann-Whitney U test, MS vs. HC, independent of the CV/ML pipeline.

This is EXPLORATORY (unlike RNFL/GCIP, these 6 weren't pre-specified by
external literature) — testing 6 hypotheses at once inflates the false-
positive rate, so both Bonferroni and Benjamini-Hochberg FDR correction
are applied to the 6 Mann-Whitney p-values (the more direct, ML-free
test) before anything here is called "significant." The permutation-test
p-values are reported too but Mann-Whitney is what's corrected and headlined,
since the permutation p-value's own resolution floor (1/(n_perm+1)) makes
small corrected thresholds unreachable at n_perm=100 without raising
n_perm further.

Usage:
    python -m neurovision.pipeline.run_ms_oct_all_layers_battery
    python -m neurovision.pipeline.run_ms_oct_all_layers_battery --n_permutations 200
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from neurovision.data.ms_oct_reader import DelineationReadError, LAYER_NAMES, build_ms_oct_manifest, load_patient_delineation
from neurovision.models.retinal_features import build_feature_table
from neurovision.pipeline.run_leakage_audit import audit_manifest, print_audit_report
from neurovision.pipeline.run_ms_oct_layer_thickness_test import run_cv_permutation_test

# RNFL and GCIP were pre-specified (real MS-OCT literature) and already
# tested in run_ms_oct_layer_thickness_test.py — everything else in
# LAYER_NAMES is the "remaining" exploratory set this script covers.
REMAINING_LAYERS = [name for name in LAYER_NAMES if name not in ("RNFL", "GCIP")]


def _load_all_layer_feature_table() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    manifest = build_ms_oct_manifest()
    print("Running leakage audit before touching any model...")
    report = audit_manifest(manifest)
    print_audit_report(report)
    if not report["passed"]:
        raise SystemExit("Leakage audit FAILED - fix the issues above before training. Aborting.")

    delineations, kept_rows = [], []
    for _, row in manifest.iterrows():
        try:
            delineations.append(load_patient_delineation(row["mat_path"]))
            kept_rows.append(row)
        except DelineationReadError as e:
            print(f"  SKIPPING {row['patient_id']}: {e}")
    kept_manifest = pd.DataFrame(kept_rows).reset_index(drop=True)

    common_n = min(d.shape[0] for d in delineations)
    delineation_stack = np.stack([d[:common_n] for d in delineations])
    labels = kept_manifest["label"].values
    patient_ids = kept_manifest["patient_id"].values

    feature_table = build_feature_table(delineation_stack, list(patient_ids), labels, modality="ms_oct_all_layers")
    return feature_table, labels, patient_ids


def main():
    parser = argparse.ArgumentParser(description="Real MS-OCT: test the 6 non-RNFL/GCIP delineated layers.")
    parser.add_argument("--n_permutations", type=int, default=100)
    args = parser.parse_args()

    print("[run_ms_oct_all_layers_battery] Loading REAL MS-OCT manifest + all-layer features")
    feature_table, labels, patient_ids = _load_all_layer_feature_table()
    print(f"\nTesting the {len(REMAINING_LAYERS)} remaining layers: {REMAINING_LAYERS}")

    rows = []
    for layer in REMAINING_LAYERS:
        col = f"{layer.lower()}_thickness_um"

        cv_result = run_cv_permutation_test(
            feature_table, labels, patient_ids, [col],
            n_permutations=args.n_permutations, label=f"{layer} alone",
        )

        hc_vals = feature_table.loc[feature_table["label"] == 0, col]
        ms_vals = feature_table.loc[feature_table["label"] == 1, col]
        mw = stats.mannwhitneyu(hc_vals, ms_vals, alternative="two-sided")
        print(f"[{layer}] Mann-Whitney U={mw.statistic:.1f}, p={mw.pvalue:.4f} "
              f"(HC median={hc_vals.median():.2f} um, MS median={ms_vals.median():.2f} um)")

        rows.append({
            "layer": layer,
            "hc_median_um": hc_vals.median(),
            "ms_median_um": ms_vals.median(),
            "cv_auroc": cv_result["real_auroc"],
            "cv_permutation_p": cv_result["p_value"],
            "mannwhitney_u": mw.statistic,
            "mannwhitney_p": mw.pvalue,
        })

    results = pd.DataFrame(rows)

    # Multiple-comparisons correction across the 6 exploratory layers,
    # on the Mann-Whitney p-values (see module docstring for why).
    bonferroni_reject, bonferroni_p, _, _ = multipletests(results["mannwhitney_p"], alpha=0.05, method="bonferroni")
    bh_reject, bh_p, _, _ = multipletests(results["mannwhitney_p"], alpha=0.05, method="fdr_bh")
    results["mannwhitney_p_bonferroni"] = bonferroni_p
    results["mannwhitney_p_bonferroni_sig"] = bonferroni_reject
    results["mannwhitney_p_fdr_bh"] = bh_p
    results["mannwhitney_p_fdr_bh_sig"] = bh_reject

    print("\n=== Summary: 6 remaining layers, sorted by raw Mann-Whitney p ===")
    print(results.sort_values("mannwhitney_p").to_string(index=False, formatters={
        "hc_median_um": "{:.2f}".format, "ms_median_um": "{:.2f}".format,
        "cv_auroc": "{:.3f}".format, "cv_permutation_p": "{:.4f}".format,
        "mannwhitney_u": "{:.1f}".format, "mannwhitney_p": "{:.4f}".format,
        "mannwhitney_p_bonferroni": "{:.4f}".format, "mannwhitney_p_fdr_bh": "{:.4f}".format,
    }))

    n_raw_sig = int((results["mannwhitney_p"] < 0.05).sum())
    n_bonf_sig = int(bonferroni_reject.sum())
    n_bh_sig = int(bh_reject.sum())
    print(f"\nMULTIPLE-COMPARISONS NOTE: {n_raw_sig}/6 layers have raw Mann-Whitney p<0.05. "
          f"Testing 6 hypotheses at once means ~{6*0.05:.1f} 'significant' results are expected by "
          f"chance alone even under the null — raw p-values here should NOT be called significant "
          f"without correction. After Bonferroni (x6): {n_bonf_sig}/6 survive. "
          f"After Benjamini-Hochberg FDR (x6): {n_bh_sig}/6 survive.")
    print("For reference, RNFL and GCIP (tested separately, pre-specified by real MS-OCT literature, "
          "not part of this exploratory 6) are NOT included in this correction — correcting across all "
          "8 layers ever examined would be even more conservative; re-run with that framing if a fully "
          "conservative reviewer's threshold is needed.")


if __name__ == "__main__":
    main()
