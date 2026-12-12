"""
Does Model 3's automated classical-feature pipeline
(models/retinal_features.extract_oct_layer_proxy_features) measure real
retinal structure, or noise? Correlates its two features
(mean_reflectivity, axial_profile_width_proxy), computed on the REAL raw
MS-OCT pixel volumes, against the REAL expert-measured RNFL/GCIP
thickness for the SAME patients (data/ms_oct_reader.py's manual
delineations). Same approach as
pipeline/run_classical_vs_expert_validation.py's Part 1 for Bissig
(Pearson + Spearman, both directions) — this dataset has only one
scan/patient (no LIGHT/DARK), so there's no condition split to report.

Usage:
    python -m neurovision.pipeline.run_ms_oct_classical_vs_expert_validation
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import pearsonr, spearmanr

from neurovision.config import IMAGE_SIZE
from neurovision.data.ms_oct_reader import (
    DelineationReadError,
    VolReadError,
    build_ms_oct_manifest,
    load_patient_delineation,
    load_patient_volume,
)
from neurovision.models.retinal_features import extract_ms_oct_manual_layer_features, extract_oct_layer_proxy_features

AUTO_FEATURES = ["mean_reflectivity", "reflectivity_std", "axial_profile_width_proxy"]
EXPERT_MEASURES = ["rnfl_thickness_um", "gcip_thickness_um"]


def build_automated_vs_expert_table() -> pd.DataFrame:
    """One row per patient pairing Model 3's automated proxy features
    (computed on the raw pixel volume, normalized to [0,1] the same way
    build_real_ms_oct_cohort does) against the real expert-measured
    RNFL/GCIP thickness for that same patient."""
    manifest = build_ms_oct_manifest()
    rows = []
    for _, row in manifest.iterrows():
        pid = row["patient_id"]
        try:
            delineation = load_patient_delineation(row["mat_path"])
        except DelineationReadError as e:
            print(f"[classical_vs_expert] SKIPPING {pid}: no delineation ({e})")
            continue
        try:
            volume = load_patient_volume(row["vol_path"])
        except VolReadError as e:
            print(f"[classical_vs_expert] SKIPPING {pid}: no volume ({e})")
            continue

        auto_feats = extract_oct_layer_proxy_features(volume)
        expert_feats = extract_ms_oct_manual_layer_features(delineation)
        rows.append({"patient_id": pid, "group": row["group"], "label": row["label"], **auto_feats, **expert_feats})

    if not rows:
        raise RuntimeError("No patient loaded on both sides (volume AND delineation).")
    return pd.DataFrame(rows)


def report_correlations(df: pd.DataFrame) -> None:
    print(f"\n-- Automated (Model 3 proxy) vs. expert (manual delineation), n={len(df)} --")
    for auto_col in AUTO_FEATURES:
        for expert_col in EXPERT_MEASURES:
            r, p = pearsonr(df[auto_col], df[expert_col])
            rho, p_s = spearmanr(df[auto_col], df[expert_col])
            print(
                f"  {auto_col:28s} vs {expert_col:20s}  "
                f"Pearson r={r:+.3f} (p={p:.3f})   Spearman rho={rho:+.3f} (p={p_s:.3f})"
            )


def main():
    print("[run_ms_oct_classical_vs_expert_validation] Loading REAL MS-OCT volumes + delineations "
          f"(native resolution, no resize — unlike the CNN's {IMAGE_SIZE}x{IMAGE_SIZE} slices)")
    df = build_automated_vs_expert_table()
    print(f"\nLoaded {len(df)} patients ({int((df['label']==0).sum())} HC / {int((df['label']==1).sum())} MS) "
          f"with BOTH a raw volume and an expert delineation.")
    report_correlations(df)

    print("\n=== Interpretation ===")
    print("If the proxy features track the expert measurements (|r| meaningfully > 0, low p),")
    print("that's evidence Model 3's automated pipeline is picking up real retinal structure,")
    print("not noise. If they don't correlate, Model 3's 'layer proxy' features for THIS")
    print("dataset aren't capturing what expert segmentation captures — consistent with them")
    print("being documented as a coarse proxy (models/retinal_features.py), not validated")
    print("layer segmentation.")


if __name__ == "__main__":
    main()
