"""
Real MS-OCT confounder check: does age or gender differ meaningfully
between the MS and HC groups, and if the GCIP<->MS/HC association from
pipeline/run_ms_oct_layer_thickness_test.py survives adjusting for it?

IMPORTANT DATA LIMITATION, investigated at the raw-bytes level (see
data/ms_oct_reader.py's docstring): demographics-2018_June_29.csv has 9
REAL, separate rows with 9 distinct real age/gender values for hc01-
hc09, but the ID FIELD ITSELF is the literal string "hc0" on all 9 —
confirmed not to be a parsing bug (no hidden/non-ASCII bytes; `xxd`/
`cat -A` on the raw file show plain ASCII "hc0" on each row). The
PER-PATIENT link (which specific hc0# a given age belongs to) is
genuinely unrecoverable — guessing a row-order mapping would be exactly
the kind of unverifiable guess this project avoids.

That said, this script now uses BOTH levels of what's actually
recoverable, and reports N explicitly so the two are never confused:
  - GROUP-level tests (Step 1: does HC age/gender differ from MS?) use
    ALL 14 real HC rows via load_demographics_by_diagnosis_group() — no
    per-patient link is needed, since Diagnosis is unambiguous per row.
  - PATIENT-level tests (Step 2: does GCIP thickness's association with
    MS/HC survive adjusting for age?) still use only the 5 HC patients
    whose age CAN be linked to their specific GCIP measurement
    (hc10-hc14) + all 21 MS — a hard, permanent limit given what the
    source file actually contains, not a bug to fix further.

Usage:
    python -m neurovision.pipeline.run_ms_oct_confounder_check
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from neurovision.data.ms_oct_reader import (
    DelineationReadError,
    build_ms_oct_manifest,
    load_demographics_by_diagnosis_group,
    load_patient_delineation,
)
from neurovision.explainability.feature_association import adjusted_association_test
from neurovision.models.retinal_features import build_feature_table


def _load_feature_table() -> pd.DataFrame:
    """Same loading path as run_ms_oct_layer_thickness_test.py, but keeping
    age/gender columns from the manifest alongside the RNFL/GCIP features."""
    manifest = build_ms_oct_manifest()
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

    feature_table = build_feature_table(delineation_stack, list(patient_ids), labels, modality="ms_oct_manual")
    feature_table["age"] = kept_manifest["age"].values
    feature_table["gender"] = kept_manifest["gender"].values
    feature_table["is_female"] = (feature_table["gender"] == "F").astype(float)
    feature_table.loc[feature_table["gender"].isna(), "is_female"] = np.nan
    return feature_table


def main():
    print("[run_ms_oct_confounder_check] Loading REAL MS-OCT manifest + features")
    df = _load_feature_table()

    n_hc_age_known = df.loc[(df["label"] == 0) & df["age"].notna()].shape[0]
    n_hc_total = (df["label"] == 0).sum()
    print(f"\nPatient-LINKED age/gender known for {n_hc_age_known}/{n_hc_total} HC patients "
          f"(the other {n_hc_total - n_hc_age_known} are the hc01-hc09 demographics.csv "
          f"ID-collision patients — real values exist but can't be linked to a specific patient; "
          f"see module docstring) and {int((df['label']==1).sum())}/{int((df['label']==1).sum())} MS patients. "
          f"Step 1 below uses the full GROUP-level data (all 14 HC) instead, since it doesn't need that link.")

    demo_groups = load_demographics_by_diagnosis_group()

    # --- Step 1a: does age differ between groups? Uses ALL 14 real HC rows
    # (load_demographics_by_diagnosis_group needs no per-patient ID link). ---
    print("\n=== Step 1a: age, MS vs HC (Mann-Whitney U, ALL 14 real HC rows + all 21 MS) ===")
    hc_age = demo_groups.loc[demo_groups["group"] == "HC", "Age"]
    ms_age = demo_groups.loc[demo_groups["group"] == "MS", "Age"]
    age_mw = stats.mannwhitneyu(hc_age, ms_age, alternative="two-sided")
    print(f"HC (n={len(hc_age)}) median age: {hc_age.median():.1f} | MS (n={len(ms_age)}) median age: {ms_age.median():.1f}")
    print(f"Mann-Whitney U = {age_mw.statistic:.1f}, two-sided p = {age_mw.pvalue:.4f}")

    # --- Step 1b: does gender differ between groups? Same full-group data. ---
    print("\n=== Step 1b: gender, MS vs HC (Fisher's exact test, ALL 14 real HC rows + all 21 MS) ===")
    hc_gender = demo_groups.loc[demo_groups["group"] == "HC", "Gender"]
    ms_gender = demo_groups.loc[demo_groups["group"] == "MS", "Gender"]
    table = [
        [(hc_gender == "F").sum(), (hc_gender == "M").sum()],
        [(ms_gender == "F").sum(), (ms_gender == "M").sum()],
    ]
    odds_ratio, gender_p = stats.fisher_exact(table)
    print(f"HC (n={len(hc_gender)}): {table[0][0]}F/{table[0][1]}M | MS (n={len(ms_gender)}): {table[1][0]}F/{table[1][1]}M")
    print(f"Fisher's exact test: odds ratio = {odds_ratio:.3f}, p = {gender_p:.4f}")

    # --- Step 2: does the GCIP<->group association survive adjusting for age?
    # Unlike Step 1, this NEEDS a per-patient (age, GCIP) pair, which is
    # exactly what the 9 hc0-collision patients don't have — this stays at
    # n=26 permanently, not from under-effort but because the source file
    # genuinely never recorded which hc0# a given age belongs to. ---
    print(f"\n=== Step 2: GCIP<->MS/HC association, adjusted for age (n={df['age'].notna().sum()} with a PATIENT-LINKED age) ===")
    age_known = df[df["age"].notna()].copy()
    print(f"NOTE: restricted to the {len(age_known)} patients with a patient-linked age "
          f"({int((age_known['label']==0).sum())} HC + {int((age_known['label']==1).sum())} MS) — "
          f"this is a PERMANENT limit (the source file has no per-patient link for the other "
          f"{n_hc_total - n_hc_age_known} HC patients, not a fixable bug), unlike Step 1 above.")

    print("\n-- 2a: unadjusted Mann-Whitney U on this age-known subset (for a fair baseline) --")
    hc_gcip_sub = age_known.loc[age_known["label"] == 0, "gcip_thickness_um"]
    ms_gcip_sub = age_known.loc[age_known["label"] == 1, "gcip_thickness_um"]
    unadj_mw = stats.mannwhitneyu(hc_gcip_sub, ms_gcip_sub, alternative="two-sided")
    print(f"HC (n={len(hc_gcip_sub)}) median GCIP: {hc_gcip_sub.median():.2f} um | "
          f"MS (n={len(ms_gcip_sub)}) median GCIP: {ms_gcip_sub.median():.2f} um")
    print(f"Mann-Whitney U = {unadj_mw.statistic:.1f}, two-sided p = {unadj_mw.pvalue:.4f}")

    print("\n-- 2b: age-adjusted (residualized) Mann-Whitney U --")
    print("Regress GCIP ~ age via OLS on this subset, then Mann-Whitney U on the RESIDUALS "
          "between groups — the standard nonparametric way to 'control for' a covariate "
          "when the primary test itself (Mann-Whitney) has no covariate slot.")
    slope, intercept, r, p_reg, se = stats.linregress(age_known["age"], age_known["gcip_thickness_um"])
    residuals = age_known["gcip_thickness_um"] - (slope * age_known["age"] + intercept)
    age_known = age_known.assign(gcip_resid=residuals)
    hc_resid = age_known.loc[age_known["label"] == 0, "gcip_resid"]
    ms_resid = age_known.loc[age_known["label"] == 1, "gcip_resid"]
    resid_mw = stats.mannwhitneyu(hc_resid, ms_resid, alternative="two-sided")
    print(f"GCIP ~ age: slope={slope:.3f} um/year, r={r:.3f}, p={p_reg:.4f}")
    print(f"Age-adjusted Mann-Whitney U = {resid_mw.statistic:.1f}, two-sided p = {resid_mw.pvalue:.4f}")

    print("\n-- 2c: age-adjusted logistic regression (odds ratio per SD, feature_association.adjusted_association_test) --")
    result = adjusted_association_test(age_known, feature_col="gcip_thickness_um", outcome_col="label", confounders=["age"])
    print(f"n={result['n']}, GCIP odds ratio per SD (adjusted for age) = {result['odds_ratio']:.3f} "
          f"[{result['ci_low']:.3f}, {result['ci_high']:.3f}], p={result['p_value']:.4f}")

    print("\n-- unadjusted equivalent (no age term), same n, for direct comparison --")
    result_unadj = adjusted_association_test(age_known, feature_col="gcip_thickness_um", outcome_col="label", confounders=[])
    print(f"n={result_unadj['n']}, GCIP odds ratio per SD (unadjusted) = {result_unadj['odds_ratio']:.3f} "
          f"[{result_unadj['ci_low']:.3f}, {result_unadj['ci_high']:.3f}], p={result_unadj['p_value']:.4f}")

    print("\n=== Summary ===")
    print(f"Age difference (MS vs HC, full groups, n_HC={len(hc_age)}):    p={age_mw.pvalue:.4f}")
    print(f"Gender difference (MS vs HC, full groups, n_HC={len(hc_gender)}): p={gender_p:.4f}")
    print(f"GCIP vs MS/HC, unadjusted (patient-linked subset, n={result_unadj['n']}):    OR/SD={result_unadj['odds_ratio']:.3f}, p={result_unadj['p_value']:.4f}")
    print(f"GCIP vs MS/HC, age-adjusted (patient-linked subset, n={result['n']}): OR/SD={result['odds_ratio']:.3f}, p={result['p_value']:.4f}")
    print(f"GCIP vs MS/HC, age-adjusted Mann-Whitney (patient-linked subset): p={resid_mw.pvalue:.4f}")


if __name__ == "__main__":
    main()
