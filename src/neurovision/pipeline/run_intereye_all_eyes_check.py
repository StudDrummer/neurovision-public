"""
Pre-specified check of the inter-eye result (FINDINGS_LOG section 18 A3) against an
artefact of the optic-neuritis eye exclusion.

WHY (written 2026-11-27, before any result was seen):
  In Kraemer, the dataset's HistoryofON_GCIPL flag equals inter-eye difference (IED)
  >= 4 um exactly (section 18, post-hoc check). The section 17 normative z-score was
  computed after removing every flagged eye, so for each IED-flagged patient z reads
  the BETTER eye. The combined rule "z < -1.645 OR IED >= 4" (sensitivity 0.27 -> 0.42
  at specificity 0.96) may therefore partly reflect that z was made blind to the thin
  eye by construction. An outside review (2026-11-27) asked whether the gain survives
  without that artefact. This check recomputes z from the mean of BOTH baseline eyes
  (no optic-neuritis exclusion) and repeats the combined-rule comparison.

METHOD (fixed now):
  People: Kraemer baseline (select_baseline_included_rows), both eyes measured
  (inter_eye from run_asymmetry_longitudinal), complete age, sex, center.
  z_all: GC-IPL averaged over BOTH baseline eyes, no optic-neuritis exclusion;
  normative model fitted on training-fold controls only (GC-IPL ~ age + sex + center
  dummies), held out, 20 repeats of the seeded person-grouped 5-fold splits (seeds
  0..19), mean z per person: identical recipe to section 17B except the eye set.
  Flag: z_all < -1.645.
  PRIMARY: in MS, sensitivity of z_all alone vs combined (z_all flag OR IED >= 4);
  in controls, specificity of each; exact McNemar on patients. 2000 bootstrap
  resamples of people, stratified by group, seed 0: percentile 95% CI of the
  sensitivity gain (combined - z_all) and of the specificity change.
  Decision rule: the inter-eye gain is called "not explained by the eye exclusion"
  if the bootstrap CI lower bound of the sensitivity gain is > 0 and the combined
  rule's specificity point estimate is >= 0.90.
  DESCRIPTIVE: how many IED-flagged patients z_all already flags; the same comparison
  restricted to the section 18 A3 people (those who also have a section 17 z), so the
  two can be set side by side. Nothing else is computed.

Usage:
    python -m neurovision.pipeline.run_intereye_all_eyes_check --kraemer-xlsx K
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    CENTER_COLUMN,
    DIAGNOSIS_COLUMN,
    EYE_SIDE_COLUMN,
    GCIPL_COLUMN,
    PATIENT_ID_COLUMN,
    SEX_COLUMN,
    assign_ms_vs_control_group,
    average_eyes_to_participant,
    load_main_data,
    select_baseline_included_rows,
)
from neurovision.pipeline.run_asymmetry_longitudinal import heldout_z, inter_eye, wilson
from neurovision.pipeline.run_normative_gcipl_zscore import DEFAULT_KRAEMER_XLSX
from neurovision.stats.hardening import seeded_group_splits
from neurovision.stats.normative import NORMATIVE_Z_CUTOFF, repeated_normative_zscore_cv

N_REPEATS = 20
SEED = 0
N_BOOT = 2000


def build(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    base = select_baseline_included_rows(raw)
    ied = inter_eye(base, PATIENT_ID_COLUMN, EYE_SIDE_COLUMN, GCIPL_COLUMN)
    person = average_eyes_to_participant(base[base[PATIENT_ID_COLUMN].isin(ied[PATIENT_ID_COLUMN])])
    person = person.merge(ied, on=PATIENT_ID_COLUMN)
    person["label"] = assign_ms_vs_control_group(person[DIAGNOSIS_COLUMN]).map({"control": 0, "MS": 1})
    dummies = pd.get_dummies(person[CENTER_COLUMN], prefix="center", drop_first=True).astype(float)
    person = pd.concat([person.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    covs = [AGE_COLUMN, SEX_COLUMN] + list(dummies.columns)
    person = person.dropna(subset=[GCIPL_COLUMN] + covs).reset_index(drop=True)
    return person, covs


def compare(d: pd.DataFrame, zcol: str, title: str) -> dict:
    d = d.assign(combined=d[zcol] | d["flag"])
    pat, con = d[d["label"] == 1], d[d["label"] == 0]
    print(f"\n--- {title}: {len(pat)} MS, {len(con)} controls ---")
    print(f"  sensitivity: z alone {wilson(int(pat[zcol].sum()), len(pat))}; "
          f"combined {wilson(int(pat['combined'].sum()), len(pat))}")
    print(f"  specificity: z alone {wilson(int((~con[zcol]).sum()), len(con))}; "
          f"combined {wilson(int((~con['combined']).sum()), len(con))}")
    t = pd.crosstab(pat[zcol], pat["combined"]).reindex(index=[False, True], columns=[False, True], fill_value=0)
    print(f"  exact McNemar (patients) p {mcnemar(t.to_numpy(), exact=True).pvalue:.3g}")
    fl = pat[pat["flag"]]
    print(f"  IED-flagged patients already flagged by z: {wilson(int(fl[zcol].sum()), len(fl))}")
    return {"d": d, "zcol": zcol}


def gains(d: pd.DataFrame, zcol: str) -> tuple[float, float]:
    pat, con = d[d["label"] == 1], d[d["label"] == 0]
    return (pat["combined"].mean() - pat[zcol].mean(), con[zcol].mean() - con["combined"].mean())


def main():
    p = argparse.ArgumentParser(description="Inter-eye combined rule with z from both eyes.")
    p.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    a = p.parse_args()
    print(f"[run_intereye_all_eyes_check] {N_REPEATS} repeats, seeds 0..{N_REPEATS - 1}, {N_BOOT} bootstrap, seed {SEED}")
    raw = load_main_data(a.kraemer_xlsx)
    k, covs = build(raw)
    labels, pids = k["label"].to_numpy(dtype=int), k[PATIENT_ID_COLUMN].to_numpy()
    z = repeated_normative_zscore_cv(
        k, GCIPL_COLUMN, covs, "label",
        split_fn=lambda s: seeded_group_splits(labels, pids, seed=s), n_repeats=N_REPEATS, base_seed=SEED)["z_mean"]
    k["z_all_flag"] = z < NORMATIVE_Z_CUTOFF
    print(f"  held-out control z_all: mean {np.mean(z[labels == 0]):+.3f}, sd {np.std(z[labels == 0], ddof=1):.3f}")

    r = compare(k, "z_all_flag", "PRIMARY: z from both eyes vs z OR IED >= 4")
    d = r["d"]
    rng = np.random.default_rng(SEED)
    groups = [d[d["label"] == g].reset_index(drop=True) for g in (0, 1)]
    draws = np.array([gains(pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups]), "z_all_flag")
                      for _ in range(N_BOOT)])
    g_sens, g_spec = gains(d, "z_all_flag")
    lo, hi = np.percentile(draws[:, 0], [2.5, 97.5])
    slo, shi = np.percentile(draws[:, 1], [2.5, 97.5])
    print(f"  sensitivity gain {g_sens:+.3f} [{lo:+.3f}, {hi:+.3f}]; specificity change {-g_spec:+.3f} "
          f"[{-shi:+.3f}, {-slo:+.3f}]")
    spec_comb = 1 - d[d["label"] == 0]["combined"].mean()
    ok = lo > 0 and spec_comb >= 0.90
    print(f"\n  Decision rule (pre-specified): gain CI lower bound > 0 and combined specificity >= 0.90 -> "
          f"{'NOT explained by the eye exclusion' if ok else 'NOT shown to survive'}")

    z17 = heldout_z(a.kraemer_xlsx)
    sub = d.merge(z17[[PATIENT_ID_COLUMN, "z_flag"]], on=PATIENT_ID_COLUMN, how="inner")
    compare(sub, "z_all_flag", "DESCRIPTIVE: same, restricted to the section 18 A3 people (z from both eyes)")
    compare(sub.drop(columns="combined"), "z_flag", "DESCRIPTIVE: section 18 A3 as logged (z from optic-neuritis-free eyes)")


if __name__ == "__main__":
    main()
