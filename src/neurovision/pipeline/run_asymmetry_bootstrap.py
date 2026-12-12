"""
Robustness check of FINDINGS_LOG section 18 (A3), requested by a review
on 2026-10-28 ("verify the inter-eye rule on resampled subsets"). This is
added after section 18 was seen, so it is a check, not a new test. The
4 um rule is fixed by the 2024 McDonald criteria and the z-score is
already held out, so nothing is fitted here; the question is how stable
the numbers are.

METHOD (fixed before running, 2026-10-28):
  Same Kraemer people as section 18 (A3): both eyes at baseline and a
  held-out z. 2000 bootstrap resamples of people, stratified by MS vs
  control, seed 0. Percentile 95% CIs for: IED sensitivity, IED
  specificity, combined-rule sensitivity minus z-alone sensitivity,
  combined-rule specificity minus z-alone specificity. Then, per Kraemer
  center (Zentrum), the IED flag rate in MS and controls (descriptive).
  Nothing else is computed.

Usage:
    python -m neurovision.pipeline.run_asymmetry_bootstrap --kraemer-xlsx K
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.data.ms_oct_large_reader import CENTER_COLUMN, PATIENT_ID_COLUMN, load_main_data, select_baseline_included_rows
from neurovision.pipeline.run_asymmetry_longitudinal import heldout_z, kraemer_asymmetry, wilson
from neurovision.pipeline.run_normative_gcipl_zscore import DEFAULT_KRAEMER_XLSX

N_BOOT = 2000
SEED = 0


def metrics(d) -> dict:
    pat, con = d[d["label"] == 1], d[d["label"] == 0]
    return {
        "IED sensitivity": pat["flag"].mean(),
        "IED specificity": 1 - con["flag"].mean(),
        "sensitivity gain (combined - z)": pat["combined"].mean() - pat["z_flag"].mean(),
        "specificity change (combined - z)": con["z_flag"].mean() - con["combined"].mean(),
    }


def main():
    parser = argparse.ArgumentParser(description="Bootstrap check of the inter-eye rule (section 18 A3).")
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    args = parser.parse_args()
    raw = load_main_data(args.kraemer_xlsx)
    _, both = kraemer_asymmetry(raw, heldout_z(args.kraemer_xlsx))
    print(f"\n=== Bootstrap ({N_BOOT} resamples of people, stratified, seed {SEED}), n = {len(both)} ===")
    rng = np.random.default_rng(SEED)
    groups = [both[both["label"] == g].reset_index(drop=True) for g in (0, 1)]
    draws = []
    for _ in range(N_BOOT):
        sample = [g.iloc[rng.integers(0, len(g), len(g))] for g in groups]
        draws.append(metrics(pd.concat(sample)))
    point = metrics(both)
    for key, value in point.items():
        lo, hi = np.percentile([d[key] for d in draws], [2.5, 97.5])
        print(f"  {key}: {value:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\n=== IED flag rate by Kraemer center (descriptive) ===")
    center = select_baseline_included_rows(raw).groupby(PATIENT_ID_COLUMN)[CENTER_COLUMN].first()
    df = both.merge(center.rename("center").reset_index(), on=PATIENT_ID_COLUMN)
    for c, g in df.groupby("center"):
        pat, con = g[g["label"] == 1], g[g["label"] == 0]
        con_txt = wilson(int(con["flag"].sum()), len(con)) if len(con) else "no controls"
        print(f"  center {c}: MS {wilson(int(pat['flag'].sum()), len(pat))}; controls {con_txt}")


if __name__ == "__main__":
    main()
