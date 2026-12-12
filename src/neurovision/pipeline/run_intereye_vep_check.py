"""
Pre-specified check: does visual evoked potential (VEP) latency support optic-nerve involvement in
Kraemer MS patients flagged by the inter-eye GC-IPL rule (IED >= 4 um) WITHOUT a recorded clinical
optic neuritis? (FINDINGS_LOG section 24.)

WHY (written 2026-11-27, before any VEP result was seen): of the 58 IED-flagged MS patients, 28 had
no recorded clinical optic neuritis (RBNinVergangenheit). The paper says their asymmetry does not
prove optic-nerve injury because no independent test was available. An outside review asked for
independent confirmation. The released source data turn out to contain P100 latency (`Latenz`)
per eye, with `VEPMatch` == 1 marking a VEP matched to the OCT visit. Only the availability of these
columns was inspected (119 people with both eyes' latency at baseline); no latency was compared
between groups before this file was committed.

METHOD (fixed now):
  People: Kraemer baseline (select_baseline_included_rows), both eyes with GC-IPL (inter_eye), and
  BOTH eyes with Latenz present and VEPMatch == 1 on the baseline row.
  Thinner eye: the eye with lower baseline GC-IPL. Latency difference d = P100 latency of the
  thinner eye minus the fellow eye (ms). Positive d = slower conduction on the thinner side.
  Clinical ON: RBNinVergangenheit == 1 in either eye; "no clinical ON" = 0 in both eyes
  (people with a missing value in either eye are left out of the clinical-ON split).
  PRIMARY: MS patients with IED >= 4 and no clinical ON. One-sided Wilcoxon signed-rank test of
  d > 0. Decision: "VEP supports optic-nerve involvement in this group" if p < 0.05; if n < 6 the
  test cannot reach p < 0.05 and the result is reported as not testable.
  SECONDARY (descriptive, no correction): the same in IED >= 4 with clinical ON, in MS with IED < 4,
  and in controls; Mann-Whitney of d, IED >= 4 without clinical ON vs MS with IED < 4 (one-sided,
  larger in the flagged group); Spearman correlation of IED with d in all MS.
  Nothing else is computed. VEP availability is not random (clinically ordered), so this is
  supporting evidence only.

Usage:
    python -m neurovision.pipeline.run_intereye_vep_check --kraemer-xlsx K
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

from neurovision.data.ms_oct_large_reader import (
    DIAGNOSIS_COLUMN,
    EYE_SIDE_COLUMN,
    GCIPL_COLUMN,
    PATIENT_ID_COLUMN,
    load_main_data,
    select_baseline_included_rows,
)
from neurovision.pipeline.run_asymmetry_longitudinal import inter_eye
from neurovision.pipeline.run_normative_gcipl_zscore import DEFAULT_KRAEMER_XLSX

LAT, MATCH, CLIN = "Latenz", "VEPMatch", "RBNinVergangenheit"


def build(raw: pd.DataFrame) -> pd.DataFrame:
    base = select_baseline_included_rows(raw)
    ied = inter_eye(base, PATIENT_ID_COLUMN, EYE_SIDE_COLUMN, GCIPL_COLUMN)
    e = base[base[PATIENT_ID_COLUMN].isin(ied[PATIENT_ID_COLUMN])].dropna(subset=[GCIPL_COLUMN])
    e = e[(e[MATCH] == 1) & e[LAT].notna()]
    ok = e.groupby(PATIENT_ID_COLUMN)[EYE_SIDE_COLUMN].nunique() == 2
    e = e[e[PATIENT_ID_COLUMN].isin(ok[ok].index)].sort_values([PATIENT_ID_COLUMN, GCIPL_COLUMN])
    rows = []
    for pid, g in e.groupby(PATIENT_ID_COLUMN):
        thin, other = g.iloc[0], g.iloc[1]
        clin = g[CLIN]
        rows.append({PATIENT_ID_COLUMN: pid, "ms": int(thin[DIAGNOSIS_COLUMN] != 0), "d": thin[LAT] - other[LAT],
                     "clin_on": np.nan if clin.isna().any() else int((clin == 1).any())})
    out = pd.DataFrame(rows).merge(ied, on=PATIENT_ID_COLUMN)
    icol = [c for c in ied.columns if c != PATIENT_ID_COLUMN][0]
    out["ied"] = out[icol].abs()
    out["flag"] = out["ied"] >= 4
    return out


def describe(name: str, d: pd.Series, test: bool = True) -> None:
    d = d.dropna()
    s = f"  {name}: n = {len(d)}"
    if len(d):
        s += f", median d {np.median(d):+.1f} ms (IQR {np.percentile(d, 25):+.1f} to {np.percentile(d, 75):+.1f}), d > 0 in {int((d > 0).sum())}"
    if test and len(d) >= 6 and (d != 0).any():
        s += f"; one-sided signed-rank p {wilcoxon(d, alternative='greater').pvalue:.3g}"
    print(s)


def main():
    p = argparse.ArgumentParser(description="VEP latency check of the inter-eye GC-IPL flag.")
    p.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    a = p.parse_args()
    k = build(load_main_data(a.kraemer_xlsx))
    ms, con = k[k.ms == 1], k[k.ms == 0]
    print(f"[run_intereye_vep_check] both eyes with matched P100 latency: {len(ms)} MS, {len(con)} controls")
    prim = ms[ms.flag & (ms.clin_on == 0)]["d"]
    print("\nPRIMARY")
    describe("MS, IED >= 4, no clinical ON", prim)
    if len(prim) < 6:
        print("  -> not testable (n < 6)")
    else:
        pv = wilcoxon(prim, alternative="greater").pvalue
        print(f"  -> {'VEP supports optic-nerve involvement in this group' if pv < 0.05 else 'support NOT shown'}")
    print("\nSECONDARY (descriptive)")
    describe("MS, IED >= 4, clinical ON", ms[ms.flag & (ms.clin_on == 1)]["d"])
    describe("MS, IED >= 4, clinical ON missing", ms[ms.flag & ms.clin_on.isna()]["d"], test=False)
    describe("MS, IED < 4", ms[~ms.flag]["d"])
    describe("Controls", con["d"])
    rest = ms[~ms.flag]["d"]
    if len(prim) and len(rest):
        print(f"  Mann-Whitney, flagged no-clinical-ON vs MS IED < 4 (one-sided): p "
              f"{mannwhitneyu(prim, rest, alternative='greater').pvalue:.3g}")
    r = spearmanr(ms["ied"], ms["d"])
    print(f"  Spearman IED vs d, all MS: rho {r.statistic:+.3f}, p {r.pvalue:.3g}")


if __name__ == "__main__":
    main()
