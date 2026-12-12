"""
Pre-specified analysis: does macular GC-IPL thickness track the rest of
the visual pathway, ganglion-cell function, and genetic risk in the
Boudriot et al. 2024 release (Zenodo 7510469, CC BY 4.0)?

Boudriot 2024 (Biol Psychiatry 96:792-803) related retinal layers to
visual-pathway MRI only for layers that differed between groups, which
left out the GCL, and fed ERG, polygenic score and clinical scales into
one multivariate (sparse PLS) signature. They did not test the combined
GC-IPL, the marker of this project, against any of these on its own.
This is a secondary analysis of their data, not new data.

METHOD (fixed before looking at any result, 2026-10-24):
  Cohort: run_schizophrenia_oct_2024_robustness.load_cohort -- one row
  per participant, both usable eyes averaged, schizophrenia +
  schizoaffective disorder vs healthy control, brief psychotic disorder
  excluded. gcipl = GCL + IPL, ETDRS-area-weighted mean (section 10).
  ERG: phnr_min_volts_Pphnr (PhNR trough, the ERG component driven by
  retinal ganglion cells), averaged over the participant's eyes that have
  a value. MRI (mri.csv, one row per participant): grey-matter volumes,
  left + right summed.
  Statistic: partial Spearman correlation (stats/partial_corr), two-sided.
  Base covariates: age, is_female, group_binary (patient vs control), so
  each result is a within-group association pooled over both groups.
  Brain volumes are also adjusted for whole-brain volume
  (whole_brain_gm + whole_brain_wm). Complete cases per test.

  PRIMARY family (Holm over 4):
    P1 gcipl vs lateral geniculate nucleus grey matter (LGBL_gm + LGBR_gm)
    P2 gcipl vs primary visual cortex grey matter (V1L_gm + V1R_gm)
    P3 gcipl vs PhNR trough amplitude
    P4 gcipl vs schizophrenia polygenic score (sz_prs_pgc3); the release
       has no ancestry components, so these cannot be adjusted for.
  A primary association counts as present if Holm p < 0.05.

  SECONDARY (reported, uncorrected):
    S1 P1-P4 within patients and within controls separately (covariates
       age, is_female; plus whole-brain volume for P1-P2).
    S2 gcipl vs optic nerve (NoL_gm + NoL_wm + NoR_gm + NoR_wm), optic
       chiasm (freesurfer_Optic.Chiasm), V2-V5 grey matter (L + R) and
       whole-brain grey matter; base covariates, plus whole-brain volume
       except for whole-brain grey matter itself.
    S3 gcipl vs cognition: BACS composite = mean of the six raw subtests,
       each z-scored against the controls' mean and SD, required for all
       six; base covariates.
    S4 patients only, covariates age and is_female: gcipl vs PANSS total,
       illness duration (years) and chlorpromazine equivalents (cpzeq).
  Nothing else is computed.

Usage:
    python -m neurovision.pipeline.run_gcipl_structure_function \\
        --data-dir ~/neurovision_data/schizophrenia_oct_2024
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import DEFAULT_DATA_DIR, load_cohort
from neurovision.stats.hardening import adjust_pvalues
from neurovision.stats.partial_corr import partial_spearman

BASE = ["age", "is_female", "group_binary"]
WITHIN = ["age", "is_female"]
BRAIN = ["whole_brain"]
BACS = ["bacs_verbal_memory_raw", "bacs_digit_sequencing_raw", "bacs_token_motor_raw",
        "bacs_verbal_fluency_raw", "bacs_symbol_coding_raw", "bacs_toweroflondon_raw"]
PRIMARY = [("P1", "lgn_gm", "lateral geniculate nucleus GM", True),
           ("P2", "v1_gm", "primary visual cortex (V1) GM", True),
           ("P3", "phnr", "PhNR trough amplitude", False),
           ("P4", "sz_prs_pgc3", "schizophrenia polygenic score", False)]


def add_measures(df: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    erg = pd.read_csv(data_dir / "erg.csv")
    phnr = erg.groupby("id")["phnr_min_volts_Pphnr"].mean().rename("phnr")
    mri = pd.read_csv(data_dir / "mri.csv").set_index("id")
    vol = pd.DataFrame(index=mri.index)
    vol["lgn_gm"] = mri["LGBL_gm"] + mri["LGBR_gm"]
    for k in range(1, 6):
        vol[f"v{k}_gm"] = mri[f"V{k}L_gm"] + mri[f"V{k}R_gm"]
    vol["optic_nerve"] = mri[["NoL_gm", "NoL_wm", "NoR_gm", "NoR_wm"]].sum(axis=1, min_count=4)
    vol["optic_chiasm"] = mri["freesurfer_Optic.Chiasm"]
    vol["whole_brain_gm"] = mri["whole_brain_gm"]
    vol["whole_brain"] = mri["whole_brain_gm"] + mri["whole_brain_wm"]
    out = df.merge(phnr, left_on="id", right_index=True, how="left")
    out = out.merge(vol, left_on="id", right_index=True, how="left")
    controls = out[out["group"] == "control"]
    z = [(out[c] - controls[c].mean()) / controls[c].std() for c in BACS]
    out["bacs_composite"] = pd.concat(z, axis=1).mean(axis=1, skipna=False)
    return out


def line(tag: str, label: str, r: dict, extra: str = "") -> str:
    return f"  {tag} {label}: rho {r['rho']:+.3f}, p {r['p']:.4f}, n={r['n']}{extra}"


def main():
    parser = argparse.ArgumentParser(description="GC-IPL vs visual-pathway MRI, ERG and polygenic score.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    print("[run_gcipl_structure_function] Boudriot 2024; partial Spearman, two-sided")
    df = add_measures(load_cohort(args.data_dir), args.data_dir)

    print("\n=== PRIMARY (covariates age, sex, group; brain volumes also whole-brain volume; Holm over 4) ===")
    res = [partial_spearman(df, "gcipl", col, BASE + (BRAIN if brain else [])) for _, col, _, brain in PRIMARY]
    holm = adjust_pvalues([r["p"] for r in res], "holm")
    for (tag, _, label, _), r, h in zip(PRIMARY, res, holm):
        print(line(tag, label, r, f", Holm p {h:.4f} -> {'PRESENT' if h < 0.05 else 'not shown'}"))

    print("\n=== S1: primary tests within each group (covariates age, sex; brain volumes also whole-brain) ===")
    for grp in ["patient", "control"]:
        sub = df[df["group"] == grp]
        for tag, col, label, brain in PRIMARY:
            print(line(f"{tag} {grp}s", label, partial_spearman(sub, "gcipl", col, WITHIN + (BRAIN if brain else []))))

    print("\n=== S2: other visual-pathway structures (base covariates + whole-brain volume) ===")
    for col, label in [("optic_nerve", "optic nerve"), ("optic_chiasm", "optic chiasm"), ("v2_gm", "V2 GM"),
                       ("v3_gm", "V3 GM"), ("v4_gm", "V4 GM"), ("v5_gm", "V5 GM")]:
        print(line("S2", label, partial_spearman(df, "gcipl", col, BASE + BRAIN)))
    print(line("S2", "whole-brain GM (no whole-brain adjustment)", partial_spearman(df, "gcipl", "whole_brain_gm", BASE)))

    print("\n=== S3: cognition (base covariates) ===")
    print(line("S3", "BACS composite", partial_spearman(df, "gcipl", "bacs_composite", BASE)))

    print("\n=== S4: patients only (covariates age, sex) ===")
    pats = df[df["group"] == "patient"]
    for col, label in [("panss_total", "PANSS total"), ("illness_duration_years", "illness duration"),
                       ("cpzeq", "chlorpromazine equivalents")]:
        print(line("S4", label, partial_spearman(pats, "gcipl", col, WITHIN)))


if __name__ == "__main__":
    main()
