"""
Figures for the paper (display only; every number shown is already in FINDINGS_LOG).

  Fig 1  Study design: from a macular OCT scan to two research flags.
  Fig 2  GCIPL in controls and patients in four cohorts (one value per person):
         thinner in patients everywhere, and control levels shift by device/software.
  Fig 3  Krämer held-out normative z-scores (§8/§17 recipe, 20 repeats) with the
         z < -1.645 cut-off.
  Fig 4  Krämer inter-eye GCIPL difference (baseline, both eyes) with the 4 um
         McDonald threshold, and sensitivity/specificity of the three rules (§18).

Usage:
    python -m neurovision.pipeline.make_paper_figures --out DIR \
        --kraemer-xlsx K --he-raw-dir H --boudriot-csv B --boudriot2024-dir B24
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from neurovision.data.ms_oct_large_reader import (
    EYE_SIDE_COLUMN, GCIPL_COLUMN, PATIENT_ID_COLUMN, load_main_data, select_baseline_included_rows)
from neurovision.pipeline.run_asymmetry_longitudinal import heldout_z, inter_eye
from neurovision.pipeline.run_audit_corrections import he_cohort
from neurovision.pipeline.run_normative_gcipl_zscore import build_boudriot_cohort, build_kraemer_cohort
from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import load_cohort
from neurovision.stats.normative import NORMATIVE_Z_CUTOFF

CON, PAT = "#4C78A8", "#E45756"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})


def fig1(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.axis("off")
    boxes = [
        (0.01, 0.38, "Macular OCT scan\n(both eyes)"),
        (0.235, 0.38, "Device segmentation:\nGCIPL thickness\n(µm) per eye"),
        (0.47, 0.64, "Flag A: normative\nz-score vs same-device\ncontrols of same\nage and sex, z < −1.645"),
        (0.47, 0.04, "Flag B: inter-eye\ndifference\n|right − left| ≥ 4 µm\n(2024 McDonald)"),
        (0.765, 0.38, "Research flag\n(A or B),\nreviewed by\na clinician"),
    ]
    w, h = 0.2, 0.32
    for x, y, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", fc="#F2F2F2", ec="#555555"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)
    arrows = [((0.01 + w, 0.54), (0.235, 0.54)),
              ((0.235 + w, 0.62), (0.47, 0.78)), ((0.235 + w, 0.46), (0.47, 0.22)),
              ((0.47 + w, 0.80), (0.765, 0.62)), ((0.47 + w, 0.20), (0.765, 0.46))]
    for a, b in arrows:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color="#555555"))
    ax.set_xlim(-0.01, 0.98); ax.set_ylim(0, 1)
    fig.savefig(out / "fig1_design.png", bbox_inches="tight")
    plt.close(fig)


def fig2(out: Path, cohorts: list[tuple[str, pd.DataFrame, str]]) -> None:
    fig, axes = plt.subplots(1, len(cohorts), figsize=(11, 4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (name, df, col) in zip(axes, cohorts):
        for i, (lab, color, tag) in enumerate([(0, CON, "Controls"), (1, PAT, "Patients")]):
            v = df.loc[df["label"] == lab, col].dropna().to_numpy()
            ax.boxplot(v, positions=[i], widths=0.5, showfliers=False,
                       medianprops={"color": "black"}, boxprops={"color": color}, whiskerprops={"color": color},
                       capprops={"color": color})
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=6, alpha=0.45, color=color)
        n0, n1 = (int(df.loc[df["label"] == l, col].notna().sum()) for l in (0, 1))
        ax.set_xticks([0, 1], [f"Controls\n(n={n0})", f"Patients\n(n={n1})"])
        ax.set_title(name, fontsize=10)
        ax.set_ylabel("GCIPL (µm)" if ax is axes[0] else "")
    fig.tight_layout()
    fig.savefig(out / "fig2_cohorts.png", bbox_inches="tight")
    plt.close(fig)


def fig3(out: Path, zdf: pd.DataFrame, labels: pd.Series) -> None:
    z = zdf.assign(label=labels.to_numpy())
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(-5, 3.5, 35)
    ax.hist(z.loc[z["label"] == 0, "z"], bins=bins, density=True, alpha=0.6, color=CON,
            label=f"Controls (n={int((z['label'] == 0).sum())})")
    ax.hist(z.loc[z["label"] == 1, "z"], bins=bins, density=True, alpha=0.5, color=PAT,
            label=f"MS (n={int((z['label'] == 1).sum())})")
    ax.axvline(NORMATIVE_Z_CUTOFF, color="black", ls="--", lw=1)
    ax.text(NORMATIVE_Z_CUTOFF - 0.1, ax.get_ylim()[1] * 0.92, "z = −1.645", ha="right", fontsize=9)
    ax.set_xlabel("Held-out normative z-score (GCIPL vs age, sex and centre in controls)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig3_zscore.png", bbox_inches="tight")
    plt.close(fig)


def fig4(out: Path, ied: pd.DataFrame, both: pd.DataFrame) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    bins = np.arange(0, 21, 0.5)
    for lab, color, tag in [(0, CON, "Controls"), (1, PAT, "MS")]:
        v = ied.loc[ied["label"] == lab, "ied"].clip(upper=20)
        a.hist(v, bins=bins, density=True, alpha=0.55, color=color, label=f"{tag} (n={len(v)})")
    a.axvline(4, color="black", ls="--", lw=1)
    a.text(4.3, a.get_ylim()[1] * 0.9, "4 µm", fontsize=9)
    a.set_xlabel("Inter-eye GCIPL difference (µm; values above 20 shown at 20)")
    a.set_ylabel("Density")
    a.legend(frameon=False)
    a.set_title("A  Difference between the eyes", loc="left", fontsize=10)
    rules = [("z alone", "z_flag"), ("Inter-eye alone", "flag"), ("Either", "combined")]
    pat, con = both[both["label"] == 1], both[both["label"] == 0]
    sens = [pat[c].mean() for _, c in rules]
    spec = [1 - con[c].mean() for _, c in rules]
    x = np.arange(len(rules))
    b.bar(x - 0.18, sens, 0.36, color=PAT, label="Sensitivity (MS)")
    b.bar(x + 0.18, spec, 0.36, color=CON, label="Specificity (controls)")
    for i, (s, p) in enumerate(zip(sens, spec)):
        b.text(i - 0.18, s + 0.02, f"{s:.2f}", ha="center", fontsize=8)
        b.text(i + 0.18, p + 0.02, f"{p:.2f}", ha="center", fontsize=8)
    b.set_xticks(x, [r for r, _ in rules])
    b.set_ylim(0, 1.12)
    b.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    b.set_title(f"B  Rules in the same {len(both)} people", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig4_intereye.png", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kraemer-xlsx", type=Path, required=True)
    p.add_argument("--he-raw-dir", type=Path, required=True)
    p.add_argument("--boudriot-csv", type=Path, required=True)
    p.add_argument("--boudriot2024-dir", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig1(a.out)
    k, _ = build_kraemer_cohort(a.kraemer_xlsx)
    he, he_col = he_cohort(a.he_raw_dir)
    b22, _ = build_boudriot_cohort(a.boudriot_csv)
    b24 = load_cohort(a.boudriot2024_dir)
    fig2(a.out, [("Krämer 2024, MS\n(Spectralis)", k, GCIPL_COLUMN), ("He 2019, MS\n(Spectralis, manual)", he, he_col),
                 ("Boudriot 2022, schizophrenia\n(Cirrus)", b22, "mgcipl"),
                 ("Boudriot 2024, same study\n(Iowa software)", b24, "gcipl")])
    zdf = heldout_z(a.kraemer_xlsx)
    k_lab = k.set_index(PATIENT_ID_COLUMN).loc[zdf[PATIENT_ID_COLUMN], "label"]
    fig3(a.out, zdf, k_lab)
    base = select_baseline_included_rows(load_main_data(a.kraemer_xlsx))
    ied = inter_eye(base, PATIENT_ID_COLUMN, EYE_SIDE_COLUMN, GCIPL_COLUMN)
    from neurovision.data.ms_oct_large_reader import DIAGNOSIS_COLUMN
    diag = base.groupby(PATIENT_ID_COLUMN)[DIAGNOSIS_COLUMN].first()
    ied["label"] = (ied[PATIENT_ID_COLUMN].map(diag) > 0).astype(int)
    both = ied.merge(zdf, on=PATIENT_ID_COLUMN, how="inner")
    both["combined"] = both["z_flag"] | both["flag"]
    fig4(a.out, ied, both)
    print(f"IED: {int(ied['flag'][ied.label==1].sum())}/{int((ied.label==1).sum())} MS, "
          f"{int(ied['flag'][ied.label==0].sum())}/{int((ied.label==0).sum())} controls; both n={len(both)}")
    print(both.groupby("label")[["z_flag", "flag", "combined"]].mean())


if __name__ == "__main__":
    main()
