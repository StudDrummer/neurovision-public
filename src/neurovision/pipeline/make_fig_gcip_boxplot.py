"""
Figure: per-patient GCIP thickness, MS vs. HC (Johns Hopkins MS-OCT).

Uses the same extraction as run_ms_oct_layer_thickness_test.py (Finding 13):
build_ms_oct_manifest -> load_patient_delineation -> build_feature_table
(modality="ms_oct_manual") -> gcip_thickness_um. Recomputes the two-sided
Mann-Whitney U from the plotted values and refuses to draw the figure if it
does not reproduce the reported result.

Usage:
    python -m neurovision.pipeline.make_fig_gcip_boxplot
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from neurovision.data.ms_oct_reader import DelineationReadError, build_ms_oct_manifest, load_patient_delineation
from neurovision.models.retinal_features import build_feature_table

OUT_PATH = Path(__file__).resolve().parents[3] / "figures" / "fig_gcip_boxplot.png"
EXPECTED = {"U": 226.0, "p": 0.008, "hc_median": 64.6, "ms_median": 54.2, "n_hc": 14, "n_ms": 21}


def load_gcip_table():
    manifest = build_ms_oct_manifest()
    delineations, kept = [], []
    for _, row in manifest.iterrows():
        try:
            delineations.append(load_patient_delineation(row["mat_path"]))
            kept.append(row)
        except DelineationReadError as e:
            print(f"SKIPPING {row['patient_id']}: {e}")
    import pandas as pd
    kept = pd.DataFrame(kept).reset_index(drop=True)
    common_n = min(d.shape[0] for d in delineations)
    stack = np.stack([d[:common_n] for d in delineations])
    return build_feature_table(stack, list(kept["patient_id"]), kept["label"].values, modality="ms_oct_manual")


def main() -> int:
    table = load_gcip_table()
    hc = table.loc[table["label"] == 0, "gcip_thickness_um"].values
    ms = table.loc[table["label"] == 1, "gcip_thickness_um"].values
    mw = stats.mannwhitneyu(hc, ms, alternative="two-sided")
    hc_med, ms_med = float(np.median(hc)), float(np.median(ms))
    print(f"HC n={len(hc)} median={hc_med:.2f} um | MS n={len(ms)} median={ms_med:.2f} um")
    print(f"Mann-Whitney U={mw.statistic:.1f}, two-sided p={mw.pvalue:.4f}")

    matches = (
        len(hc) == EXPECTED["n_hc"] and len(ms) == EXPECTED["n_ms"]
        and mw.statistic == EXPECTED["U"]
        and round(mw.pvalue, 3) == EXPECTED["p"]
        and round(hc_med, 1) == EXPECTED["hc_median"]
        and round(ms_med, 1) == EXPECTED["ms_median"]
    )
    if not matches:
        print(f"MISMATCH vs expected {EXPECTED} -- not making the figure.")
        return 1

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig, ax = plt.subplots(figsize=(4.8, 5.2), facecolor="white")
    data, labels = [hc, ms], [f"Healthy controls\n(n={len(hc)})", f"MS\n(n={len(ms)})"]
    colors = ["#4C78A8", "#E07B39"]
    bp = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True,
                    medianprops=dict(color="black", linewidth=2),
                    whiskerprops=dict(linewidth=1.2), capprops=dict(linewidth=1.2),
                    boxprops=dict(linewidth=1.2))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.3)
    rng = np.random.default_rng(0)
    for i, (vals, c) in enumerate(zip(data, colors), start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=36, color=c,
                   edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xticks([1, 2]); ax.set_xticklabels(labels)
    ax.set_ylabel("GCIP thickness (µm)")
    ax.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    top = max(hc.max(), ms.max())
    ax.set_ylim(None, top * 1.12)
    ax.annotate(
        f"Mann–Whitney U = {mw.statistic:.0f}, p = {mw.pvalue:.3f}\n"
        f"Median: HC {hc_med:.1f} µm, MS {ms_med:.1f} µm",
        xy=(0.5, 0.985), xycoords="axes fraction", ha="center", va="top", fontsize=10.5)
    fig.tight_layout()
    OUT_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, facecolor="white")
    print(f"Saved {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
