"""Bissig validation figure: automated mean_reflectivity vs expert whole-retina
thickness, one panel per condition (LIGHT, DARK; n=28 patients each). r and p
are computed from exactly the plotted points.

Usage:
    python -m neurovision.pipeline.make_expert_validation_scatter
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

from neurovision.pipeline.run_classical_vs_expert_validation import (
    DEFAULT_OCT_RAW_DIR,
    build_automated_vs_expert_table,
)

X_COL, Y_COL = "mean_reflectivity", "expert_whole"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_OCT_RAW_DIR)
    parser.add_argument("--out", type=Path, default=Path("figures/fig_expert_validation_scatter.png"))
    args = parser.parse_args()

    df = build_automated_vs_expert_table(args.raw_dir, args.raw_dir)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
    for ax, cond in zip(axes, ("LIGHT", "DARK")):
        sub = df[df["condition"] == cond]
        assert len(sub) == 28 and sub["patient_id"].is_unique, f"{cond}: n={len(sub)}"
        x, y = sub[X_COL].to_numpy(), sub[Y_COL].to_numpy()
        r, p = pearsonr(x, y)
        slope, icpt = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.scatter(x, y, s=36, color="#2a6fb0", edgecolor="white", linewidth=0.8, zorder=3)
        ax.plot(xs, slope * xs + icpt, color="#444444", lw=2, zorder=2)
        ax.set_title(f"{cond} (n={len(sub)})", fontsize=11)
        ax.text(0.04, 0.05, f"Pearson r = {r:+.3f}\np = {p:.3f}", transform=ax.transAxes, fontsize=10)
        ax.set_xlabel("Automated mean reflectivity")
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        print(f"{cond}: n={len(sub)}  r={r:+.4f}  p={p:.4f}")
    axes[0].set_ylabel("Expert whole-retina thickness")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
