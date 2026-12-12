"""
Additional figures for paper v3 (display only). Every plotted number is either
computed here from the open data with the logged recipe (and printed so it can be
checked against FINDINGS_LOG), or copied from FINDINGS_LOG with the section named.
Conceptual panels are labelled "Conceptual" in the figure itself.

  v3_fig1_biology.png     Conceptual: retina -> optic nerve -> LGN -> V1, layer stack,
                          retrograde degeneration and the two OCT read-outs.
  v3_fig2_workflow.png    Conceptual: data -> one value per person -> Q1..Q5 analyses.
  v3_fig5_forest.png      Logged: adjusted OR per SD (§5, §6, §10, §3) and Hedges g
                          (§16, §17 addendum) plus age-adjusted standardized differences
                          (figures/cross_disease_gcipl_summary.csv).
  v3_fig6_roc.png         Computed: held-out ROC curves of the GCIPL-only model
                          (mean held-out probability over 20 repeats; 100 for He), §11.
  v3_fig7_incremental.png Logged: AUROC of age + sex vs age + sex + GCIPL (§9, §10, §22).
  v3_fig8_transport.png   Computed: He 2019 GCIP with the frozen Krämer cut-off and the
                          local cut-off (§16, §17 A1); logged control offsets (§16).
  v3_fig9_localnorms.png  Logged: specificity vs number of local controls (§17 A2).

Usage:
    python -m neurovision.pipeline.make_paper_v3_figures --out DIR --kraemer-xlsx K \
        --he-raw-dir H --boudriot-csv B22 --boudriot2024-dir B24
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from sklearn.metrics import roc_curve

from neurovision.data.ms_oct_large_reader import GCIPL_COLUMN, PATIENT_ID_COLUMN
from neurovision.evaluation.metrics import auroc
from neurovision.pipeline.run_audit_corrections import he_cohort
from neurovision.pipeline.run_normative_gcipl_zscore import build_boudriot_cohort, build_kraemer_cohort
from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import load_cohort
from neurovision.stats.incremental import repeated_oof_probabilities

CON, PAT, GREY = "#4C78A8", "#E45756", "#555555"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})


def _box(ax, x, y, w, h, text, fc="#F2F2F2", fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008", fc=fc, ec=GREY, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, a, b, color=GREY, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1))


def fig_biology(out: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.05, 1.6]})
    # A: schematic layer stack (not to scale)
    a.axis("off")
    layers = [("RNFL", "ganglion-cell axons", "#9ecae1"), ("GCL", "ganglion-cell bodies", "#3182bd"),
              ("IPL", "ganglion-cell dendrites, synapses", "#6baed6"), ("INL", "bipolar, amacrine cells", "#c6dbef"),
              ("OPL", "", "#deebf7"), ("ONL", "photoreceptor nuclei", "#fdd0a2"),
              ("Photoreceptors / RPE", "", "#fdae6b")]
    y = 0.92
    for name, desc, col in layers:
        h = 0.115
        a.add_patch(Rectangle((0.05, y - h), 0.35, h, fc=col, ec="white"))
        a.text(0.225, y - h / 2, name, ha="center", va="center", fontsize=8.5)
        a.text(0.43, y - h / 2, desc, va="center", fontsize=8)
        y -= h
    a.add_patch(Rectangle((0.03, 0.92 - 0.115 * 3), 0.39, 0.115 * 2, fill=False, ec="black", lw=1.6, ls="--"))
    a.text(0.03, 0.95, "GCIPL = GCL + IPL", fontsize=9, fontweight="bold")
    a.text(0.0, 0.02, "Light enters from the top (inner retina). Layer thicknesses not to scale.", fontsize=7.5,
           color=GREY)
    a.set_title("A  Retinal layers measured by OCT (conceptual)", loc="left", fontsize=10)
    a.set_xlim(0, 1); a.set_ylim(0, 1)
    # B: visual pathway and mechanisms
    b.axis("off")
    _box(b, 0.00, 0.62, 0.17, 0.22, "Retina\nganglion cells\n(GCIPL)", "#dbe9f6")
    _box(b, 0.25, 0.62, 0.17, 0.22, "Optic nerve\n(RNFL axons\nleave the eye)", "#e8e8e8")
    _box(b, 0.50, 0.62, 0.17, 0.22, "Lateral\ngeniculate\nnucleus", "#e8e8e8")
    _box(b, 0.75, 0.62, 0.17, 0.22, "Primary visual\ncortex (V1)", "#e8e8e8")
    for x0 in (0.17, 0.42, 0.67):
        _arrow(b, (x0, 0.73), (x0 + 0.08, 0.73))
    _arrow(b, (0.33, 0.60), (0.09, 0.60), color=PAT)
    b.text(0.21, 0.50, "Retrograde degeneration\nafter optic-nerve injury\n(e.g. optic neuritis in MS)",
           ha="center", va="top", fontsize=8, color=PAT)
    _arrow(b, (0.58, 0.60), (0.37, 0.58), color=PAT, style="-|>")
    b.text(0.60, 0.50, "Trans-synaptic degeneration\nfrom lesions further back\n(proposed)", ha="center", va="top",
           fontsize=8, color=PAT)
    _box(b, 0.00, 0.06, 0.40, 0.25,
         "Read-out 1: mean GCIPL of both eyes,\nvs controls of same age and sex\n"
         "-> diffuse neuronal loss\n(MS, schizophrenia, other diseases)", "#fdecea", fs=8)
    _box(b, 0.50, 0.06, 0.42, 0.25,
         "Read-out 2: difference between the eyes\n|right - left| >= 4 um\n"
         "-> one optic nerve more injured\n(2024 McDonald OCT criterion)", "#fdecea", fs=8)
    b.text(0.0, 0.92, "Not shown: retina-intrinsic, vascular or neurodevelopmental processes proposed in "
           "schizophrenia.", fontsize=7.5, color=GREY)
    b.set_title("B  Why the retina reflects brain disease (conceptual)", loc="left", fontsize=10)
    b.set_xlim(-0.02, 1); b.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "v3_fig1_biology.png", bbox_inches="tight")
    plt.close(fig)


def fig_workflow(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.axis("off")
    ds = ["Krämer 2024 MS\n372 / 98 (Spectralis)", "He 2019 MS\n21 / 14 (Spectralis, manual)",
          "Boudriot 2022 SSD\n63 / 72 (Cirrus)", "Boudriot 2024 SSD, same study\n95 / 128 (Iowa software)",
          "Bissig 2020 AD\n14 / 14 (approximated)"]
    for i, t in enumerate(ds):
        _box(ax, 0.0, 0.83 - i * 0.18, 0.19, 0.14, t, "#dbe9f6", fs=7.8)
        _arrow(ax, (0.19, 0.90 - i * 0.18), (0.24, 0.55))
    _box(ax, 0.24, 0.40, 0.17, 0.30,
         "Pre-processing\n- one value per person\n  (eyes averaged)\n- exclude eyes with\n  optic-neuritis record\n"
         "  (single-value analyses)\n- inspect codes first", fs=7.8)
    qs = [("Q1 Association", "Mann-Whitney, Hedges g,\nadjusted OR per SD"),
          ("Q2 Individuals", "held-out AUROC, gain over\nage + sex, calibration"),
          ("Q3 Transport", "model and cut-off frozen\nin one cohort, applied to another"),
          ("Q4 Normative score", "controls-only z, local norms,\nwho is missed"),
          ("Q5 Two eyes", "inter-eye difference >= 4 um,\ncombined rule, slopes")]
    for i, (h, t) in enumerate(qs):
        y = 0.85 - i * 0.18
        _box(ax, 0.47, y, 0.25, 0.13, f"{h}\n{t}", "#fff3d6", fs=7.8)
        _arrow(ax, (0.41, 0.55), (0.47, y + 0.065))
        _arrow(ax, (0.72, y + 0.065), (0.77, 0.55))
    _box(ax, 0.77, 0.36, 0.22, 0.38,
         "Safeguards in every analysis\n- person-grouped 5-fold CV,\n  20 repeats\n- person-level bootstrap\n"
         "- permutation of the whole\n  procedure\n- Holm families declared\n- plan committed as code\n  before running",
         "#e7f4e4", fs=7.8)
    ax.text(0.0, 0.0, "Conceptual workflow. Counts are patients / controls analysed.", fontsize=8, color=GREY)
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1)
    fig.savefig(out / "v3_fig2_workflow.png", bbox_inches="tight")
    plt.close(fig)


def fig_forest(out: Path) -> None:
    # (label, OR, lo, hi, source) -- all from FINDINGS_LOG
    ors = [("Krämer MS (all)", 0.474, 0.356, 0.631, "§6"), ("  RRMS", 0.569, 0.417, 0.775, "§6"),
           ("  PPMS", 0.378, 0.239, 0.600, "§6"), ("  SPMS", 0.374, 0.200, 0.702, "§6"),
           ("He 2019 MS (age only, n=26)", 0.557, 0.178, 1.742, "§3"),
           ("Boudriot 2022 SSD", 0.344, 0.180, 0.660, "§5"),
           ("Boudriot 2022 SSD, no diabetes", 0.341, 0.177, 0.657, "§14"),
           ("Boudriot 2024 same study", 0.589, 0.402, 0.862, "§10"),
           ("Boudriot 2024, no diabetes", 0.586, 0.399, 0.861, "§14"),
           ("Bissig AD (approx., unadjusted)", 1.445, 0.660, 3.163, "§1")]
    gs = [("Krämer MS", 0.674, 0.504, 0.844, -0.50, -0.75, -0.25),
          ("He 2019 MS", 0.934, 0.409, 1.754, None, None, None),
          ("Boudriot 2022 SSD", 0.772, 0.447, 1.141, None, None, None),
          ("Boudriot 2024 same study", 0.567, 0.287, 0.839, None, None, None),
          ("Bissig AD (approx.)", -0.335, -1.097, 0.423, None, None, None)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
    for i, (lab, o, lo, hi, _) in enumerate(ors[::-1]):
        col = GREY if "Bissig" in lab or "He" in lab else (PAT if "Krämer" in lab or "RMS" in lab or "PMS" in lab
                                                          else "#8E6BBE")
        a.errorbar(o, i, xerr=[[o - lo], [hi - o]], fmt="o", color=col, capsize=2, ms=4)
        a.text(3.9, i, f"{o:.2f} ({lo:.2f}-{hi:.2f})", va="center", fontsize=7.5)
    a.axvline(1, color="black", lw=0.8, ls="--")
    a.set_xscale("log"); a.set_xlim(0.15, 7.5)
    a.set_xticks([0.2, 0.5, 1, 2]); a.set_xticklabels(["0.2", "0.5", "1", "2"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_yticks(range(len(ors)), [r[0] for r in ors[::-1]], fontsize=8)
    a.set_xlabel("Adjusted odds ratio of disease per 1 SD thicker GCIPL (log scale)")
    a.set_title("A  Adjusted association (OR < 1: thinner in patients)", loc="left", fontsize=10)
    for i, (lab, g, lo, hi, *_) in enumerate(gs[::-1]):
        b.errorbar(g, i, xerr=[[g - lo], [hi - g]], fmt="s", color=GREY if "Bissig" in lab else CON, capsize=2, ms=4)
        b.text(2.05, i, f"{g:.2f} ({lo:.2f}-{hi:.2f})", va="center", fontsize=7.5)
    b.axvline(0, color="black", lw=0.8, ls="--")
    b.set_xlim(-1.3, 2.9)
    b.set_yticks(range(len(gs)), [g[0] for g in gs[::-1]], fontsize=8)
    b.set_xlabel("Hedges g, controls minus patients (> 0: thinner in patients)")
    b.set_title("B  Standardized difference (unadjusted)", loc="left", fontsize=10)
    fig.text(0.01, -0.02, "Values from FINDINGS_LOG §1, §3, §5, §6, §10, §14, §16 and the §17 addendum. "
             "Boudriot 2022 and 2024 are two releases of one study, not independent samples.", fontsize=7.5,
             color=GREY)
    fig.tight_layout()
    fig.savefig(out / "v3_fig5_forest.png", bbox_inches="tight")
    plt.close(fig)


def fig_roc(out: Path, cohorts) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    colors = [PAT, "#F58518", CON, "#8E6BBE"]
    for (name, df, col, pid, reps), c in zip(cohorts, colors):
        df = df.dropna(subset=[col, "label"]).reset_index(drop=True)
        y, ids = df["label"].to_numpy(dtype=int), df[pid].to_numpy()
        p = repeated_oof_probabilities(df, y, ids, {"m": [col]}, n_repeats=reps, base_seed=0)["m"]
        fpr, tpr, _ = roc_curve(y, p)
        a = auroc(y, p)
        print(f"ROC {name}: n={len(y)} ({y.sum()}/{(y == 0).sum()}), {reps} repeats, AUROC {a:.3f}")
        ax.plot(fpr, tpr, color=c, lw=1.6, label=f"{name} ({y.sum()}/{(y == 0).sum()}): {a:.3f}")
    ax.plot([0, 1], [0, 1], color="black", lw=0.7, ls=":")
    ax.axvline(0.05, color=GREY, lw=0.7, ls="--")
    ax.text(0.06, 0.03, "5% false-positive rate", fontsize=7.5, color=GREY)
    ax.set_xlabel("1 - specificity (controls flagged)")
    ax.set_ylabel("Sensitivity (patients flagged)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", title="Cohort (patients/controls): AUROC",
              title_fontsize=7.5)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out / "v3_fig6_roc.png", bbox_inches="tight")
    plt.close(fig)


def fig_incremental(out: Path) -> None:
    # Logged results: FINDINGS_LOG section 9 (linear age) and section 22 (spline age).
    rows = [("Krämer MS\nage + sex", 0.558, 0.684, "+0.126 (0.065 to 0.187)"),
            ("Krämer MS\nage + sex + centre", 0.596, 0.689, "+0.093 (0.046 to 0.140)"),
            ("Krämer MS\nspline(age) + sex", 0.547, 0.678, "+0.132 (0.070 to 0.194)"),
            ("Krämer MS\nspline(age) + sex + centre", 0.591, 0.683, "+0.092 (0.044 to 0.138)"),
            ("Boudriot 2022 SSD\nage + sex", 0.609, 0.710, "+0.101 (0.005 to 0.193)"),
            ("Boudriot 2022 SSD\nspline(age) + sex", 0.604, 0.715, "+0.111 (0.023 to 0.195)"),
            ("Boudriot 2022 SSD\n+ cardiometabolic", 0.842, 0.871, "+0.030 (-0.007 to 0.068)"),
            ("Boudriot 2024 same study\nage + sex", 0.675, 0.711, "+0.035 (-0.018 to 0.085)"),
            ("Boudriot 2024 same study\nspline(age) + sex", 0.699, 0.749, "+0.050 (0.000 to 0.099)"),
            ("Boudriot 2024 same study\n+ cardiometabolic", 0.847, 0.856, "+0.009 (-0.011 to 0.028)")]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(rows) + 1.2))
    for i, (lab, a, b, d) in enumerate(rows[::-1]):
        ax.plot([a, b], [i, i], color=GREY, lw=1)
        ax.plot(a, i, "o", color="white", mec=GREY, ms=6)
        ax.plot(b, i, "o", color=PAT, ms=6)
        ax.text(0.905, i, d, va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=8)
    ax.set_xlim(0.5, 1.03)
    ax.axvline(0.5, color="black", lw=0.6)
    ax.set_xlabel("Held-out AUROC (open circle: covariates only; filled: covariates + GCIPL)")
    ax.text(0.905, len(rows) - 0.4, "Gain (95% CI)", fontsize=8, fontweight="bold")
    fig.text(0.01, -0.01, "Logged in FINDINGS_LOG §9, §10 and §22. Same folds for both models; "
             "person-level paired bootstrap.", fontsize=7.5, color=GREY)
    fig.tight_layout()
    fig.savefig(out / "v3_fig7_incremental.png", bbox_inches="tight")
    plt.close(fig)


def fig_transport(out: Path, he, he_col) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.2]})
    rng = np.random.default_rng(0)
    frozen = 63.58  # §16: 5th percentile of Krämer controls
    con = he.loc[he["label"] == 0, he_col].to_numpy()
    pat = he.loc[he["label"] == 1, he_col].to_numpy()
    local = con.mean() - 1.645 * con.std(ddof=1)
    for i, (v, c, t) in enumerate([(con, CON, "Controls"), (pat, PAT, "MS")]):
        a.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, color=c, s=18, alpha=0.8)
    a.axhline(frozen, color="black", ls="--", lw=1)
    a.text(0.5, frozen + 0.4, f"Krämer cut-off {frozen} µm\nspec {np.mean(con >= frozen):.2f}, "
           f"sens {np.mean(pat < frozen):.2f}", fontsize=7.5, va="bottom", ha="center")
    a.axhline(local, color=CON, ls=":", lw=1.2)
    a.text(0.5, local - 0.4, f"He's own controls (all 14): {local:.1f} µm", fontsize=7.5, va="top", ha="center",
           color=CON)
    a.set_xticks([0, 1], [f"Controls (n={len(con)})", f"MS (n={len(pat)})"])
    a.set_ylabel("He 2019 GCIPL (\"GCIP\" in the source; µm, manual)")
    a.set_title("A  A cut-off from another cohort", loc="left", fontsize=10)
    print(f"Transport panel: He controls mean {con.mean():.2f} SD {con.std(ddof=1):.2f}; frozen spec "
          f"{np.mean(con >= frozen):.3f} sens {np.mean(pat < frozen):.3f}; all-14 local cut {local:.2f} "
          f"(the logged §17 A1 used leave-one-out for controls)")
    shifts = [("Krämer vs He controls\n(same scanner type;\ndifferent people,\nsegmentation, region)", 6.21, 2.85, 9.57),
              ("Boudriot 2022 vs 2024\ncontrols (one study: same\noriginal scans re-segmented,\nnew region, added people)", 13.13, 11.79, 14.46),
              ("Disease effect,\nKrämer (median\ncontrol - MS)", 3.98, None, None)]
    for i, (lab, s, lo, hi) in enumerate(shifts):
        b.bar(i, s, color=GREY if i < 2 else PAT, width=0.55)
        if lo is not None:
            b.errorbar(i, s, yerr=[[s - lo], [hi - s]], color="black", capsize=3)
        b.text(i, s + 0.6 if lo is None else hi + 0.4, f"{s:.1f}", ha="center", fontsize=8)
    b.set_xticks(range(3), [s[0] for s in shifts], fontsize=8)
    b.set_ylabel("Difference in control GCIPL (µm)")
    b.set_title("B  Measurement offsets vs disease effect", loc="left", fontsize=10)
    fig.text(0.01, -0.03, "Panel B: offsets from FINDINGS_LOG §16 (absolute values; bootstrap 95% CI); disease "
             "effect = 70.82 - 66.85 µm (§6).", fontsize=7.5, color=GREY)
    fig.tight_layout()
    fig.savefig(out / "v3_fig8_transport.png", bbox_inches="tight")
    plt.close(fig)


def fig_localnorms(out: Path) -> None:
    k = [10, 20, 30, 50]
    data = {"Krämer (Spectralis)": ([0.932, 0.936, 0.941, 0.938], [0.761, 0.846, 0.868, 0.896]),
            "Boudriot 2024 (Iowa)": ([0.941, 0.963, 0.969, 0.962], [0.729, 0.814, 0.837, 0.859])}
    fig, ax = plt.subplots(figsize=(6, 4))
    for (name, (med, p5)), c in zip(data.items(), [PAT, "#8E6BBE"]):
        ax.plot(k, med, "o-", color=c, label=f"{name}: median")
        ax.plot(k, p5, "s--", color=c, label=f"{name}: worst 5% of draws")
    ax.axhline(0.95, color="black", lw=0.7, ls=":")
    ax.axhline(0.90, color=GREY, lw=0.7, ls=":")
    ax.text(51, 0.951, "0.95 target", fontsize=7.5); ax.text(51, 0.901, "0.90 criterion", fontsize=7.5)
    ax.set_xlabel("Number of local controls used to build the norm (k)")
    ax.set_ylabel("Held-out specificity at z < -1.645")
    ax.set_xticks(k); ax.set_ylim(0.7, 1.0); ax.set_xlim(8, 60)
    ax.legend(frameon=False, fontsize=7)
    fig.text(0.01, -0.02, "2000 random reference samples per k; FINDINGS_LOG §17 A2.", fontsize=7.5, color=GREY)
    fig.tight_layout()
    fig.savefig(out / "v3_fig9_localnorms.png", bbox_inches="tight")
    plt.close(fig)


def fig_intereye(out: Path, xlsx: Path) -> None:
    """Figure 7 (v4.1): inter-eye difference, and the three rules with the z-score from BOTH eyes
    (FINDINGS_LOG §23), Wilson 95% CIs. The original §18 comparison stays in Table 6."""
    from neurovision.pipeline.run_intereye_all_eyes_check import N_REPEATS, SEED, build
    from neurovision.stats.hardening import seeded_group_splits
    from neurovision.stats.normative import NORMATIVE_Z_CUTOFF, repeated_normative_zscore_cv
    from statsmodels.stats.proportion import proportion_confint
    from neurovision.data.ms_oct_large_reader import load_main_data
    k, covs = build(load_main_data(xlsx))
    labels, pids = k["label"].to_numpy(dtype=int), k[PATIENT_ID_COLUMN].to_numpy()
    z = repeated_normative_zscore_cv(k, GCIPL_COLUMN, covs, "label",
                                     split_fn=lambda s: seeded_group_splits(labels, pids, seed=s),
                                     n_repeats=N_REPEATS, base_seed=SEED)["z_mean"]
    k["zf"] = z < NORMATIVE_Z_CUTOFF
    k["comb"] = k["zf"] | k["flag"]
    pat, con = k[k["label"] == 1], k[k["label"] == 0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    bins = np.arange(0, 21, 0.5)
    for d, color, tag in [(con, "#4C78A8", "Controls"), (pat, "#E45756", "MS")]:
        a.hist(d["ied"].clip(upper=20), bins=bins, density=True, alpha=0.55, color=color, label=f"{tag} (n={len(d)})")
    a.axvline(4, color="black", ls="--", lw=1)
    a.text(4.3, a.get_ylim()[1] * 0.9, "4 µm", fontsize=9)
    a.set_xlabel("Inter-eye GCIPL difference (µm; values above 20 shown at 20)")
    a.set_ylabel("Density")
    a.legend(frameon=False)
    a.set_title("A  Difference between the eyes", loc="left", fontsize=10)
    rules = [("z alone\n(both eyes)", "zf"), ("Inter-eye\n≥ 4 µm alone", "flag"), ("Either", "comb")]
    x = np.arange(len(rules))
    for off, grp, color, tag in [(-0.18, pat, "#E45756", "Sensitivity (MS)"), (0.18, con, "#4C78A8", "Specificity (controls)")]:
        vals, lo, hi = [], [], []
        for _, c in rules:
            n_ok = int(grp[c].sum()) if tag.startswith("Sens") else int((~grp[c]).sum())
            l, h = proportion_confint(n_ok, len(grp), method="wilson")
            vals.append(n_ok / len(grp)); lo.append(max(0.0, n_ok / len(grp) - l)); hi.append(max(0.0, h - n_ok / len(grp)))
        b.bar(x + off, vals, 0.36, color=color, label=tag, yerr=[lo, hi], capsize=3, error_kw={"lw": 1})
        for i, v in enumerate(vals):
            b.text(i + off, v + hi[i] + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    b.set_xticks(x, [r for r, _ in rules])
    b.set_ylim(0, 1.15)
    b.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    b.set_title(f"B  Rules in the same {len(pat)} MS / {len(con)} controls", loc="left", fontsize=10)
    fig.text(0.01, -0.06, "Caution: in this dataset the optic-neuritis label is defined by the same 4 µm threshold. "
             "Error bars: Wilson 95% CI. Source: FINDINGS_LOG §23.", fontsize=8, color="#444444")
    fig.tight_layout()
    fig.savefig(out / "v41_fig7_intereye.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig7] z alone {int(pat['zf'].sum())}/{len(pat)}, either {int(pat['comb'].sum())}/{len(pat)}, "
          f"spec {int((~con['comb']).sum())}/{len(con)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kraemer-xlsx", type=Path, required=True)
    p.add_argument("--he-raw-dir", type=Path, required=True)
    p.add_argument("--boudriot-csv", type=Path, required=True)
    p.add_argument("--boudriot2024-dir", type=Path, required=True)
    p.add_argument("--intereye-only", action="store_true", help="only redraw Figure 7 (v4.1)")
    p.add_argument("--transport-only", action="store_true", help="only redraw Figure 6 (v4.2 labels)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.intereye_only:
        fig_intereye(a.out, a.kraemer_xlsx)
        return
    if a.transport_only:
        he, he_col = he_cohort(a.he_raw_dir)
        fig_transport(a.out, he, he_col)
        return
    fig_biology(a.out)
    fig_workflow(a.out)
    fig_forest(a.out)
    fig_incremental(a.out)
    fig_localnorms(a.out)
    k, _ = build_kraemer_cohort(a.kraemer_xlsx)
    he, he_col = he_cohort(a.he_raw_dir)
    b22, _ = build_boudriot_cohort(a.boudriot_csv)
    b24 = load_cohort(a.boudriot2024_dir)
    fig_roc(a.out, [("He 2019 MS", he, he_col, "pid", 100), ("Krämer MS", k, GCIPL_COLUMN, PATIENT_ID_COLUMN, 20),
                    ("Boudriot 2022 SSD", b22, "mgcipl", "id", 20), ("Boudriot 2024 same study", b24, "gcipl", "id", 20)])
    fig_transport(a.out, he, he_col)


if __name__ == "__main__":
    main()
