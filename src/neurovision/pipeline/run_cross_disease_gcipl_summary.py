"""
Cross-disease GC-IPL/GCIPL/mGCIPL summary: one row per cohort, computing
the SAME battery of standardized-effect-size statistics on each cohort's
own ganglion-cell/inner-plexiform-layer biomarker, using only existing
readers and stats functions (data/ms_oct_reader.py, data/ms_oct_large_reader.py,
data/schizophrenia_oct_reader.py, data/bissig_xlsx_reader.py,
stats/bootstrap.py, stats/effect_size.py, stats/hardening.py) -- nothing
here reimplements a reader or a statistical test.

Cohorts (6 rows):
  - He 2019 MS (expert GCIP): MS vs HC, gcip_thickness_um (real expert
    manual delineation, data/ms_oct_reader.py). Age-adjusted row uses only
    the patient-linked age subset (n=26: all 21 MS + the 5 HC patients
    whose age can be linked to their own GCIP row -- see
    run_ms_oct_confounder_check.py's module docstring for why the other 9
    HC patients' age cannot be linked to a specific patient).
  - Kraemer RRMS/PPMS/SPMS vs control (3 rows): GCIPL_new, baseline +
    ON-history-excluded + eye-averaged participant cohort (same pipeline
    as run_ms_oct_large_gcipl_analysis.py), each MS subtype compared to
    control separately, not pooled.
  - Boudriot schizophrenia+schizoaffective vs control: mgcipl, participant-
    level eye-averaged cohort (data/schizophrenia_oct_reader.py), diagnosis
    4 (brief psychotic disorder) excluded, same combined group as
    run_schizophrenia_oct_mgcipl_analysis.py's primary analysis.
  - Bissig AD vs HC: gcipl_dark from
    data/bissig_xlsx_reader.estimate_gcipl_thickness(), labelled
    APPROXIMATED throughout (see run_gcipl_vs_ad.py's module docstring --
    this is a reflectivity-curve-derived estimate, not expert
    segmentation, and this dataset has no age/sex covariates at all per
    inspect_bissig_covariates.py, so its age-adjusted row is N/A, not 0
    or a guess).

Per cohort: n per group; Hedges' g (bias-corrected Cohen's d) with
patient-level bootstrap 95% CI; Mann-Whitney-equivalent AUROC (raw
biomarker value as the score, group as the label -- i.e. NOT a fitted
classifier) with the same bootstrap CI machinery; an age-adjusted
standardized difference (OLS of z-scored GCIPL on group + z-scored age)
where a per-patient age exists for at least 2 group levels; and the
minimum AUROC detectable at 80% power for that cohort's own (n_pos,
n_neg) (stats/hardening.min_detectable_auroc).

Deliberately NOT computed: any pooled/meta-analytic estimate across
cohorts. These four datasets use different OCT devices, different scan
protocols, and different GC-IPL segmentation methods -- only He 2019 is
expert manual segmentation; Kraemer (GCIPL_new) and Boudriot (mgcipl) are
each device's own segmentation software output (automated, but not
approximated the way Bissig is); Bissig is a reflectivity-curve
approximation with no segmentation ground truth at all. Pooling them into
one effect size would imply they are the same measurement, which has not
been established. The figure's caption says this explicitly.

Usage:
    python -m neurovision.pipeline.run_cross_disease_gcipl_summary
    python -m neurovision.pipeline.run_cross_disease_gcipl_summary --figure-only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from neurovision.config import MS_OCT_LARGE_RAW_DIR, MS_OCT_RAW_DIR, SCHIZOPHRENIA_OCT_RAW_DIR
from neurovision.data.bissig_xlsx_reader import build_bissig_thickness_table
from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    DIAGNOSIS_COLUMN,
    GCIPL_COLUMN,
    PATIENT_ID_COLUMN,
    apply_on_history_eye_exclusion,
    average_eyes_to_participant,
    load_main_data,
    select_baseline_included_rows,
)
from neurovision.data.ms_oct_reader import DelineationReadError, build_ms_oct_manifest, load_patient_delineation
from neurovision.data.schizophrenia_oct_reader import assign_combined_group, load_raw, to_participant_level_eye_averaged
from neurovision.evaluation.metrics import auroc
from neurovision.models.retinal_features import build_feature_table
from neurovision.pipeline.run_classical_vs_expert_validation import DEFAULT_XLSX_RAW_DIR
from neurovision.stats.bootstrap import bootstrap_ci
from neurovision.stats.effect_size import age_adjusted_standardized_difference, hedges_g_metric
from neurovision.stats.hardening import min_detectable_auroc

OUT_CSV = Path(__file__).resolve().parents[3] / "figures" / "cross_disease_gcipl_summary.csv"
OUT_FIG = Path(__file__).resolve().parents[3] / "figures" / "fig_cross_disease_gcipl.png"

DEFAULT_KRAEMER_REFERENCE_XLSX = MS_OCT_LARGE_RAW_DIR / "source_data" / "NCOMMS-22-06020F_SourceData.xlsx"
DEFAULT_SCHIZOPHRENIA_CSV = SCHIZOPHRENIA_OCT_RAW_DIR / "data.csv"

KRAEMER_SUBTYPE_CODES = {"RRMS": 1, "PPMS": 2, "SPMS": 3}
KRAEMER_CONTROL_CODE = 0


def summarize_cohort(
    name: str,
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    age_col: str | None,
    patient_id_col: str,
    approximated: bool,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict:
    """One summary row: n per group, Hedges' g + bootstrap CI, Mann-Whitney
    AUROC + bootstrap CI (both via stats/bootstrap.bootstrap_ci, resampled
    at the patient level), an age-adjusted standardized difference if
    age_col is usable, and the minimum detectable AUROC at this n."""
    cols = [value_col, group_col, patient_id_col] + ([age_col] if age_col else [])
    sub = df[cols].dropna(subset=[value_col, group_col])
    labels = sub[group_col].values.astype(int)
    scores = sub[value_col].values.astype(float)
    patient_ids = sub[patient_id_col].values
    n_disease, n_control = int((labels == 1).sum()), int((labels == 0).sum())

    g_ci = bootstrap_ci(hedges_g_metric, labels, scores, n_bootstrap=n_bootstrap, patient_ids=patient_ids, seed=seed)
    a_ci = bootstrap_ci(auroc, labels, scores, n_bootstrap=n_bootstrap, patient_ids=patient_ids, seed=seed)

    age_result = None
    if age_col is not None:
        age_sub = sub.dropna(subset=[age_col])
        if age_sub[group_col].nunique() == 2 and len(age_sub) >= 4:
            age_result = age_adjusted_standardized_difference(age_sub, value_col, group_col, age_col)

    return {
        "cohort": name,
        "value_col": value_col,
        "approximated": approximated,
        "n_disease": n_disease,
        "n_control": n_control,
        "n_total": n_disease + n_control,
        "hedges_g": g_ci["point_estimate"],
        "hedges_g_ci_low": g_ci["ci_low"],
        "hedges_g_ci_high": g_ci["ci_high"],
        "auroc": a_ci["point_estimate"],
        "auroc_ci_low": a_ci["ci_low"],
        "auroc_ci_high": a_ci["ci_high"],
        "age_adjusted_std_diff": age_result["std_diff"] if age_result else np.nan,
        "age_adjusted_ci_low": age_result["ci_low"] if age_result else np.nan,
        "age_adjusted_ci_high": age_result["ci_high"] if age_result else np.nan,
        "age_adjusted_p": age_result["p_value"] if age_result else np.nan,
        "age_adjusted_n": age_result["n"] if age_result else 0,
        "age_available": age_result is not None,
        "min_detectable_auroc": min_detectable_auroc(n_disease, n_control),
    }


def build_he2019_row(raw_dir: Path = MS_OCT_RAW_DIR, seed: int = 0) -> dict:
    print("[run_cross_disease_gcipl_summary] Loading He 2019 MS-OCT (expert GCIP)...")
    manifest = build_ms_oct_manifest(raw_dir=raw_dir)
    delineations, kept_rows = [], []
    for _, row in manifest.iterrows():
        try:
            delineations.append(load_patient_delineation(row["mat_path"]))
            kept_rows.append(row)
        except DelineationReadError as e:
            print(f"  SKIPPING {row['patient_id']}: {e}")
    kept = pd.DataFrame(kept_rows).reset_index(drop=True)
    common_n = min(d.shape[0] for d in delineations)
    stack = np.stack([d[:common_n] for d in delineations])
    labels = kept["label"].values
    patient_ids = kept["patient_id"].values

    table = build_feature_table(stack, list(patient_ids), labels, modality="ms_oct_manual")
    # Patient-linked age only (NaN for the 9 hc01-hc09 demographics.csv ID-collision
    # patients -- see data/ms_oct_reader.py's docstring and run_ms_oct_confounder_check.py).
    table["age"] = kept["age"].values
    table["patient_id"] = patient_ids
    return summarize_cohort(
        "He 2019 MS (expert GCIP)", table, "gcip_thickness_um", "label", "age", "patient_id",
        approximated=False, seed=seed,
    )


def build_kraemer_rows(reference_xlsx: Path = DEFAULT_KRAEMER_REFERENCE_XLSX, seed: int = 0) -> list[dict]:
    print("[run_cross_disease_gcipl_summary] Loading Kraemer large MS-OCT (GCIPL_new)...")
    df = load_main_data(reference_xlsx)
    baseline = select_baseline_included_rows(df)
    kept, excl_stats = apply_on_history_eye_exclusion(baseline)
    participant = average_eyes_to_participant(kept)
    print(f"  Baseline + ON-exclusion + eye-averaging: {excl_stats['n_patients_after']} patients kept "
          f"({excl_stats['n_patients_fully_excluded']} fully excluded).")

    rows = []
    for subtype_name, code in KRAEMER_SUBTYPE_CODES.items():
        sub = participant[participant[DIAGNOSIS_COLUMN].isin([code, KRAEMER_CONTROL_CODE])].copy()
        sub["group"] = (sub[DIAGNOSIS_COLUMN] == code).astype(int)
        rows.append(summarize_cohort(
            f"Kraemer {subtype_name} vs control", sub, GCIPL_COLUMN, "group", AGE_COLUMN, PATIENT_ID_COLUMN,
            approximated=False, seed=seed,
        ))
    return rows


def build_boudriot_row(csv_path: Path = DEFAULT_SCHIZOPHRENIA_CSV, seed: int = 0) -> dict:
    print("[run_cross_disease_gcipl_summary] Loading Boudriot schizophrenia-OCT (mgcipl)...")
    raw = load_raw(csv_path)
    participant = to_participant_level_eye_averaged(raw)
    participant["group"] = assign_combined_group(participant["diagnosis"]).map({"control": 0, "patient": 1})
    sub = participant[participant["group"].notna()].copy()
    sub["group"] = sub["group"].astype(int)
    return summarize_cohort(
        "Boudriot schizophrenia+schizoaffective vs control", sub, "mgcipl", "group", "age", "id",
        approximated=False, seed=seed,
    )


def build_bissig_row(seed: int = 0, xlsx_raw_dir: Path = DEFAULT_XLSX_RAW_DIR) -> dict:
    print("[run_cross_disease_gcipl_summary] Loading Bissig AD/HC (estimate_gcipl_thickness, dark, APPROXIMATED)...")
    df = build_bissig_thickness_table(raw_dir=xlsx_raw_dir, include_excluded_groups=False)
    failed = df[df["gcipl_dark_reason"].ne("ok")]
    for _, row in failed.iterrows():
        print(f"  SKIPPING {row['patient_id']}: gcipl_dark {row['gcipl_dark_reason']}")
    df = df[~df.index.isin(failed.index)].copy()
    # No age/sex/vascular-risk covariates exist anywhere in this archive
    # (confirmed by inspect_bissig_covariates.py) -- age_col=None, not a
    # best-effort guess, so the age-adjusted row is explicitly N/A below.
    return summarize_cohort(
        "Bissig AD vs HC (GC-IPL, dark, APPROXIMATED)", df, "gcipl_dark", "label", None, "patient_id",
        approximated=True, seed=seed,
    )


def make_forest_plot(results: pd.DataFrame, out_path: Path) -> None:
    """Two panels sharing the cohort (y) axis: left is the unadjusted
    Hedges' g (all rows); right is the age-adjusted standardized
    difference, for rows where a usable per-patient age exists -- 'no
    covariates' in place of a point for Bissig (no age/sex/vascular-risk
    fields exist anywhere in that archive), and the reduced n annotated
    wherever the age-adjusted subset is smaller than the row's full n
    (He 2019: age-adjusted n=26 of 35, since only 5 of 14 HC patients
    have a per-patient-linked age -- see build_he2019_row). Reads only
    the columns already in `results`; recomputes nothing."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True, figsize=(14, 0.52 * len(results) + 2.2), facecolor="white")

    y_positions = np.arange(len(results))[::-1]
    ax1.set_ylim(y_positions.min() - 0.6, y_positions.max() + 0.6)

    for y, row in zip(y_positions, results.itertuples()):
        color = "#B33F3F" if row.approximated else "#4C78A8"
        marker = "s" if row.approximated else "o"

        ax1.plot([row.hedges_g_ci_low, row.hedges_g_ci_high], [y, y], color=color, linewidth=1.6, zorder=2)
        ax1.scatter([row.hedges_g], [y], color=color, s=60, zorder=3, marker=marker)

        if row.age_available:
            ax2.plot([row.age_adjusted_ci_low, row.age_adjusted_ci_high], [y, y], color=color, linewidth=1.6, zorder=2)
            ax2.scatter([row.age_adjusted_std_diff], [y], color=color, s=60, zorder=3, marker=marker)
            if row.age_adjusted_n < row.n_total:
                ax2.annotate(f"n={row.age_adjusted_n}", xy=(row.age_adjusted_ci_high, y), xytext=(6, 0),
                             textcoords="offset points", va="center", fontsize=8.5, color="#444444")
        else:
            ax2.text(0, y, "no covariates", ha="center", va="center", fontsize=9.5, style="italic", color="#777777")

    labels = [f"{row.cohort} (n={row.n_disease} vs {row.n_control})" for row in results.itertuples()]
    ax1.set_yticks(y_positions)
    ax1.set_yticklabels(labels, fontsize=10)

    for ax, xlabel, title in (
        (ax1, "Hedges' g (disease vs. control), bootstrap 95% CI", "Unadjusted"),
        (ax2, "Age-adjusted standardized difference (OLS), 95% CI", "Age-adjusted"),
    ):
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--", zorder=1)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=11.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig.suptitle("GC-IPL/GCIPL/mGCIPL standardized difference across cohorts", fontsize=13)

    caption = (
        "No pooled/meta-analytic estimate shown: cohorts differ in OCT device and GC-IPL\n"
        "segmentation method -- only He 2019 is expert manual segmentation; Kraemer and Boudriot\n"
        "use each device's own segmentation software; Bissig is a reflectivity-curve approximation\n"
        "with no segmentation ground truth. Pooling would assume they measure the same thing, which\n"
        "is not established. Squares = approximated (Bissig); circles = expert-segmented or device-\n"
        "software GC-IPL."
    )
    fig.text(0.02, 0.015, caption, ha="left", va="bottom", fontsize=8.5, wrap=True)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.86, bottom=0.30, wspace=0.4)
    out_path.parent.mkdir(exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Cross-disease GC-IPL/GCIPL/mGCIPL standardized-effect-size summary.")
    parser.add_argument("--ms-oct-raw-dir", type=Path, default=MS_OCT_RAW_DIR, help="He 2019 MS-OCT raw dir.")
    parser.add_argument("--kraemer-reference-xlsx", type=Path, default=DEFAULT_KRAEMER_REFERENCE_XLSX)
    parser.add_argument("--schizophrenia-csv", type=Path, default=DEFAULT_SCHIZOPHRENIA_CSV)
    parser.add_argument("--bissig-xlsx-raw-dir", type=Path, default=DEFAULT_XLSX_RAW_DIR)
    parser.add_argument("--seed", type=int, default=0, help="Seed for bootstrap CI resampling.")
    parser.add_argument("--figure-only", action="store_true",
                         help="Skip recomputation entirely; just redraw the figure from the existing CSV.")
    args = parser.parse_args()

    if args.figure_only:
        results = pd.read_csv(OUT_CSV)
        print(f"[run_cross_disease_gcipl_summary] --figure-only: read {len(results)} rows from {OUT_CSV}, recomputing nothing.")
        make_forest_plot(results, OUT_FIG)
        return

    rows = (
        [build_he2019_row(args.ms_oct_raw_dir, seed=args.seed)]
        + build_kraemer_rows(args.kraemer_reference_xlsx, seed=args.seed)
        + [
            build_boudriot_row(args.schizophrenia_csv, seed=args.seed),
            build_bissig_row(args.seed, args.bissig_xlsx_raw_dir),
        ]
    )
    results = pd.DataFrame(rows)

    pd.set_option("display.width", 200)
    print("\n=== Cross-disease GC-IPL summary ===")
    print(results[["cohort", "approximated", "n_disease", "n_control", "hedges_g", "hedges_g_ci_low",
                    "hedges_g_ci_high", "auroc", "auroc_ci_low", "auroc_ci_high", "age_adjusted_std_diff",
                    "age_adjusted_n", "min_detectable_auroc"]].to_string(index=False))

    OUT_CSV.parent.mkdir(exist_ok=True)
    results.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV}")

    make_forest_plot(results, OUT_FIG)


if __name__ == "__main__":
    main()
