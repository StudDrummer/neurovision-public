"""
Statistics hardening for the real MS-OCT and Bissig findings (no A4/LEARN data).

  (1) Patient-level bootstrap 95% CIs (1000 resamples, stats/bootstrap.py) on
      the AUROC of the MS GCIP-alone and RNFL+GCIP logistic models.
  (2) The patient-grouped 5-fold CV repeated 100x with different fold seeds
      for those two models: mean/SD/min/max AUROC.
  (3) Mann-Whitney p for all 8 MS layers with Holm and Bonferroni adjustment,
      under (a) RNFL+GCIP as a 2-test family and (b) all 8 layers as one family.
  (4) Smallest correlation / AUROC detectable at 80% power (two-sided,
      alpha=0.05) for each MS and Bissig analysis, given its n.

Only aggregate numbers are printed. Item 4's per-analysis n values are taken
from the group sizes documented in the corresponding pipeline scripts and
commit history (the Findings Log itself is not in the repo); MS group sizes
are recomputed from the data here as a cross-check.

Usage:
    python -m neurovision.pipeline.run_ms_stats_hardening
"""
from __future__ import annotations

import argparse
import contextlib
import io

import numpy as np
import pandas as pd
from scipy import stats

from neurovision.data.ms_oct_reader import (
    LAYER_NAMES,
    DelineationReadError,
    build_ms_oct_manifest,
    load_patient_delineation,
)
from neurovision.data.splits import group_kfold_by_patient
from neurovision.config import SplitConfig
from neurovision.evaluation.metrics import auroc
from neurovision.models.retinal_features import build_feature_table
from neurovision.pipeline.run_leakage_audit import audit_manifest
from neurovision.stats.bootstrap import bootstrap_ci
from neurovision.stats.hardening import (
    adjust_pvalues,
    cv_pass,
    min_detectable_auroc,
    min_detectable_correlation,
    repeated_cv_summary,
)

MODELS = {
    "GCIP alone": ["gcip_thickness_um"],
    "RNFL+GCIP": ["rnfl_thickness_um", "gcip_thickness_um"],
}


def load_ms_features() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load the real MS-OCT expert-delineation feature table (all 8 layers),
    with the leakage audit run but its per-patient output suppressed."""
    with contextlib.redirect_stdout(io.StringIO()):
        manifest = build_ms_oct_manifest()
        report = audit_manifest(manifest)
        if not report["passed"]:
            raise SystemExit("Leakage audit FAILED - aborting.")
        delineations, kept = [], []
        for _, row in manifest.iterrows():
            try:
                delineations.append(load_patient_delineation(row["mat_path"]))
                kept.append(row)
            except DelineationReadError:
                continue
        kept_manifest = pd.DataFrame(kept).reset_index(drop=True)
        common_n = min(d.shape[0] for d in delineations)
        stack = np.stack([d[:common_n] for d in delineations])
        labels = kept_manifest["label"].values
        patient_ids = kept_manifest["patient_id"].values
        table = build_feature_table(stack, list(patient_ids), labels, modality="ms_oct_all_layers")
    return table, labels, patient_ids


def part1_bootstrap(table, labels, patient_ids, n_bootstrap: int, seed: int = 0) -> None:
    print("\n=== (1) Patient-level bootstrap 95% CI on AUROC "
          f"({n_bootstrap} resamples, seed={seed}; pooled out-of-fold predictions, existing deterministic 5-fold split) ===")
    print(f"{'Model':<14} {'mean-fold AUROC':>16} {'pooled OOF AUROC':>17} {'95% CI':>18} {'valid resamples':>16}")
    splits = list(group_kfold_by_patient(patient_ids, labels, SplitConfig()))
    for name, cols in MODELS.items():
        fold_aucs, oof = cv_pass(table, labels, patient_ids, cols, splits, seed=seed)
        ci = bootstrap_ci(auroc, labels, oof, n_bootstrap=n_bootstrap, patient_ids=patient_ids, seed=seed)
        interval = "[{:.3f}, {:.3f}]".format(ci["ci_low"], ci["ci_high"])
        print(f"{name:<14} {np.mean(fold_aucs):>16.3f} {ci['point_estimate']:>17.3f} "
              f"{interval:>18} {ci['n_bootstrap_valid']:>16}")
    print("Note: the bootstrap resamples held-out predictions; it does not re-fit the model per resample.")


def part2_repeated_cv(table, labels, patient_ids, n_repeats: int, seed: int = 0) -> None:
    print(f"\n=== (2) Patient-grouped 5-fold CV repeated {n_repeats}x "
          "(shuffled, label-stratified folds; fold seeds "
          f"{seed}..{seed + n_repeats - 1}) ===")
    print(f"{'Model':<14} {'metric':<18} {'mean':>7} {'SD':>7} {'min':>7} {'max':>7} {'n':>5}")
    for name, cols in MODELS.items():
        res = repeated_cv_summary(table, labels, patient_ids, cols, n_repeats=n_repeats, base_seed=seed)
        for key, label in (("mean_fold_auroc", "mean fold AUROC"), ("pooled_oof_auroc", "pooled OOF AUROC")):
            s = res[key]
            print(f"{name:<14} {label:<18} {s['mean']:>7.3f} {s['sd']:>7.3f} {s['min']:>7.3f} {s['max']:>7.3f} {s['n']:>5}")
    print("Note: the SD is fold-assignment variability only, not uncertainty from the finite patient sample (see CI above).")


def part3_multiplicity(table, labels) -> None:
    print("\n=== (3) Mann-Whitney U (two-sided), MS vs HC, all 8 layers: Holm and Bonferroni ===")
    pvals = []
    for layer in LAYER_NAMES:
        col = f"{layer.lower()}_thickness_um"
        hc = table.loc[table["label"] == 0, col].values
        ms = table.loc[table["label"] == 1, col].values
        pvals.append(stats.mannwhitneyu(hc, ms, alternative="two-sided").pvalue)
    pvals = np.array(pvals)

    fam_a_idx = [LAYER_NAMES.index("RNFL"), LAYER_NAMES.index("GCIP")]
    a_holm = dict(zip(fam_a_idx, adjust_pvalues(pvals[fam_a_idx], "holm")))
    a_bonf = dict(zip(fam_a_idx, adjust_pvalues(pvals[fam_a_idx], "bonferroni")))
    b_holm = adjust_pvalues(pvals, "holm")
    b_bonf = adjust_pvalues(pvals, "bonferroni")

    print(f"{'Layer':<6} {'raw p':>8} | {'(a) Holm m=2':>13} {'(a) Bonf m=2':>13} | {'(b) Holm m=8':>13} {'(b) Bonf m=8':>13}")
    for i, layer in enumerate(LAYER_NAMES):
        ah = f"{a_holm[i]:.4f}" if i in a_holm else "-"
        ab = f"{a_bonf[i]:.4f}" if i in a_bonf else "-"
        print(f"{layer:<6} {pvals[i]:>8.4f} | {ah:>13} {ab:>13} | {b_holm[i]:>13.4f} {b_bonf[i]:>13.4f}")
    print(f"Layers < 0.05: raw {int((pvals < .05).sum())}/8; (a) Holm {sum(v < .05 for v in a_holm.values())}/2, "
          f"Bonf {sum(v < .05 for v in a_bonf.values())}/2; (b) Holm {int((b_holm < .05).sum())}/8, "
          f"Bonf {int((b_bonf < .05).sum())}/8")


# (analysis, dataset, kind, n or (n_pos, n_neg)). Group sizes from the pipeline
# scripts' documented cohorts: MS 21 MS/14 HC; Bissig 14 AD/14 HC (primary
# group); MS confounder subset 21 MS + 5 patient-linkable HC; MS group-level
# demographics use all 14 HC rows.
POWER_ANALYSES = [
    ("MS raw-pixel CNN, 5-fold CV AUROC", "MS-OCT", "auroc", (21, 14)),
    ("MS RNFL+GCIP logistic AUROC", "MS-OCT", "auroc", (21, 14)),
    ("MS GCIP-alone logistic AUROC", "MS-OCT", "auroc", (21, 14)),
    ("MS per-layer Mann-Whitney (each of 8 layers)", "MS-OCT", "auroc", (21, 14)),
    ("MS age/gender group differences (n=14 HC vs 21 MS)", "MS-OCT", "auroc", (21, 14)),
    ("MS GCIP age-adjusted association (5 HC + 21 MS)*", "MS-OCT", "auroc", (21, 5)),
    ("MS classical-vs-expert feature correlations", "MS-OCT", "corr", 35),
    ("Bissig raw-pixel CNN DIFF (strict), 5-fold CV AUROC", "Bissig", "auroc", (12, 11)),  # 12 AD/11 HC: 5 of 28 skipped for LIGHT/DARK slice-count mismatch
    ("Bissig rnfl_diff / whole_diff association+CV AUROC", "Bissig", "auroc", (14, 14)),
    ("Bissig profile-shape / region AUROC", "Bissig", "auroc", (14, 14)),
    ("Bissig GC-IPL (dark/light/diff) AUROC", "Bissig", "auroc", (14, 14)),
    ("Bissig classical-vs-expert correlations (per condition)", "Bissig", "corr", 28),
]


def part4_power(table, labels) -> None:
    n_ms, n_hc = int((labels == 1).sum()), int((labels == 0).sum())
    assert (n_ms, n_hc) == (21, 14), f"MS group sizes changed: {n_ms} MS / {n_hc} HC"
    print("\n=== (4) Minimum detectable effect at 80% power (two-sided alpha=0.05) ===")
    print("AUROC: Hanley-McNeil normal approximation (symmetric: below-0.5 effects are 1-x); "
          "correlation: Fisher z.")
    print(f"{'Analysis':<56} {'dataset':<8} {'n':>10} {'min detectable':>16}")
    for name, ds, kind, n in POWER_ANALYSES:
        if kind == "auroc":
            val, n_str = f"AUROC >= {min_detectable_auroc(*n):.3f}", f"{n[0]}/{n[1]}"
        else:
            val, n_str = f"|r| >= {min_detectable_correlation(n):.3f}", str(n)
        print(f"{name:<56} {ds:<8} {n_str:>10} {val:>16}")
    print("*Detectable AUROC for the adjusted analysis is for the unadjusted comparison; "
          "covariate adjustment lowers power further.")
    print("Not a post-hoc power calculation on observed effects: these are design-based thresholds from n alone.")


def main():
    parser = argparse.ArgumentParser(description="Statistics hardening for the MS-OCT and Bissig findings.")
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    parser.add_argument("--n_repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0,
                         help="Seed for bootstrap resampling, repeated-CV base fold-seed, and CV model fits.")
    args = parser.parse_args()

    table, labels, patient_ids = load_ms_features()
    print(f"[run_ms_stats_hardening] MS-OCT: n={len(labels)} patients ({int((labels == 1).sum())} MS, "
          f"{int((labels == 0).sum())} HC); leakage audit passed. seed={args.seed}")
    part1_bootstrap(table, labels, patient_ids, args.n_bootstrap, seed=args.seed)
    part2_repeated_cv(table, labels, patient_ids, args.n_repeats, seed=args.seed)
    part3_multiplicity(table, labels)
    part4_power(table, labels)


if __name__ == "__main__":
    main()
