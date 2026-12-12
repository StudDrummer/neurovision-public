"""
Corrections from the 2026-10-21 statistical audit of the analysis code.
Two problems were found; this script quantifies both on the logged cohorts.
It changes no logged analysis and adds no new hypothesis.

PART consistent-ci
  The GCIPL-alone AUROC in run_ms_oct_retfound_embedding_test.py (He 2019,
  Model 3), run_ms_oct_large_gcipl_analysis.py (Kraemer) and
  run_schizophrenia_oct_mgcipl_analysis.py (Boudriot 2022, reused for the
  2024 release) reports as its point estimate the MEAN of the per-repeat
  pooled AUROCs, but bootstraps its 95% CI from ONE different, unshuffled
  GroupKFold split. The interval is therefore not centred on the reported
  number. Here, for each cohort and with the same fold seeds as the logged
  run:
    (1) the logged statistic is recomputed (mean of per-repeat pooled
        AUROCs; reproduction check),
    (2) each person's mean held-out probability over the same repeats is
        formed (stats/incremental.repeated_oof_probabilities), and its AUROC
        is reported with a patient-level bootstrap CI (1000, seed 0) on that
        same vector, so point and interval match.
  Repeats: 100 for He (as logged), 20 for the others.

PART conditional-perm --cohort {kraemer, boudriot2022, boudriot2024}
  The incremental-value permutation p (stats/incremental.
  permutation_delta_auroc) shuffles GC-IPL marginally, which also breaks its
  correlation with age and sex, so it tests unconditional independence. This
  re-tests the primary demographic comparison (A = age + sex, B = A +
  GC-IPL) with the Freedman-Lane conditional null
  (conditional_permutation_delta_auroc): 1000 permutations, 20 repeats,
  seed 0, same cohorts, folds and observed delta as FINDINGS_LOG sections
  9 and 10.

Fixed before running, 2026-10-21. Nothing else is computed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.data.ms_oct_large_reader import AGE_COLUMN, GCIPL_COLUMN, PATIENT_ID_COLUMN, SEX_COLUMN
from neurovision.data.ms_oct_reader import DelineationReadError, build_ms_oct_manifest, load_patient_delineation
from neurovision.evaluation.metrics import auroc
from neurovision.models.retinal_features import build_feature_table
from neurovision.pipeline.run_normative_gcipl_zscore import (
    DEFAULT_BOUDRIOT_CSV,
    DEFAULT_KRAEMER_XLSX,
    build_boudriot_cohort,
    build_kraemer_cohort,
    complete_cases,
)
from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import DEFAULT_DATA_DIR, load_cohort
from neurovision.stats.bootstrap import bootstrap_ci
from neurovision.stats.hardening import repeated_cv_summary
from neurovision.stats.incremental import conditional_permutation_delta_auroc, repeated_oof_probabilities
from neurovision.config import MS_OCT_RAW_DIR

N_BOOTSTRAP = 1000
SEED = 0


def he_cohort(raw_dir: Path) -> tuple[pd.DataFrame, str]:
    """Same feature table as run_ms_oct_retfound_embedding_test.part_b_gcip_alone."""
    manifest = build_ms_oct_manifest(raw_dir)
    delineations, kept = [], []
    for _, row in manifest.iterrows():
        try:
            delineations.append(load_patient_delineation(row["mat_path"]))
            kept.append(row)
        except DelineationReadError as e:
            print(f"  SKIPPING {row['patient_id']}: {e}")
    kept = pd.DataFrame(kept).reset_index(drop=True)
    common_n = min(d.shape[0] for d in delineations)
    stack = np.stack([d[:common_n] for d in delineations])
    labels = kept["label"].values
    table = build_feature_table(stack, list(kept["patient_id"]), labels, modality="ms_oct_manual")
    table["label"] = labels
    table["pid"] = kept["patient_id"].values
    return table, "gcip_thickness_um"


def consistent_ci(name: str, df: pd.DataFrame, value_col: str, pid_col: str, n_repeats: int) -> dict:
    df = df.dropna(subset=[value_col, "label"]).reset_index(drop=True)
    labels = df["label"].to_numpy(dtype=int)
    pids = df[pid_col].to_numpy()
    logged = repeated_cv_summary(df, labels, pids, [value_col], n_repeats=n_repeats, base_seed=SEED)["pooled_oof_auroc"]
    probs = repeated_oof_probabilities(df, labels, pids, {"m": [value_col]}, n_repeats=n_repeats, base_seed=SEED)["m"]
    ci = bootstrap_ci(auroc, labels, probs, n_bootstrap=N_BOOTSTRAP, patient_ids=pids, seed=SEED)
    print(f"{name}: n={len(df)} ({int(labels.sum())}/{int((labels == 0).sum())}), {n_repeats} repeats")
    print(f"  logged statistic (mean of per-repeat pooled AUROCs): {logged['mean']:.3f} (sd {logged['sd']:.3f})")
    print(f"  AUROC of mean held-out probability: {ci['point_estimate']:.3f}, "
          f"bootstrap 95% CI [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] ({ci['n_bootstrap_valid']} valid)")
    return {"cohort": name, "n": len(df), "logged_mean_pooled": logged["mean"], "auroc_mean_prob": ci["point_estimate"],
            "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]}


def conditional_perm(name: str, df: pd.DataFrame, value_col: str, covariates: list[str], pid_col: str,
                     n_permutations: int) -> None:
    df = complete_cases(df, value_col, covariates)
    labels = df["label"].to_numpy(dtype=int)
    pids = df[pid_col].to_numpy()
    probs = repeated_oof_probabilities(df, labels, pids, {"A": covariates, "B": covariates + [value_col]},
                                       n_repeats=20, base_seed=SEED)
    delta = auroc(labels, probs["B"]) - auroc(labels, probs["A"])
    print(f"{name}: n={len(df)}; A = {' + '.join(covariates)}; observed delta AUROC = {delta:+.3f}")
    r = conditional_permutation_delta_auroc(df, labels, pids, covariates, value_col, delta, probs["A"],
                                            n_permutations=n_permutations, n_repeats=20, base_seed=SEED)
    print(f"  R^2 of {value_col} on covariates: {r['r2_added_on_base']:.3f}")
    print(f"  Freedman-Lane conditional permutation p (one-sided, {r['n_permutations']}): {r['p_value']:.4f} "
          f"(null mean {r['null_mean']:+.3f}, sd {r['null_sd']:.3f})")


def main():
    parser = argparse.ArgumentParser(description="Audit corrections (consistent CIs; conditional permutation).")
    parser.add_argument("--part", choices=["consistent-ci", "conditional-perm"], required=True)
    parser.add_argument("--cohort", choices=["kraemer", "boudriot2022", "boudriot2024"])
    parser.add_argument("--he-raw-dir", type=Path, default=MS_OCT_RAW_DIR)
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    parser.add_argument("--boudriot2024-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--n-permutations", type=int, default=1000)
    args = parser.parse_args()

    if args.part == "consistent-ci":
        rows = []
        he, he_col = he_cohort(args.he_raw_dir)
        rows.append(consistent_ci("He 2019 GCIP", he, he_col, "pid", n_repeats=100))
        kraemer, _ = build_kraemer_cohort(args.kraemer_xlsx)
        rows.append(consistent_ci("Kraemer GCIPL_new", kraemer, GCIPL_COLUMN, PATIENT_ID_COLUMN, n_repeats=20))
        b22, _ = build_boudriot_cohort(args.boudriot_csv)
        rows.append(consistent_ci("Boudriot 2022 mgcipl", b22, "mgcipl", "id", n_repeats=20))
        b24 = load_cohort(args.boudriot2024_dir)
        rows.append(consistent_ci("Boudriot 2024 gcipl", b24, "gcipl", "id", n_repeats=20))
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        return

    if args.cohort == "kraemer":
        df, _ = build_kraemer_cohort(args.kraemer_xlsx)
        conditional_perm("Kraemer 2024", df, GCIPL_COLUMN, [AGE_COLUMN, SEX_COLUMN], PATIENT_ID_COLUMN,
                         args.n_permutations)
    elif args.cohort == "boudriot2022":
        df, _ = build_boudriot_cohort(args.boudriot_csv)
        conditional_perm("Boudriot 2022", df, "mgcipl", ["age", "is_female"], "id", args.n_permutations)
    else:
        df = load_cohort(args.boudriot2024_dir)
        conditional_perm("Boudriot 2024", df, "gcipl", ["age", "is_female"], "id", args.n_permutations)


if __name__ == "__main__":
    main()
