"""
Pre-specified incremental-value analysis: does GC-IPL add held-out
discrimination BEYOND the covariates a clinician already has? Run on two
datasets separately (never pooled -- different devices and segmentation
software):

  - Kraemer et al. 2024 source-data file: the SAME baseline +
    ON-history-excluded + eye-averaged cohort as
    run_ms_oct_large_gcipl_analysis.py / run_normative_gcipl_zscore.py,
    GCIPL_new, MS vs control.
  - Boudriot et al. 2022: the SAME participant-level eye-averaged cohort
    as run_schizophrenia_oct_mgcipl_analysis.py, mgcipl, schizophrenia +
    schizoaffective vs control (diagnosis 4 excluded).

The adjusted ORs already logged say GC-IPL is associated with diagnosis
after adjustment. This asks the different, clinically framed question: if
you already know a person's covariates, how much better does knowing
their GC-IPL let you rank who has the disease, on people the model never
saw?

METHOD (fixed before looking at any result, 2026-10-20):
  Models, all logistic regression with a training-fold-only scaler
  (stats/hardening.cv_pass):
    A = covariates only
    B = covariates + GC-IPL
    C = GC-IPL only (reference; reproduces the logged GC-IPL-alone AUROC)
  Covariate sets:
    PRIMARY   "demographic": age + sex, in both datasets.
    SECONDARY "extended":   Kraemer: age + sex + center (dummy-coded).
                            Boudriot: age + sex + t1d + t2d + hypertension
                            + smoking + bmi. mac_signal_strength is left
                            out on purpose: it is a property of the same
                            OCT scan, so it is not information available
                            without the retinal measurement.
  CV: patient-grouped, label-stratified 5-fold, repeated 20x with fold
  seeds 0..19; A, B and C share the identical folds in every repeat.
  Each person's score is the mean of their 20 held-out probabilities.

REPORTED:
  - Pooled held-out AUROC of A, B and C, patient-level bootstrap 95% CI
    (1000 resamples, seed 0).
  - delta AUROC = B - A, paired patient-level bootstrap 95% CI, and a
    one-sided permutation p (1000 permutations, seed 0) that shuffles
    GC-IPL only and refits B with the identical 20-repeat recipe.
  - Brier score of A and B and the paired bootstrap CI on B - A.
  - Primary family: the two demographic-set permutation p values, Holm.
    The extended-set results are secondary and reported uncorrected.

Nothing else is computed here.

Usage:
    python -m neurovision.pipeline.run_incremental_value_gcipl \\
        --kraemer-xlsx ~/neurovision_data/ms_oct_large/... \\
        --boudriot-csv ~/neurovision_data/schizophrenia_oct/data.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.data.ms_oct_large_reader import AGE_COLUMN, GCIPL_COLUMN, PATIENT_ID_COLUMN, SEX_COLUMN
from neurovision.evaluation.metrics import auroc
from neurovision.pipeline.run_normative_gcipl_zscore import (
    DEFAULT_BOUDRIOT_CSV,
    DEFAULT_KRAEMER_XLSX,
    build_boudriot_cohort,
    build_kraemer_cohort,
    complete_cases,
)
from neurovision.stats.bootstrap import bootstrap_ci, bootstrap_metric_difference
from neurovision.stats.hardening import adjust_pvalues
from neurovision.stats.incremental import brier_score, permutation_delta_auroc, repeated_oof_probabilities

N_REPEATS = 20
BASE_SEED = 0
N_BOOTSTRAP = 1000
N_PERMUTATIONS = 1000

BOUDRIOT_EXTRA_COVARIATES = ["t1d", "t2d", "hypertension", "smoking", "bmi"]


def run_comparison(
    name: str,
    cohort: pd.DataFrame,
    value_col: str,
    covariates: list[str],
    patient_id_col: str,
    n_repeats: int = N_REPEATS,
    n_bootstrap: int = N_BOOTSTRAP,
    n_permutations: int = N_PERMUTATIONS,
) -> dict:
    print(f"\n{'=' * 78}\n{name}\n{'=' * 78}")
    cohort = complete_cases(cohort, value_col, covariates)
    labels = cohort["label"].to_numpy(dtype=int)
    patient_ids = cohort[patient_id_col].to_numpy()
    print(f"  Analysis cohort: n={len(cohort)} ({int((labels == 1).sum())} disease, "
          f"{int((labels == 0).sum())} control)")
    print(f"  A = {' + '.join(covariates)}")
    print(f"  B = A + {value_col}")
    print(f"  C = {value_col} only")

    probs = repeated_oof_probabilities(
        cohort, labels, patient_ids,
        {"A": covariates, "B": covariates + [value_col], "C": [value_col]},
        n_repeats=n_repeats, base_seed=BASE_SEED,
    )

    result = {"analysis": name, "n_disease": int((labels == 1).sum()), "n_control": int((labels == 0).sum())}
    for m in ("A", "B", "C"):
        ci = bootstrap_ci(auroc, labels, probs[m], n_bootstrap=n_bootstrap, patient_ids=patient_ids, seed=BASE_SEED)
        result.update({f"auroc_{m}": ci["point_estimate"], f"auroc_{m}_ci_low": ci["ci_low"],
                       f"auroc_{m}_ci_high": ci["ci_high"]})
        print(f"  AUROC {m}: {ci['point_estimate']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")

    delta = bootstrap_metric_difference(
        auroc, labels, probs["B"], probs["A"], n_bootstrap=n_bootstrap, patient_ids=patient_ids, seed=BASE_SEED,
    )
    perm = permutation_delta_auroc(
        cohort, labels, patient_ids, covariates, value_col, delta["point_diff"], probs["A"],
        n_permutations=n_permutations, n_repeats=n_repeats, base_seed=BASE_SEED,
    )
    print(f"  delta AUROC (B - A): {delta['point_diff']:+.3f} [{delta['ci_low']:+.3f}, {delta['ci_high']:+.3f}], "
          f"excludes 0: {delta['excludes_zero']}")
    print(f"  Permutation p (one-sided, {perm['n_permutations']} shuffles of {value_col}): {perm['p_value']:.4f} "
          f"(null mean {perm['null_mean']:+.3f}, sd {perm['null_sd']:.3f})")

    brier_a, brier_b = brier_score(labels, probs["A"]), brier_score(labels, probs["B"])
    brier_delta = bootstrap_metric_difference(
        brier_score, labels, probs["B"], probs["A"], n_bootstrap=n_bootstrap, patient_ids=patient_ids,
        seed=BASE_SEED,
    )
    print(f"  Brier A: {brier_a:.4f}  Brier B: {brier_b:.4f}  B - A: {brier_delta['point_diff']:+.4f} "
          f"[{brier_delta['ci_low']:+.4f}, {brier_delta['ci_high']:+.4f}] (negative = B better)")

    result.update({
        "delta_auroc": delta["point_diff"], "delta_ci_low": delta["ci_low"], "delta_ci_high": delta["ci_high"],
        "perm_p": perm["p_value"], "perm_null_mean": perm["null_mean"],
        "brier_A": brier_a, "brier_B": brier_b, "brier_delta": brier_delta["point_diff"],
        "brier_delta_ci_low": brier_delta["ci_low"], "brier_delta_ci_high": brier_delta["ci_high"],
    })
    return result


def main():
    parser = argparse.ArgumentParser(description="Pre-specified GC-IPL incremental-value analysis (Kraemer + Boudriot).")
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    parser.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS)
    args = parser.parse_args()

    print("[run_incremental_value_gcipl] Pre-specified incremental-value analysis; "
          f"{N_REPEATS} repeats, base seed {BASE_SEED}, {N_BOOTSTRAP} bootstrap resamples, "
          f"{args.n_permutations} permutations.")

    print("\nLoading Kraemer cohort...")
    kraemer, kraemer_extended = build_kraemer_cohort(args.kraemer_xlsx)
    print("\nLoading Boudriot cohort...")
    boudriot, _ = build_boudriot_cohort(args.boudriot_csv)

    demographic_k = [AGE_COLUMN, SEX_COLUMN]
    demographic_b = ["age", "is_female"]
    kw = {"n_permutations": args.n_permutations}

    primary = [
        run_comparison("PRIMARY Kraemer 2024 (GCIPL_new), demographic", kraemer, GCIPL_COLUMN, demographic_k,
                       PATIENT_ID_COLUMN, **kw),
        run_comparison("PRIMARY Boudriot 2022 (mgcipl), demographic", boudriot, "mgcipl", demographic_b, "id", **kw),
    ]
    secondary = [
        run_comparison("SECONDARY Kraemer 2024 (GCIPL_new), extended", kraemer, GCIPL_COLUMN, kraemer_extended,
                       PATIENT_ID_COLUMN, **kw),
        run_comparison("SECONDARY Boudriot 2022 (mgcipl), extended", boudriot, "mgcipl",
                       demographic_b + BOUDRIOT_EXTRA_COVARIATES, "id", **kw),
    ]

    holm = adjust_pvalues([r["perm_p"] for r in primary], "holm")
    for r, h in zip(primary, holm):
        r["perm_p_holm"] = float(h)
    for r in secondary:
        r["perm_p_holm"] = float("nan")

    summary = pd.DataFrame(primary + secondary)
    print(f"\n\n{'=' * 78}\nSUMMARY (pooled held-out predictions; Holm over the 2 primary rows only)\n{'=' * 78}")
    pd.set_option("display.width", 220)
    print(summary[[
        "analysis", "n_disease", "n_control", "auroc_A", "auroc_B", "auroc_C",
        "delta_auroc", "delta_ci_low", "delta_ci_high", "perm_p", "perm_p_holm", "brier_A", "brier_B",
    ]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
