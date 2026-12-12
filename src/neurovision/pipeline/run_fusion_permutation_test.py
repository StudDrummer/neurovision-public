"""
Run the label-permutation negative control against the REAL ADNI
MRI+clinical fusion result (train_fusion_model.py --real).

Same convention as run_real_data_permutation_test.py: shuffle PATIENT-level
converted_to_ad labels, rerun the EXACT same pooled group-k-fold procedure
some number of times, and see where the real (unshuffled) result falls
relative to that null distribution. Unlike run_real_data_permutation_test.py
(one model), this checks BOTH the fusion model AND the clinical-only Cox
baseline it's compared against, in the same run and the same folds each
time (see train_fusion_model._run_real_kfold) — so the comparison stays
apples-to-apples under permutation too, not just in the real result.

Only the converted_to_ad label assignment across patients is shuffled;
time_to_event_years and every clinical covariate are left untouched. So the
null hypothesis under test is specifically "these labels carry no
information the model/baseline can use", not a scrambled dataset.

Usage:
    python -m neurovision.pipeline.run_fusion_permutation_test \
        --adnimerge /path/to/ADNIMERGE.csv --mri-dir /path/to/adni_mri_raw_dir
    python -m neurovision.pipeline.run_fusion_permutation_test ... --n_permutations 100
    python -m neurovision.pipeline.run_fusion_permutation_test ... --covariate-mode full
"""
from __future__ import annotations

import argparse

import numpy as np

from neurovision.config import RANDOM_SEED
from neurovision.pipeline.train_fusion_model import REAL_N_FOLDS, _load_real_cohort, _run_real_kfold


def _permutation_p_value(real_value: float, permuted_values: np.ndarray) -> float:
    """One-sided permutation p-value under H0 'no real signal': fraction of
    permuted runs performing >= the real run, with the standard +1/+1
    smoothing (Davison & Hinkley) so p is never reported as exactly 0 off a
    finite number of permutations — the smallest value this can ever
    report is 1/(n_permutations+1)."""
    return float((np.sum(permuted_values >= real_value) + 1) / (len(permuted_values) + 1))


def run_permutation_test(adnimerge_path: str, mri_dir: str, covariate_mode: str,
                          n_permutations: int, n_folds: int, seed: int = RANDOM_SEED) -> dict:
    clinical_df, images, labels, covariates = _load_real_cohort(
        adnimerge_path, mri_dir, covariate_mode=covariate_mode
    )
    n_patients = len(clinical_df)

    print(f"\n=== covariate_mode='{covariate_mode}': n={n_patients} patients, "
          f"{len(covariates)} covariates: {covariates} ===")

    print("\n--- Step 1: real (unshuffled) result ---")
    real = _run_real_kfold(clinical_df, images, covariates, labels, n_folds=n_folds, verbose=True)
    print(f"Real pooled fusion: AUROC={real['fusion_auroc']:.3f}  C-index={real['fusion_cindex']:.3f}")
    print(f"Real pooled Cox:    AUROC={real['cox_auroc']:.3f}  C-index={real['cox_cindex']:.3f}")

    print(f"\n--- Step 2: {n_permutations} permutations "
          f"(each is a full {n_folds}-fold retrain of BOTH fusion and Cox) ---")
    rng = np.random.default_rng(seed)
    permuted = {"fusion_auroc": [], "fusion_cindex": [], "cox_auroc": [], "cox_cindex": []}
    n_perms_with_single_class_fold = 0
    for i in range(n_permutations):
        shuffled_labels = rng.permutation(labels)
        shuffled_clinical_df = clinical_df.copy()
        shuffled_clinical_df["converted_to_ad"] = shuffled_labels
        result = _run_real_kfold(
            shuffled_clinical_df, images, covariates, shuffled_labels, n_folds=n_folds, verbose=False
        )
        for k in permuted:
            permuted[k].append(result[k])
        flagged = result["any_single_class_fold"]
        n_perms_with_single_class_fold += int(flagged)
        print(
            f"  Permutation {i}: fusion AUROC={result['fusion_auroc']:.3f} "
            f"C-index={result['fusion_cindex']:.3f} | Cox AUROC={result['cox_auroc']:.3f} "
            f"C-index={result['cox_cindex']:.3f}"
            f"{'  [had a single-class fold]' if flagged else ''}"
        )

    permuted = {k: np.array(v) for k, v in permuted.items()}

    print(f"\n--- Result (covariate_mode='{covariate_mode}', n={n_patients}) ---")
    summary = {"covariate_mode": covariate_mode, "n_patients": n_patients, "n_permutations": n_permutations}
    for metric_key, label in [
        ("fusion_cindex", "Fusion C-index"), ("fusion_auroc", "Fusion AUROC"),
        ("cox_cindex", "Cox C-index"), ("cox_auroc", "Cox AUROC"),
    ]:
        real_v = real[metric_key]
        perm_v = permuted[metric_key]
        p = _permutation_p_value(real_v, perm_v)
        percentile = float((perm_v < real_v).mean() * 100)
        flag = "  *** p <= 0.05 — SEE CAVEAT BELOW, DO NOT TRUST WITHOUT SCRUTINY AT THIS N ***" if p <= 0.05 else ""
        print(
            f"{label}: real={real_v:.3f} | permuted mean={perm_v.mean():.3f} std={perm_v.std():.3f} "
            f"range=[{perm_v.min():.3f}, {perm_v.max():.3f}] | percentile={percentile:.0f} | p={p:.3f}{flag}"
        )
        summary[f"{metric_key}_real"] = real_v
        summary[f"{metric_key}_p"] = p
        summary[f"{metric_key}_percentile"] = percentile

    print(
        f"\n{n_perms_with_single_class_fold}/{n_permutations} permutation runs had at least one "
        f"single-class test fold (expected and unavoidable at this N — pooled metrics are still "
        f"valid; see train_fusion_model.py's _run_real_kfold docstring)."
    )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Label-permutation negative control on the real ADNI MRI+clinical fusion result."
    )
    parser.add_argument("--adnimerge", required=True)
    parser.add_argument("--mri-dir", required=True)
    parser.add_argument("--n_permutations", type=int, default=50)
    parser.add_argument("--n_folds", type=int, default=REAL_N_FOLDS)
    parser.add_argument(
        "--covariate-mode", choices=["reduced", "full", "both"], default="both",
        help="'reduced'=drop the covariate(s) causing missingness (more patients), "
             "'full'=drop incomplete patients instead (more covariates), "
             "'both'=run and report side by side (default).",
    )
    args = parser.parse_args()

    modes = ["reduced", "full"] if args.covariate_mode == "both" else [args.covariate_mode]
    results = {}
    for mode in modes:
        results[mode] = run_permutation_test(
            args.adnimerge, args.mri_dir, covariate_mode=mode,
            n_permutations=args.n_permutations, n_folds=args.n_folds,
        )

    if len(results) > 1:
        print("\n\n=== SIDE-BY-SIDE SUMMARY ===")
        for mode, r in results.items():
            print(
                f"[{mode}] n={r['n_patients']}: "
                f"fusion C-index={r['fusion_cindex_real']:.3f} (p={r['fusion_cindex_p']:.3f}) | "
                f"Cox C-index={r['cox_cindex_real']:.3f} (p={r['cox_cindex_p']:.3f})"
            )

    print(
        "\n*** SAMPLE SIZE CAVEAT: n=13-17 real patients is illustrative/exploratory only, "
        "regardless of any p-value above — with this few permutations the smallest possible "
        "non-zero p-value is 1/(n_permutations+1), resolution is coarse, and any 'significant' "
        "result deserves independent replication before being trusted, not automatic acceptance. ***"
    )


if __name__ == "__main__":
    main()
