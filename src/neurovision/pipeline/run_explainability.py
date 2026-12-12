"""
Run the full explainability chain end-to-end:
    image -> trained CNN (k-fold CV) -> out-of-fold Grad-CAM saliency
    -> region features, POOLED across the whole cohort
    -> ONE confounder-adjusted statistical association test on the pooled data
    -> bootstrap stability check on that pooled result

WHY POOLED, NOT PER-FOLD
-------------------------
An earlier version of this script ran a separate adjusted logistic
regression inside each CV test fold. With Bissig (n=28) or ROSE-1 (n=39)
split 5 ways, each fold's test set is only ~7-8 subjects — nowhere near
enough events-per-variable for a stable multi-covariate logistic fit, and
it produced exactly the failure mode you'd expect: perfect separation and
nonsense odds ratios. That was a real methodological bug, not just a code
bug, and the fix is the same either way: compute out-of-fold saliency
features for every subject (no leakage — each subject's feature comes
from the fold where they were held out), POOL them into one full-cohort
table, and run a single adjusted regression on that. Even pooled, N=28-39
with more than 1-2 confounders is still statistically fragile — keep the
adjustment set minimal until real, larger linked data is available.

Usage:
    python -m neurovision.pipeline.run_explainability
    python -m neurovision.pipeline.run_explainability --real --condition DIFF --allow-slice-mismatch
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
import torch

from neurovision.config import IMAGE_SIZE, RANDOM_SEED, get_device
from neurovision.data.preprocessing import slices_to_2d_dataset
from neurovision.data.splits import group_kfold_by_patient
from neurovision.data.synthetic import synthetic_image_cohort
from neurovision.explainability.feature_association import (
    adjusted_association_test,
    masked_region_features,
)
from neurovision.explainability.gradcam import GradCAM, saliency_weighted_region_mask
from neurovision.models.retina_cnn import train_retina_cnn


def collect_out_of_fold_features(
    images: np.ndarray,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    device: str = "cpu",
    inject_placeholder_age: bool = True,
) -> pd.DataFrame:
    """Train CV folds, and for each subject compute Grad-CAM region features
    using ONLY the model that did NOT see them during training (out-of-fold),
    so pooling across folds afterward introduces no leakage.

    Returns ONE ROW PER SLICE (not yet per patient) — call
    aggregate_to_patient_level() on the result before any statistical test.
    Slices from the same patient's same volume are highly correlated, not
    independent observations; a plain logistic regression run directly on
    slice-level rows would silently overstate significance (a real bug
    caught during actual real-data use: n=112 slice-rows from 28 patients
    is NOT 112 independent data points).

    inject_placeholder_age: only True for the synthetic demo path, where a
    fake age column is added purely so the demo has something to adjust
    for. On real data this MUST be False — a fake covariate on real
    patients isn't a placeholder, it's fabricated data, and confounder
    adjustment must wait for real covariates (see inspect_bissig_covariates.py)."""
    rows = []
    for fold_i, (train_idx, test_idx) in enumerate(group_kfold_by_patient(patient_ids, labels)):
        cnn_result = train_retina_cnn(
            images[train_idx], labels[train_idx].astype(np.float32), image_size=IMAGE_SIZE, epochs=10, device=device
        )
        cam = GradCAM(cnn_result.model, target_layer_name="conv3")
        for i in test_idx:
            img_t = torch.from_numpy(images[i]).float().unsqueeze(0).unsqueeze(0).to(device)
            saliency = cam(img_t)
            mask = saliency_weighted_region_mask(saliency, top_fraction=0.2)
            feats = masked_region_features(images[i], mask)
            feats["patient_id"] = patient_ids[i]
            feats["label"] = int(labels[i])
            feats["fold"] = fold_i
            if inject_placeholder_age:
                # Placeholder confounder so the SYNTHETIC demo has real
                # variance to adjust for — never used on real data (see
                # docstring above). Seeded by patient_id, not slice index i,
                # so it's constant WITHIN a patient (age doesn't vary
                # slice-to-slice) - an earlier version seeded by i, which
                # gave every slice of the same patient a different fake
                # age, an internally inconsistent placeholder.
                rng_i = np.random.default_rng(int(RANDOM_SEED) + hash(patient_ids[i]) % (2**31))
                feats["age"] = 70 + rng_i.normal(0, 5)
            rows.append(feats)
        cam.close()
    return pd.DataFrame(rows).dropna()


def aggregate_to_patient_level(pooled_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-slice rows to ONE ROW PER PATIENT (mean of numeric
    feature columns; label/fold/age are already constant within a patient,
    so 'first' is exact, not approximate). This is what makes the downstream
    statistical test's sample size genuinely match its independence
    assumption - see collect_out_of_fold_features's docstring for why this
    matters and the real bug it fixes."""
    feature_cols = [c for c in pooled_df.columns if c not in ("patient_id", "label", "fold", "age")]
    agg = {c: "mean" for c in feature_cols}
    agg["label"] = "first"
    if "fold" in pooled_df.columns:
        agg["fold"] = "first"
    if "age" in pooled_df.columns:
        agg["age"] = "first"
    return pooled_df.groupby("patient_id", as_index=False).agg(agg)


def bootstrap_pooled_association(pooled_df: pd.DataFrame, feature_col: str, confounders: list[str], n_boot: int = 200) -> dict:
    """Bootstrap-resample the POOLED (already out-of-fold) table and refit
    the adjusted association each time, as the stability check described in
    the Research Blueprint Part I Section 9 — now done at a sample size
    (N=whole cohort) where the regression is actually stable enough to trust."""
    rng = np.random.default_rng(RANDOM_SEED)
    ors = []
    n = len(pooled_df)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sample = pooled_df.iloc[idx]
        if sample["label"].nunique() < 2:
            continue
        try:
            result = adjusted_association_test(sample, feature_col=feature_col, confounders=confounders)
            # Exclude BOTH directions of quasi-complete separation (a
            # near-zero OR is just as much a numerical-instability signal
            # as a huge one) rather than only filtering one tail.
            if 1e-6 < result["odds_ratio"] < 1e6:
                ors.append(result["odds_ratio"])
        except np.linalg.LinAlgError:
            continue
    ors = np.array(ors)
    return {
        "n_valid_bootstraps": int(len(ors)),
        "median_or": float(np.median(ors)) if len(ors) else float("nan"),
        "or_ci_low": float(np.quantile(ors, 0.025)) if len(ors) else float("nan"),
        "or_ci_high": float(np.quantile(ors, 0.975)) if len(ors) else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser(description="Run the explainability chain: CNN -> Grad-CAM -> region features -> adjusted association.")
    parser.add_argument("--real", action="store_true", help="Use real Bissig data instead of synthetic")
    parser.add_argument("--condition", choices=["LIGHT", "DARK", "DIFF"], default="DIFF", help="Real Bissig only")
    parser.add_argument("--variant", choices=["raw", "flat", "flat_normed"], default="flat_normed", help="Real Bissig only")
    parser.add_argument("--allow-slice-mismatch", action="store_true", help="DIFF only, real Bissig only")
    parser.add_argument("--device", default=None, help="Force 'cpu' or 'cuda'. Default: auto-detect.")
    args = parser.parse_args()
    device = get_device(args.device)
    print(f"[run_explainability] Using device: {device}", file=sys.stderr)

    if args.real:
        from neurovision.data.oct_reader import build_real_bissig_cohort

        print(f"[run_explainability] Loading REAL Bissig data (condition={args.condition}, variant={args.variant})")
        images, labels, manifest = build_real_bissig_cohort(
            condition=args.condition, variant=args.variant, image_size=IMAGE_SIZE,
            strict_slice_match=not args.allow_slice_mismatch,
        )
        patient_ids_raw = manifest["patient_id"].values
        images, labels, patient_ids = slices_to_2d_dataset(images, labels, list(patient_ids_raw))
        inject_placeholder_age = False
    else:
        print(
            "[run_explainability] Using SYNTHETIC OCTA-shaped images. Do not report "
            "these region associations as biological findings.",
            file=sys.stderr,
        )
        images, labels, manifest = synthetic_image_cohort(n_ad=26, n_hc=13, modality="octa", image_size=IMAGE_SIZE)
        patient_ids = manifest["patient_id"].values
        inject_placeholder_age = True

    pooled_df_slices = collect_out_of_fold_features(
        images, labels, patient_ids, device=device, inject_placeholder_age=inject_placeholder_age
    )
    pooled_df = aggregate_to_patient_level(pooled_df_slices)
    print(
        f"Pooled out-of-fold feature table: {len(pooled_df_slices)} slices from {len(pooled_df)} patients "
        f"(all folds, no leakage) — aggregated to ONE ROW PER PATIENT before any statistical test, since "
        f"slices from the same patient's volume are correlated, not independent observations."
    )

    if inject_placeholder_age:
        main_result = adjusted_association_test(pooled_df, feature_col="region_mean_intensity", confounders=["age"])
        print(
            f"\nPooled adjusted association (OR per 1-SD increase): OR={main_result['odds_ratio']:.2f} "
            f"(95% CI {main_result['ci_low']:.2f}-{main_result['ci_high']:.2f}), "
            f"p={main_result['p_value']:.3f}, n={main_result['n']}"
        )
        stability = bootstrap_pooled_association(pooled_df, feature_col="region_mean_intensity", confounders=["age"])
    else:
        print(
            "\n*** UNADJUSTED result — real covariates (age, diabetes, hypertension) are not yet "
            "wired in for real Bissig data. Run `python -m neurovision.pipeline.inspect_bissig_covariates` "
            "first to find out what's available, then adjust this script before treating this as the "
            "SAP-compliant confounder-adjusted result the blueprint requires. This is exploratory only. ***\n"
        )
        main_result = adjusted_association_test(pooled_df, feature_col="region_mean_intensity", confounders=[])
        print(
            f"Pooled UNADJUSTED association (OR per 1-SD increase): OR={main_result['odds_ratio']:.2f} "
            f"(95% CI {main_result['ci_low']:.2f}-{main_result['ci_high']:.2f}), "
            f"p={main_result['p_value']:.3f}, n={main_result['n']}"
        )
        stability = bootstrap_pooled_association(pooled_df, feature_col="region_mean_intensity", confounders=[])

    print(
        f"Bootstrap stability ({stability['n_valid_bootstraps']} valid resamples, OR per 1-SD): "
        f"median OR={stability['median_or']:.2f}, "
        f"95% CI [{stability['or_ci_low']:.2f}, {stability['or_ci_high']:.2f}]"
    )
    if inject_placeholder_age:
        print(
            "\nNOTE: N=39 with even one adjustment covariate is still a small-sample "
            "regime — treat this as a demonstration of a statistically sound pipeline, "
            "not a claim about real retinal biology (see SAP for the real event-count "
            "requirements before this becomes a reportable result)."
        )


if __name__ == "__main__":
    main()
