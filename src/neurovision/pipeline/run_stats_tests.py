"""
Run the primary hypothesis test end-to-end: is clinical+retina significantly
better than clinical-only? (Statistical Analysis Plan, primary comparison.)

This uses synthetic linked data (same caveat as train_fusion_model.py) so
the exact statistical machinery — DeLong test, bootstrap CI, Cox LRT — is
proven correct and ready before real data arrives.

Usage:
    python -m neurovision.pipeline.run_stats_tests
"""
from __future__ import annotations

import sys

import numpy as np

from neurovision.config import CLINICAL_COVARIATES
from neurovision.data.splits import train_test_split_by_patient
from neurovision.data.synthetic import synthetic_linked_multimodal_cohort
from neurovision.evaluation.metrics import auroc
from neurovision.models.clinical_baseline import fit_logistic_baseline
from neurovision.stats.bootstrap import bootstrap_metric_difference
from neurovision.stats.delong import delong_roc_test
from neurovision.stats.survival_tests import nested_cox_likelihood_ratio_test


def main():
    print(
        "[run_stats_tests] Using SYNTHETIC linked data. Statistical MACHINERY is real "
        "and tested; the RESULT below is not.",
        file=sys.stderr,
    )
    clinical_df, images = synthetic_linked_multimodal_cohort(n_patients=300, image_size=32)
    clinical_df = clinical_df.reset_index(drop=True)

    # Stand-in "retinal feature" so the LRT/DeLong machinery has a second,
    # nested covariate set to compare against clinical-only — swap this
    # for a real Model 2/3-derived feature once linked data exists.
    clinical_df["retinal_feature_stub"] = images.mean(axis=(1, 2))

    train_idx, test_idx = train_test_split_by_patient(
        patient_ids=clinical_df["patient_id"].values, labels=clinical_df["converted_to_ad"].values
    )
    train_df, test_df = clinical_df.iloc[train_idx], clinical_df.iloc[test_idx]

    clinical_only = fit_logistic_baseline(train_df, covariates=CLINICAL_COVARIATES)
    clinical_plus_retina = fit_logistic_baseline(
        train_df, covariates=CLINICAL_COVARIATES + ["retinal_feature_stub"]
    )

    scores_clinical = clinical_only.predict_risk(test_df)
    scores_fused = clinical_plus_retina.predict_risk(test_df)
    labels_test = test_df["converted_to_ad"].values

    print("\n--- Primary hypothesis test: clinical-only vs. clinical+retina ---")
    print(f"AUROC clinical-only:   {auroc(labels_test, scores_clinical):.3f}")
    print(f"AUROC clinical+retina: {auroc(labels_test, scores_fused):.3f}")

    delong_result = delong_roc_test(labels_test, scores_fused, scores_clinical)
    print(f"\nDeLong test: AUC diff = {delong_result['auc_diff']:+.3f}, "
          f"z = {delong_result['z']:.2f}, p = {delong_result['p_value']:.4f}")

    boot_result = bootstrap_metric_difference(auroc, labels_test, scores_fused, scores_clinical)
    print(f"Bootstrap 95% CI on AUC diff: [{boot_result['ci_low']:+.3f}, {boot_result['ci_high']:+.3f}] "
          f"(excludes zero: {boot_result['excludes_zero']})")

    lrt_result = nested_cox_likelihood_ratio_test(
        train_df,
        reduced_covariates=CLINICAL_COVARIATES,
        full_covariates=CLINICAL_COVARIATES + ["retinal_feature_stub"],
    )
    print(f"\nCox LRT: reduced C-index={lrt_result['reduced_concordance']:.3f}, "
          f"full C-index={lrt_result['full_concordance']:.3f}, "
          f"LR stat={lrt_result['lr_statistic']:.2f} (df={lrt_result['df_diff']}), "
          f"p={lrt_result['p_value']:.4f}")


if __name__ == "__main__":
    main()
