import pandas as pd

from neurovision.config import CLINICAL_COVARIATES
from neurovision.data.synthetic import synthetic_clinical_cohort
from neurovision.models.clinical_baseline import fit_logistic_baseline
from neurovision.pipeline.run_leakage_audit import audit_manifest
from neurovision.stats.negative_controls import confounder_stripped_refit
from neurovision.stats.survival_tests import nested_cox_likelihood_ratio_test


def test_confounder_stripped_refit_runs_and_reports_drop():
    df = synthetic_clinical_cohort(n_patients=400, seed=1).reset_index(drop=True)
    train_df, test_df = df.iloc[:300], df.iloc[300:]

    def fit_fn(d, covariates):
        return fit_logistic_baseline(d, covariates=covariates)

    def predict_fn(model, d):
        return model.predict_risk(d)

    result = confounder_stripped_refit(
        fit_fn, predict_fn, train_df, test_df,
        full_covariates=CLINICAL_COVARIATES,
        confounders_to_strip=["diabetes", "hypertension"],
        outcome_col="converted_to_ad",
    )
    assert "auc_drop" in result
    assert result["stripped_covariates_removed"] == ["diabetes", "hypertension"]


def test_nested_cox_lrt_detects_informative_addition():
    df = synthetic_clinical_cohort(n_patients=400, seed=1)
    result = nested_cox_likelihood_ratio_test(
        df,
        reduced_covariates=["sex", "education_years"],
        full_covariates=["sex", "education_years", "age", "apoe4_alleles"],
    )
    # age + APOE4 are the dominant simulated risk drivers, so adding them
    # should produce a large, clearly significant LRT.
    assert result["lr_statistic"] > 0
    assert result["p_value"] < 0.01
    assert result["full_concordance"] >= result["reduced_concordance"]


def test_audit_manifest_flags_duplicates():
    manifest = pd.DataFrame(
        {
            "patient_id": ["P1", "P2", "P2", "P3"],
            "group": ["AD", "HC", "HC", "AD"],
            "label": [1, 0, 0, 1],
        }
    )
    report = audit_manifest(manifest)
    assert "P2" in report["duplicate_patient_ids"]
    assert report["passed"] is False


def test_audit_manifest_passes_clean_manifest():
    manifest = pd.DataFrame(
        {
            "patient_id": ["P1", "P2", "P3", "P4"],
            "group": ["AD", "HC", "HC", "AD"],
            "label": [1, 0, 0, 1],
        }
    )
    report = audit_manifest(manifest)
    assert report["passed"] is True
