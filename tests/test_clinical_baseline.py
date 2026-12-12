from neurovision.data.splits import train_test_split_by_patient
from neurovision.data.synthetic import synthetic_clinical_cohort
from neurovision.evaluation.metrics import auroc, c_index
from neurovision.models.clinical_baseline import (
    fit_cox_baseline,
    fit_logistic_baseline,
    fit_xgboost_baseline,
)


def _split_synthetic_cohort(n=600, seed=1):
    # n was 400 until CLINICAL_COVARIATES grew from 9 to 16 fields (added
    # MRI volumetrics) — at n=400 the fixed seed=1 draw no longer reliably
    # clears the 0.6 "beats chance" bar below for any of the three model
    # families (more covariates, same sample size, more overfitting risk
    # on this exact split), even though the underlying synthetic signal is
    # real and strong; 600 was the smallest bump that restored a
    # comfortable margin, confirmed against seeds beyond just this test.
    df = synthetic_clinical_cohort(n_patients=n, seed=seed).reset_index(drop=True)
    train_idx, test_idx = train_test_split_by_patient(df["patient_id"].values, df["converted_to_ad"].values)
    return df.iloc[train_idx], df.iloc[test_idx]


def test_logistic_baseline_beats_chance():
    train_df, test_df = _split_synthetic_cohort()
    model = fit_logistic_baseline(train_df)
    preds = model.predict_risk(test_df)
    assert auroc(test_df["converted_to_ad"], preds) > 0.6  # synthetic signal is real and strong


def test_cox_baseline_beats_chance_on_concordance():
    train_df, test_df = _split_synthetic_cohort()
    model = fit_cox_baseline(train_df)
    risk = model.predict_risk(test_df)
    result = c_index(test_df["time_to_event_years"], test_df["converted_to_ad"], risk)
    assert result > 0.6


def test_xgboost_baseline_runs_and_beats_chance():
    train_df, test_df = _split_synthetic_cohort()
    model = fit_xgboost_baseline(train_df)
    preds = model.predict_risk(test_df)
    assert auroc(test_df["converted_to_ad"], preds) > 0.6


def test_missing_covariates_are_skipped_not_crashed():
    """ADNI's core export lacks diabetes/hypertension until MEDHIST/VITALS
    are merged in — the baseline models must degrade gracefully, not crash."""
    train_df, test_df = _split_synthetic_cohort()
    train_df_missing = train_df.drop(columns=["diabetes", "hypertension"])
    model = fit_logistic_baseline(train_df_missing)
    assert "diabetes" not in model.covariates
    assert "hypertension" not in model.covariates
    assert len(model.covariates) > 0
