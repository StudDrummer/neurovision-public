import numpy as np

from neurovision.evaluation.metrics import auroc
from neurovision.stats.bootstrap import bootstrap_ci, bootstrap_metric_difference
from neurovision.stats.delong import delong_roc_test
from neurovision.stats.negative_controls import label_permutation_test
from neurovision.stats.survival_tests import concordance_index_delta, logrank_between_groups
from neurovision.data.synthetic import synthetic_clinical_cohort


def _rng_scores(n, seed, informativeness):
    """Generate scores correlated with a random binary label by `informativeness`."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    noise = rng.normal(0, 1, n)
    scores = informativeness * labels + (1 - informativeness) * noise
    return labels, scores


def test_delong_detects_no_difference_for_identical_scores():
    labels, scores = _rng_scores(200, seed=1, informativeness=0.7)
    result = delong_roc_test(labels, scores, scores)
    assert abs(result["auc_diff"]) < 1e-9
    assert result["p_value"] > 0.9


def test_delong_detects_real_difference():
    labels, scores_good = _rng_scores(300, seed=1, informativeness=0.9)
    _, scores_bad = _rng_scores(300, seed=1, informativeness=0.1)
    result = delong_roc_test(labels, scores_good, scores_bad)
    assert result["auc_diff"] > 0
    assert result["p_value"] < 0.05


def test_bootstrap_ci_contains_point_estimate():
    labels, scores = _rng_scores(200, seed=2, informativeness=0.6)
    result = bootstrap_ci(auroc, labels, scores, n_bootstrap=200)
    assert result["ci_low"] <= result["point_estimate"] <= result["ci_high"]


def test_bootstrap_metric_difference_excludes_zero_for_clear_difference():
    labels, scores_good = _rng_scores(300, seed=3, informativeness=0.9)
    _, scores_bad = _rng_scores(300, seed=3, informativeness=0.05)
    result = bootstrap_metric_difference(auroc, labels, scores_good, scores_bad, n_bootstrap=300)
    assert result["excludes_zero"] is True
    assert result["point_diff"] > 0


def test_label_permutation_collapses_to_chance():
    """A correctly-implemented fit/predict pair should NOT be able to
    'predict' shuffled labels — this is the leakage canary."""
    df = synthetic_clinical_cohort(n_patients=200, seed=1).reset_index(drop=True)
    train_df, test_df = df.iloc[:150], df.iloc[150:]

    from neurovision.models.clinical_baseline import fit_logistic_baseline

    def fit_fn(d):
        return fit_logistic_baseline(d)

    def predict_fn(model, d):
        return model.predict_risk(d)

    result = label_permutation_test(
        fit_fn, predict_fn, train_df, test_df, outcome_col="converted_to_ad", n_permutations=10
    )
    assert result["collapsed_to_chance"] is True


def test_logrank_between_groups_runs():
    df = synthetic_clinical_cohort(n_patients=200, seed=1)
    df["risk_group"] = (df["apoe4_alleles"] >= 1).map({True: "high", False: "low"})
    result = logrank_between_groups(df, group_col="risk_group")
    assert "p_value" in result


def test_concordance_index_delta_runs():
    df = synthetic_clinical_cohort(n_patients=100, seed=1)
    result = concordance_index_delta(
        df["time_to_event_years"], df["converted_to_ad"], df["age"], df["mmse"]
    )
    assert 0 <= result["c_index_a"] <= 1
    assert 0 <= result["c_index_b"] <= 1
