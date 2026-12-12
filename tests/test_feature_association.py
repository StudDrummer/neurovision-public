import numpy as np
import pandas as pd
import pytest

from neurovision.explainability.feature_association import (
    adjusted_association_test,
    masked_region_features,
    stability_across_folds,
)


def _make_df(n=200, seed=1):
    rng = np.random.default_rng(seed)
    age = rng.normal(70, 8, n)
    feature = rng.normal(0.5, 0.05, n)
    # feature genuinely predictive, on a tiny natural scale (like a pixel intensity)
    logit = 3.0 * (feature - 0.5) / 0.05 + 0.02 * (age - 70) + rng.normal(0, 1, n)
    label = (logit > np.median(logit)).astype(int)
    return pd.DataFrame({"region_mean_intensity": feature, "age": age, "label": label})


def test_adjusted_association_test_returns_expected_keys():
    df = _make_df()
    result = adjusted_association_test(df, feature_col="region_mean_intensity", confounders=["age"])
    assert set(["feature", "odds_ratio", "ci_low", "ci_high", "p_value", "n", "confounders_adjusted"]).issubset(
        result
    )
    assert result["n"] == len(df)


def test_adjusted_association_test_distinguishes_explicit_empty_from_none():
    """Regression test: confounders=[] (explicitly none) must NOT be treated
    the same as confounders=None (auto-detect from CONFOUNDERS) - Python's
    `x or default` pattern makes [] falsy, which silently collapsed these
    two distinct meanings together in an earlier version of this function."""
    df = _make_df()  # has an 'age' column, which IS in the default CONFOUNDERS list

    explicit_none = adjusted_association_test(df, feature_col="region_mean_intensity", confounders=[])
    assert explicit_none["confounders_adjusted"] == []  # must NOT silently pick up 'age'

    auto_detect = adjusted_association_test(df, feature_col="region_mean_intensity", confounders=None)
    assert "age" in auto_detect["confounders_adjusted"]  # auto-detect SHOULD pick up 'age'

    explicit_with_age = adjusted_association_test(df, feature_col="region_mean_intensity", confounders=["age"])
    assert explicit_with_age["confounders_adjusted"] == ["age"]


def test_standardization_prevents_absurd_odds_ratios_for_tiny_scale_features():
    """A feature with a natural range of ~0.05 (like pixel intensity) must
    not produce an astronomically large/small OR just because it's
    unstandardized — this was a real bug caught in this exact module."""
    df = _make_df()
    result = adjusted_association_test(df, feature_col="region_mean_intensity", confounders=["age"], standardize=True)
    assert 1e-3 < result["odds_ratio"] < 1e3
    assert result["odds_ratio_per_sd"] is True


def test_adjusted_association_test_drops_zero_variance_confounder_instead_of_crashing():
    """Regression test: a confounder with zero variance in this cohort
    (e.g. a comorbidity with zero real cases, confirmed for the
    schizophrenia-OCT dataset's t1d column) must not crash with
    statsmodels' LinAlgError: Singular matrix -- it should be dropped
    from the fitted design matrix and reported, not silently fitted
    (impossible) or left to blow up."""
    df = _make_df()
    df["constant_confounder"] = 0  # zero variance by construction

    result = adjusted_association_test(
        df, feature_col="region_mean_intensity", confounders=["age", "constant_confounder"],
    )
    assert result["dropped_constant_confounders"] == ["constant_confounder"]
    assert result["confounders_adjusted"] == ["age", "constant_confounder"]  # requested list unchanged
    assert np.isfinite(result["odds_ratio"])


def test_adjusted_association_test_raises_if_feature_itself_is_constant():
    df = _make_df()
    df["region_mean_intensity"] = 0.5  # zero variance by construction
    with pytest.raises(ValueError, match="zero variance"):
        adjusted_association_test(df, feature_col="region_mean_intensity", confounders=["age"])


def test_adjusted_association_test_raises_on_single_class_outcome():
    df = _make_df()
    df["label"] = 1  # force a single class
    with pytest.raises(ValueError):
        adjusted_association_test(df, feature_col="region_mean_intensity", confounders=["age"])


def test_masked_region_features_handles_empty_mask():
    image = np.random.default_rng(0).random((32, 32)).astype(np.float32)
    empty_mask = np.zeros((32, 32), dtype=bool)
    feats = masked_region_features(image, empty_mask)
    assert np.isnan(feats["region_mean_intensity"])


def test_stability_across_folds_flags_unstable_when_ors_swing_widely():
    stable = stability_across_folds([1.1, 1.2, 0.95, 1.05])
    unstable = stability_across_folds([0.1, 5.0, 0.2, 8.0])
    assert stable["stable"] is True
    assert unstable["stable"] is False
