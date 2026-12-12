"""Synthetic checks of the calibration measures in pipeline/run_model_reporting.py."""
import numpy as np
import pytest

from neurovision.pipeline.run_model_reporting import calibration_in_the_large, calibration_slope


def _calibrated(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, n)
    return (rng.uniform(size=n) < p).astype(int), p


def test_calibrated_probabilities_give_slope_one_intercept_zero():
    y, p = _calibrated()
    assert calibration_slope(y, p) == pytest.approx(1.0, abs=0.05)
    assert calibration_in_the_large(y, p) == pytest.approx(0.0, abs=0.05)


def test_overconfident_probabilities_give_slope_below_one():
    y, p = _calibrated()
    logit = np.log(p / (1 - p))
    over = 1 / (1 + np.exp(-2 * logit))  # predictions twice as extreme as the truth
    assert calibration_slope(y, over) == pytest.approx(0.5, abs=0.05)


def test_underestimated_risk_gives_positive_intercept():
    y, p = _calibrated()
    assert calibration_in_the_large(y, p * 0.7) > 0.2
