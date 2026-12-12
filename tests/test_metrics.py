import numpy as np

from neurovision.evaluation.metrics import calibration_table


def test_calibration_table_returns_expected_columns():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    predicted = rng.uniform(0, 1, 200)
    table = calibration_table(labels, predicted, n_bins=5)
    assert set(["bin", "mean_predicted", "observed_rate", "n"]).issubset(table.columns)
    assert table["n"].sum() == 200


def test_calibration_table_well_calibrated_predictions_track_observed_rate():
    """If predicted probability truly matches the data-generating process,
    mean_predicted and observed_rate per bin should track each other
    reasonably closely - the whole point of a calibration table."""
    rng = np.random.default_rng(0)
    n = 2000
    predicted = rng.uniform(0, 1, n)
    labels = (rng.uniform(0, 1, n) < predicted).astype(int)  # well-calibrated by construction

    table = calibration_table(labels, predicted, n_bins=5)
    max_gap = (table["mean_predicted"] - table["observed_rate"]).abs().max()
    assert max_gap < 0.15  # loose tolerance - this is a statistical check, not exact equality


def test_calibration_table_handles_degenerate_duplicate_predictions():
    """Many tied predicted values can break pd.qcut (duplicate bin edges) -
    the function must fall back gracefully (pd.cut), not crash."""
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    predicted = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])  # all identical
    table = calibration_table(labels, predicted, n_bins=5)
    assert table["n"].sum() == 8
