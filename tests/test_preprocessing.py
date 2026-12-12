import numpy as np
import pandas as pd
import pytest

from neurovision.data.preprocessing import (
    apply_clinical_scaler,
    fit_clinical_scaler,
    normalize_volume,
    pad_to_square_and_resize,
    select_central_bscans,
)


def test_normalize_volume_output_is_bounded_zero_to_one():
    rng = np.random.default_rng(0)
    volume = rng.normal(500, 50, (5, 10, 10)).astype(np.float32)
    normalized = normalize_volume(volume)
    assert normalized.min() >= 0.0
    assert normalized.max() <= 1.0
    assert np.isclose(normalized.min(), 0.0, atol=1e-6)
    assert np.isclose(normalized.max(), 1.0, atol=1e-6)


def test_normalize_volume_handles_constant_input_without_nan():
    """A constant volume (max == min) must not produce NaN/inf via
    division by zero - this is a real edge case (e.g. an all-zero slice)."""
    volume = np.full((3, 4, 4), 42.0, dtype=np.float32)
    normalized = normalize_volume(volume)
    assert np.isfinite(normalized).all()


def test_fit_and_apply_clinical_scaler_roundtrip():
    train_df = pd.DataFrame({"age": [60.0, 70.0, 80.0], "mmse": [28.0, 25.0, 20.0]})
    scaler = fit_clinical_scaler(train_df, columns=["age", "mmse"])
    scaled = apply_clinical_scaler(train_df, columns=["age", "mmse"], scaler=scaler)

    assert scaled.shape == (3, 2)
    # Standardized training data should have ~zero mean per column.
    assert np.allclose(scaled.mean(axis=0), 0.0, atol=1e-6)


def test_clinical_scaler_fit_on_train_only_applied_to_test():
    """The scaler must be FIT on train data only, then just APPLIED
    (not refit) to test data - this is what prevents test-set leakage
    into the scaling parameters."""
    train_df = pd.DataFrame({"age": [60.0, 70.0, 80.0]})
    test_df = pd.DataFrame({"age": [1000.0]})  # wildly out-of-distribution

    scaler = fit_clinical_scaler(train_df, columns=["age"])
    scaled_test = apply_clinical_scaler(test_df, columns=["age"], scaler=scaler)

    # Since the scaler's mean/std come from train_df (mean=70, not 1000),
    # the extreme test value should produce a large but FINITE z-score,
    # not something reflecting its own (single-point, undefined) statistics.
    assert np.isfinite(scaled_test).all()
    assert scaled_test[0, 0] > 10  # far from train distribution, as expected


def test_select_central_bscans_picks_symmetric_window():
    volume = np.arange(49)[:, None, None] * np.ones((1, 2, 2))  # (49, 2, 2), value = bscan index
    central = select_central_bscans(volume, 11)
    assert central.shape == (11, 2, 2)
    # center index 49 // 2 = 24, window [19:30) -> indices 19..29 inclusive
    assert [int(s[0, 0]) for s in central] == list(range(19, 30))


def test_select_central_bscans_rejects_even_n_central():
    volume = np.zeros((49, 2, 2))
    with pytest.raises(ValueError, match="odd"):
        select_central_bscans(volume, 10)


def test_select_central_bscans_rejects_n_central_larger_than_n_bscans():
    volume = np.zeros((5, 2, 2))
    with pytest.raises(ValueError, match="exceeds"):
        select_central_bscans(volume, 11)


def test_pad_to_square_and_resize_output_shape_and_range():
    rng = np.random.default_rng(0)
    image = rng.random((496, 1024)).astype(np.float32)  # real MS-OCT B-scan shape
    resized = pad_to_square_and_resize(image, target_size=224)
    assert resized.shape == (224, 224)
    assert resized.min() >= 0.0
    assert resized.max() <= 1.0


def test_pad_to_square_and_resize_preserves_aspect_ratio_not_stretch():
    """A single bright square placed in the center of a rectangular image
    should remain roughly square after pad-then-resize (unlike a direct
    stretch-to-square resize, which would distort it into a rectangle)."""
    image = np.zeros((496, 1024), dtype=np.float32)
    image[198:298, 462:562] = 1.0  # a 100x100 bright square, centered

    resized = pad_to_square_and_resize(image, target_size=224)
    bright = resized > 0.5
    ys, xs = np.where(bright)
    height = ys.max() - ys.min() + 1
    width = xs.max() - xs.min() + 1
    assert abs(height - width) <= 2  # stays ~square; a stretch resize would roughly double the width


def test_pad_to_square_and_resize_pads_with_zeros_not_edge_content():
    """The padded margin must be zero-valued, not a resize artifact of
    real image content — a constant mid-gray image should still show
    darker (zero-padded) margins top/bottom after padding to a square,
    since height (496) < width (1024)."""
    image = np.full((496, 1024), 0.8, dtype=np.float32)
    resized = pad_to_square_and_resize(image, target_size=224)
    assert resized[0, 112] < 0.1  # top margin: zero-padded
    assert resized[223, 112] < 0.1  # bottom margin: zero-padded
    assert resized[112, 112] > 0.7  # center: real content, ~unchanged
