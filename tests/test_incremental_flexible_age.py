import numpy as np
import pandas as pd

from neurovision.pipeline.run_incremental_flexible_age import add_age_spline, rcs_basis


def test_rcs_is_linear_beyond_last_knot_and_zero_below_first():
    knots = np.array([20.0, 35.0, 50.0, 65.0])
    x = np.array([10.0, 15.0, 70.0, 80.0, 90.0])
    b = rcs_basis(x, knots)
    assert b.shape == (5, 2)
    assert np.allclose(b[:2], 0.0)
    # restricted: second differences vanish beyond the last knot (linear tail)
    assert np.allclose(np.diff(b[2:], n=2, axis=0), 0.0, atol=1e-9)


def test_add_age_spline_is_label_blind():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"age": rng.uniform(18, 70, 200), "label": rng.integers(0, 2, 200)})
    a, names = add_age_spline(df, "age")
    b, _ = add_age_spline(df.assign(label=1 - df["label"]), "age")
    assert names == ["age", "age_rcs1", "age_rcs2"]
    assert np.allclose(a[names].to_numpy(), b[names].to_numpy())
