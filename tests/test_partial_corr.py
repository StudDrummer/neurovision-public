import numpy as np
import pandas as pd
from scipy import stats

from neurovision.stats.partial_corr import partial_spearman


def test_no_covariates_matches_spearman():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=80)})
    df["y"] = df["x"] + rng.normal(size=80)
    r = partial_spearman(df, "x", "y", [])
    rho, p = stats.spearmanr(df["x"], df["y"])
    assert abs(r["rho"] - rho) < 1e-9 and abs(r["p"] - p) < 1e-6 and r["n"] == 80


def test_shared_cause_is_removed():
    rng = np.random.default_rng(1)
    age = rng.normal(size=400)
    df = pd.DataFrame({"age": age, "x": age + 0.3 * rng.normal(size=400), "y": age + 0.3 * rng.normal(size=400)})
    assert partial_spearman(df, "x", "y", [])["rho"] > 0.8
    assert abs(partial_spearman(df, "x", "y", ["age"])["rho"]) < 0.15


def test_drops_missing_rows():
    df = pd.DataFrame({"x": [1, 2, 3, 4, np.nan, 6], "y": [2, 1, 4, 3, 5, np.nan], "c": [0, 1, 0, 1, 0, 1]})
    assert partial_spearman(df, "x", "y", ["c"])["n"] == 4
