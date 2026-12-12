import numpy as np
import pandas as pd

from neurovision.pipeline.run_combined_model import TARGET_SPEC, fit_predict


def test_cutoff_gives_target_specificity_on_training_controls():
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({"label": rng.integers(0, 2, n), "x": rng.normal(0, 1, n)})
    df["x"] += df["label"]
    _, cut = fit_predict(df, df, ["x"])
    p, _ = fit_predict(df, df[df["label"] == 0], ["x"])
    assert abs((p <= cut).mean() - TARGET_SPEC) < 0.01
