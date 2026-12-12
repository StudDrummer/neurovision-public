import numpy as np
import pandas as pd

from neurovision.pipeline.run_quantile_norms import RULES, flags_for_fold


def _cohort(n, label, rng, shift=0.0):
    age = rng.uniform(20, 70, n)
    return pd.DataFrame({"age": age, "sex": rng.integers(0, 2, n), "label": label,
                         "v": 90 - 0.2 * age + rng.normal(0, 5, n) - shift})


def test_all_rules_flag_about_five_percent_of_gaussian_controls():
    rng = np.random.default_rng(0)
    train, test = _cohort(4000, 0, rng), _cohort(4000, 0, rng)
    flags = flags_for_fold(train, test, "v", ["age", "sex"])
    for r in RULES:
        assert abs(flags[r].mean() - 0.05) < 0.015


def test_rules_ignore_patients_in_training_fold():
    rng = np.random.default_rng(1)
    train = pd.concat([_cohort(500, 0, rng), _cohort(500, 1, rng, shift=30)])
    test = _cohort(1000, 1, rng, shift=30)
    flags = flags_for_fold(train, test, "v", ["age", "sex"])
    for r in RULES:
        assert flags[r].mean() > 0.9
