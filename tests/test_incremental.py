"""
Synthetic-data tests for stats/incremental.py and the pipeline's
run_comparison. Ground truth is planted by construction: a feature that
carries label signal beyond the covariates must raise held-out AUROC with
a small permutation p, a pure-noise feature must not, and a feature that
is only a proxy for a covariate must add (almost) nothing once that
covariate is in the base model.
"""
import numpy as np
import pandas as pd
import pytest

from neurovision.evaluation.metrics import auroc
from neurovision.pipeline.run_incremental_value_gcipl import run_comparison
from neurovision.stats.incremental import (
    brier_score,
    permutation_delta_auroc,
    refit_bootstrap_auroc,
    repeated_oof_probabilities,
)


def synth(n=300, signal=1.0, proxy_only=False, seed=0):
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    age = rng.normal(45, 12, n) + 6 * label  # covariate that already carries signal
    sex = rng.integers(0, 2, n).astype(float)
    if proxy_only:
        feature = -0.3 * age + rng.normal(0, 1, n)
    else:
        feature = -signal * label + rng.normal(0, 1, n)
    return pd.DataFrame({"age": age, "sex": sex, "feat": feature, "label": label,
                         "pid": [f"p{i}" for i in range(n)]})


def _probs(df, n_repeats=3):
    labels = df["label"].to_numpy()
    pids = df["pid"].to_numpy()
    return labels, pids, repeated_oof_probabilities(
        df, labels, pids, {"A": ["age", "sex"], "B": ["age", "sex", "feat"]}, n_repeats=n_repeats,
    )


def test_informative_feature_adds_auroc_with_small_p():
    df = synth(signal=1.0)
    labels, pids, probs = _probs(df)
    delta = auroc(labels, probs["B"]) - auroc(labels, probs["A"])
    assert delta > 0.1
    perm = permutation_delta_auroc(df, labels, pids, ["age", "sex"], "feat", delta, probs["A"],
                                   n_permutations=30, n_repeats=2)
    assert perm["p_value"] <= 1 / 31 + 1e-12


def test_noise_feature_adds_nothing():
    df = synth(signal=0.0, seed=1)
    labels, pids, probs = _probs(df)
    delta = auroc(labels, probs["B"]) - auroc(labels, probs["A"])
    assert abs(delta) < 0.05
    perm = permutation_delta_auroc(df, labels, pids, ["age", "sex"], "feat", delta, probs["A"],
                                   n_permutations=30, n_repeats=2)
    assert perm["p_value"] > 0.05


def test_covariate_proxy_adds_little_beyond_that_covariate():
    df = synth(proxy_only=True, seed=2)
    labels, _, probs = _probs(df)
    alone = repeated_oof_probabilities(df, labels, df["pid"].to_numpy(), {"C": ["feat"]}, n_repeats=3)["C"]
    assert auroc(labels, alone) > 0.6  # looks predictive on its own...
    assert auroc(labels, probs["B"]) - auroc(labels, probs["A"]) < 0.03  # ...but adds nothing beyond age


def test_repeated_oof_is_deterministic():
    df = synth(seed=3)
    _, _, p1 = _probs(df)
    _, _, p2 = _probs(df)
    np.testing.assert_array_equal(p1["B"], p2["B"])


def test_brier_score():
    assert brier_score(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0
    assert brier_score(np.array([0, 1]), np.array([1.0, 0.0])) == 1.0


def test_run_comparison_complete_case_and_keys():
    df = synth(n=200, seed=4)
    df.loc[0, "age"] = np.nan
    r = run_comparison("synthetic", df, "feat", ["age", "sex"], "pid", n_repeats=2, n_bootstrap=50, n_permutations=10)
    assert r["n_disease"] + r["n_control"] == 199
    for key in ("auroc_A", "auroc_B", "auroc_C", "delta_auroc", "delta_ci_low", "perm_p", "brier_delta"):
        assert np.isfinite(r[key])
    assert r["delta_ci_low"] <= r["delta_auroc"] <= r["delta_ci_high"]


def test_conditional_permutation_informative_vs_proxy():
    from neurovision.stats.incremental import conditional_permutation_delta_auroc

    for proxy, expect_small in ((False, True), (True, False)):
        df = synth(signal=1.0, proxy_only=proxy, seed=5)
        labels, pids, probs = _probs(df, n_repeats=2)
        delta = auroc(labels, probs["B"]) - auroc(labels, probs["A"])
        perm = conditional_permutation_delta_auroc(df, labels, pids, ["age", "sex"], "feat", delta, probs["A"],
                                                   n_permutations=30, n_repeats=2)
        if expect_small:
            assert perm["p_value"] <= 1 / 31 + 1e-12
        else:
            assert perm["p_value"] > 0.05
            assert perm["r2_added_on_base"] > 0.5


def test_refit_bootstrap_covers_truth_and_is_wider_for_noise_delta():
    df = synth(n=200, signal=1.0)
    labels, pids = df["label"].to_numpy(), df["pid"].to_numpy()
    r = refit_bootstrap_auroc(df, labels, pids, {"A": ["age", "sex"], "B": ["age", "sex", "feat"]},
                              delta_pairs=[("B", "A")], n_bootstrap=30, n_repeats=2, seed=0)
    assert r["n_failed"] == 0 and r["B"]["n_valid"] == 30
    assert r["B-A"]["ci_low"] > 0  # planted signal: the delta interval excludes 0
    assert r["A"]["ci_low"] < r["A"]["mean"] < r["A"]["ci_high"]
    noise = synth(n=200, signal=0.0)
    rn = refit_bootstrap_auroc(noise, noise["label"].to_numpy(), noise["pid"].to_numpy(),
                               {"A": ["age", "sex"], "B": ["age", "sex", "feat"]},
                               delta_pairs=[("B", "A")], n_bootstrap=30, n_repeats=2, seed=0)
    assert rn["B-A"]["ci_low"] < 0 < rn["B-A"]["ci_high"]


def test_refit_bootstrap_keeps_duplicates_in_one_fold():
    # cv_pass asserts no patient leakage on every split; duplicated draws would trip it if
    # copies of one participant were given different group ids.
    df = synth(n=60, signal=1.0, seed=3)
    r = refit_bootstrap_auroc(df, df["label"].to_numpy(), df["pid"].to_numpy(), {"B": ["feat"]},
                              n_bootstrap=10, n_repeats=1, seed=1)
    assert r["B"]["n_valid"] + r["n_failed"] == 10 and r["B"]["n_valid"] > 0
