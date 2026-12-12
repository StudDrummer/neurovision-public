"""Tests for stats/hardening.py: minimum-detectable-effect maths, p-value
adjustment, and seeded patient-grouped repeated CV."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu, norm

from neurovision.stats.hardening import (
    adjust_pvalues,
    cv_pass,
    cv_pass_pca_logreg,
    min_detectable_auroc,
    min_detectable_correlation,
    repeated_cv_summary,
    repeated_pca_logreg_cv_summary,
    seeded_group_splits,
)


def test_min_detectable_correlation_known_value():
    # Fisher z: tanh((1.96 + 0.8416) / sqrt(n-3)); n=28 -> ~0.508
    assert min_detectable_correlation(28) == pytest.approx(0.508, abs=0.002)
    assert min_detectable_correlation(100) < min_detectable_correlation(30)
    assert np.isnan(min_detectable_correlation(3))


def test_min_detectable_auroc_monotone_and_bounded():
    a = min_detectable_auroc(21, 14)
    assert 0.5 < a < 1
    assert min_detectable_auroc(100, 100) < a < min_detectable_auroc(10, 5)
    assert np.isnan(min_detectable_auroc(1, 10))


def test_min_detectable_auroc_matches_simulated_power():
    n1, n0 = 21, 14
    d = np.sqrt(2) * norm.ppf(min_detectable_auroc(n1, n0))  # binormal shift giving that AUROC
    rng = np.random.default_rng(0)
    hits = sum(
        mannwhitneyu(rng.normal(d, 1, n1), rng.normal(0, 1, n0), alternative="two-sided").pvalue < 0.05
        for _ in range(1500)
    )
    assert 0.70 < hits / 1500 < 0.88


def test_adjust_pvalues_holm_and_bonferroni():
    p = [0.01, 0.04, 0.03]
    assert adjust_pvalues(p, "bonferroni") == pytest.approx([0.03, 0.12, 0.09])
    assert adjust_pvalues(p, "holm") == pytest.approx([0.03, 0.06, 0.06])


def _toy(n_per=20, shift=1.5, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.r_[np.zeros(n_per, int), np.ones(n_per, int)]
    x = np.r_[rng.normal(0, 1, n_per), rng.normal(shift, 1, n_per)]
    df = pd.DataFrame({"f": x, "label": labels})
    return df, labels, np.array([f"p{i}" for i in range(2 * n_per)])


def test_seeded_splits_differ_by_seed_and_are_patient_disjoint():
    _, labels, pids = _toy()
    s0, s1 = seeded_group_splits(labels, pids, 0), seeded_group_splits(labels, pids, 1)
    assert any(not np.array_equal(a[1], b[1]) for a, b in zip(s0, s1))
    for tr, te in s0:
        assert not set(pids[tr]) & set(pids[te])
    assert sorted(np.concatenate([te for _, te in s0])) == list(range(len(labels)))


def test_cv_pass_and_repeated_summary_detect_signal_and_null():
    df, labels, pids = _toy(shift=2.0)
    aucs, oof = cv_pass(df, labels, pids, ["f"], seeded_group_splits(labels, pids, 0))
    assert not np.isnan(oof).any() and np.mean(aucs) > 0.8

    res = repeated_cv_summary(df, labels, pids, ["f"], n_repeats=5)
    s = res["mean_fold_auroc"]
    assert s["n"] == 5 and s["min"] <= s["mean"] <= s["max"] and s["sd"] >= 0

    null_df, null_labels, null_pids = _toy(shift=0.0, seed=3)
    null = repeated_cv_summary(null_df, null_labels, null_pids, ["f"], n_repeats=5)
    assert null["pooled_oof_auroc"]["mean"] < 0.75


def _toy_embeddings(n_per=25, n_dims=30, shift=5.0, seed=0):
    """High-dimensional stand-in for a frozen embedding table: n_dims
    noise features plus a label-dependent shift spread COHERENTLY across
    every dimension along one fixed random direction (shift=0.0 -> pure
    noise, a null dataset). A shift confined to a single column would get
    washed out by cv_pass_pca_logreg's per-feature StandardScaler (which
    always normalizes every column to unit variance, erasing a single
    column's elevated variance) before PCA ever sees it; spreading the
    same shift across many correlated dimensions is what real embeddings
    look like, and is what gives PCA actual covariance structure to find."""
    rng = np.random.default_rng(seed)
    labels = np.r_[np.zeros(n_per, int), np.ones(n_per, int)]
    direction = rng.normal(size=n_dims)
    direction /= np.linalg.norm(direction)
    noise = rng.normal(0, 1, size=(2 * n_per, n_dims))
    signal = np.outer(labels * shift, direction)
    pids = np.array([f"p{i}" for i in range(2 * n_per)])
    return (noise + signal).astype(np.float32), labels, pids


def test_cv_pass_pca_logreg_fits_within_fold_and_detects_signal():
    embeddings, labels, pids = _toy_embeddings(shift=4.0)
    splits = seeded_group_splits(labels, pids, 0)
    aucs, oof = cv_pass_pca_logreg(embeddings, labels, pids, splits, n_components=5)
    assert not np.isnan(oof).any()
    assert np.mean(aucs) > 0.8


def test_cv_pass_pca_logreg_clips_n_components_to_train_fold_size():
    """A training fold with fewer than n_components examples (or fewer
    than n_components raw dimensions) must not crash PCA -- n_components
    is silently clipped, not left to raise inside sklearn."""
    embeddings, labels, pids = _toy_embeddings(n_per=4, n_dims=3, shift=4.0)
    splits = seeded_group_splits(labels, pids, 0, n_folds=2)
    aucs, oof = cv_pass_pca_logreg(embeddings, labels, pids, splits, n_components=5)
    assert not np.isnan(oof).any()


def test_repeated_pca_logreg_cv_summary_detects_signal_and_null():
    sig_embeddings, sig_labels, sig_pids = _toy_embeddings(shift=4.0, seed=1)
    sig = repeated_pca_logreg_cv_summary(sig_embeddings, sig_labels, sig_pids, n_repeats=5, n_components=5)
    s = sig["pooled_oof_auroc"]
    assert s["n"] == 5 and s["min"] <= s["mean"] <= s["max"]
    assert s["mean"] > 0.8

    null_embeddings, null_labels, null_pids = _toy_embeddings(shift=0.0, seed=2)
    null = repeated_pca_logreg_cv_summary(null_embeddings, null_labels, null_pids, n_repeats=5, n_components=5)
    assert null["pooled_oof_auroc"]["mean"] < 0.75
