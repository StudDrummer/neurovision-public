"""
Patient-level data splitting.

This file exists because of one specific, well-documented failure mode in
this exact literature (see Part I, Section 15 of the Research Protocol
Package): splitting by image/slice/eye instead of by patient, which lets
the same person's tissue appear in both train and test and inflates
performance. Every split function here takes patient IDs as the grouping
key and every one is paired with `assert_no_patient_leakage`, which
CodeRabbit-reviewed PRs should call in a test before any model is trusted.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from neurovision.config import SplitConfig


class LeakageError(RuntimeError):
    pass


def assert_no_patient_leakage(train_ids: np.ndarray, test_ids: np.ndarray) -> None:
    """Raise LeakageError if any patient_id appears in both sets."""
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise LeakageError(
            f"{len(overlap)} patient_id(s) appear in both train and test: "
            f"{sorted(overlap)[:5]}{'...' if len(overlap) > 5 else ''}. "
            f"This is a data leakage bug — fix the split before training anything."
        )


def train_test_split_by_patient(
    patient_ids: np.ndarray,
    labels: np.ndarray,
    cfg: SplitConfig = SplitConfig(),
):
    """
    One held-out test split, grouped by patient_id so every slice/eye of a
    given patient stays together. Returns (train_idx, test_idx) into the
    original arrays.
    """
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=cfg.test_size, random_state=cfg.random_state
    )
    train_idx, test_idx = next(splitter.split(X=np.zeros(len(labels)), y=labels, groups=patient_ids))
    assert_no_patient_leakage(patient_ids[train_idx], patient_ids[test_idx])
    return train_idx, test_idx


def group_kfold_by_patient(
    patient_ids: np.ndarray,
    labels: np.ndarray,
    cfg: SplitConfig = SplitConfig(),
):
    """
    Yield (train_idx, test_idx) for cfg.n_folds folds, grouped by
    patient_id. GroupKFold does not shuffle by default, but since our
    inputs are typically already in an arbitrary patient order for these
    small case-control datasets, that's acceptable; shuffle upstream if
    your manifest has any systematic ordering (e.g. all AD then all HC).
    """
    n_groups = len(np.unique(patient_ids))
    n_folds = min(cfg.n_folds, n_groups)
    if n_folds < 2:
        raise ValueError(f"Need at least 2 patients to fold; got {n_groups} unique patient_ids.")
    splitter = GroupKFold(n_splits=n_folds)
    for train_idx, test_idx in splitter.split(X=np.zeros(len(labels)), y=labels, groups=patient_ids):
        assert_no_patient_leakage(patient_ids[train_idx], patient_ids[test_idx])
        yield train_idx, test_idx
