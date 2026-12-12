import numpy as np
import pytest

from neurovision.data.splits import (
    LeakageError,
    assert_no_patient_leakage,
    group_kfold_by_patient,
    train_test_split_by_patient,
)


def test_assert_no_patient_leakage_raises_on_overlap():
    train_ids = np.array(["P1", "P2", "P3"])
    test_ids = np.array(["P3", "P4"])
    with pytest.raises(LeakageError):
        assert_no_patient_leakage(train_ids, test_ids)


def test_assert_no_patient_leakage_passes_when_disjoint():
    train_ids = np.array(["P1", "P2"])
    test_ids = np.array(["P3", "P4"])
    assert_no_patient_leakage(train_ids, test_ids)  # should not raise


def test_train_test_split_by_patient_keeps_slices_together():
    """The classic bug this project must never reproduce: same patient's
    slices split across train and test."""
    patient_ids = np.repeat([f"P{i}" for i in range(20)], 4)  # 4 slices each
    labels = np.repeat(np.random.default_rng(0).integers(0, 2, 20), 4)

    train_idx, test_idx = train_test_split_by_patient(patient_ids, labels)
    train_patients = set(patient_ids[train_idx])
    test_patients = set(patient_ids[test_idx])
    assert train_patients.isdisjoint(test_patients)


def test_group_kfold_by_patient_all_folds_disjoint():
    patient_ids = np.array([f"P{i}" for i in range(30)])
    labels = np.random.default_rng(0).integers(0, 2, 30)
    fold_count = 0
    for train_idx, test_idx in group_kfold_by_patient(patient_ids, labels):
        assert set(patient_ids[train_idx]).isdisjoint(set(patient_ids[test_idx]))
        fold_count += 1
    assert fold_count == 5  # N_CV_FOLDS default
