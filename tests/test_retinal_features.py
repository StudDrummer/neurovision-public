import numpy as np
import pytest

from neurovision.data.synthetic import synthetic_image_cohort, synthetic_octa_image, synthetic_retinal_volume
from neurovision.models.retinal_features import (
    build_feature_table,
    extract_ms_oct_all_layer_features,
    extract_ms_oct_manual_layer_features,
    extract_oct_layer_proxy_features,
    extract_octa_vessel_features,
)


def test_extract_octa_vessel_features_returns_expected_keys():
    img = synthetic_octa_image(label=0, image_size=64, seed=1)
    feats = extract_octa_vessel_features(img)
    assert set(feats) == {"vessel_density", "skeleton_length_frac", "tortuosity_index"}
    assert 0 <= feats["vessel_density"] <= 1


def test_extract_oct_layer_proxy_features_returns_expected_keys():
    vol = synthetic_retinal_volume(label=1, image_size=64, n_slices=8, seed=1)
    feats = extract_oct_layer_proxy_features(vol)
    assert set(feats) == {"mean_reflectivity", "reflectivity_std", "axial_profile_width_proxy"}


def test_build_feature_table_matches_cohort_size():
    images, labels, manifest = synthetic_image_cohort(n_ad=10, n_hc=10, modality="octa", image_size=32, seed=2)
    table = build_feature_table(images, list(manifest["patient_id"]), labels, modality="octa")
    assert len(table) == 20
    assert table["label"].sum() == 10


def test_extract_ms_oct_manual_layer_features_returns_expected_keys():
    """9 surfaces (see data.ms_oct_reader), constant across a fake 2-bscan
    volume so the expected RNFL/GCIP thickness is exactly hand-computable:
    RNFL = surface[1]-surface[0] = 5px, GCIP = surface[3]-surface[1] = 10px
    (surface index 2, the never-delineated GCL/IPL split, doesn't exist in
    the 9-surface array — GCIP spans indices 1->3 directly)."""
    surface_ys = [10.0, 15.0, 25.0, 30.0, 35.0, 45.0, 50.0, 55.0, 65.0]
    delineation = np.zeros((2, 4, 9))
    for k, y in enumerate(surface_ys):
        delineation[:, :, k] = y

    feats = extract_ms_oct_manual_layer_features(delineation)
    assert set(feats) == {"rnfl_thickness_um", "gcip_thickness_um"}
    assert feats["rnfl_thickness_um"] == pytest.approx(5.0 * 3.9)
    assert feats["gcip_thickness_um"] == pytest.approx(10.0 * 3.9)


def test_build_feature_table_ms_oct_manual_modality():
    surface_ys = np.array([10.0, 15.0, 25.0, 30.0, 35.0, 45.0, 50.0, 55.0, 65.0])
    delineations = np.zeros((3, 2, 4, 9))
    for i in range(3):
        for k, y in enumerate(surface_ys + i):  # slight per-patient offset, doesn't change thickness
            delineations[i, :, :, k] = y
    labels = np.array([0, 1, 1])

    table = build_feature_table(delineations, ["hc01", "ms01", "ms02"], labels, modality="ms_oct_manual")
    assert list(table["patient_id"]) == ["hc01", "ms01", "ms02"]
    assert set(table.columns) == {"rnfl_thickness_um", "gcip_thickness_um", "patient_id", "label"}
    np.testing.assert_allclose(table["rnfl_thickness_um"].to_numpy(), 5.0 * 3.9)


def test_extract_ms_oct_all_layer_features_returns_all_8_layers():
    surface_ys = [10.0, 15.0, 25.0, 30.0, 35.0, 45.0, 50.0, 55.0, 65.0]
    delineation = np.zeros((2, 4, 9))
    for k, y in enumerate(surface_ys):
        delineation[:, :, k] = y

    feats = extract_ms_oct_all_layer_features(delineation)
    expected_keys = {
        "rnfl_thickness_um", "gcip_thickness_um", "inl_thickness_um", "opl_thickness_um",
        "onl_thickness_um", "is_thickness_um", "os_thickness_um", "rpe_thickness_um",
    }
    assert set(feats) == expected_keys
    assert feats["rnfl_thickness_um"] == pytest.approx(5.0 * 3.9)
    assert feats["gcip_thickness_um"] == pytest.approx(10.0 * 3.9)
    assert feats["rpe_thickness_um"] == pytest.approx(10.0 * 3.9)  # surface[8]-surface[7] = 65-55
