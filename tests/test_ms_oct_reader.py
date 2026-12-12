import numpy as np
import pandas as pd
import pytest

from neurovision.data import ms_oct_reader
from neurovision.data.ms_oct_reader import (
    B_SCAN_WIDTH,
    LAYER_NAMES,
    SURFACE_NAMES,
    DelineationReadError,
    ManifestBuildError,
    VolReadError,
    build_ms_oct_manifest,
    build_real_ms_oct_cohort,
    compute_layer_thicknesses_um,
    load_demographics_by_diagnosis_group,
    load_patient_delineation,
    load_patient_volume,
)

# The confirmed real eyepy output for every one of the 35 real .vol files
# in this archive (2026-08-11): shape (49, 496, 1024), dtype uint8,
# values in [0, 255]. Tests below use this exact shape where fidelity to
# the real data matters, and smaller shapes elsewhere purely for speed.
REAL_VOL_SHAPE = (49, 496, 1024)


def _write_archive(tmp_path, patients: dict[str, str], demo_rows: list[dict] | None = None):
    """patients: {patient_id (e.g. 'hc01'): group ('hc'|'ms')}. Writes empty
    placeholder .vol/.mat files (real content is supplied separately via
    monkeypatching ms_oct_reader._read_vol, since .vol is a proprietary,
    undocumented format not meant to be hand-rolled — see module docstring)."""
    raw_dir = tmp_path / "ms_oct"
    vol_dir = raw_dir / "vol"
    mat_dir = raw_dir / "delineation"
    vol_dir.mkdir(parents=True)
    mat_dir.mkdir(parents=True)

    for patient_id, prefix in patients.items():
        stem = f"{patient_id}_spectralis_macula_v1_s1_R"
        (vol_dir / f"{stem}.vol").write_bytes(b"")
        (mat_dir / f"{stem}.mat").write_bytes(b"")

    if demo_rows is not None:
        pd.DataFrame(demo_rows).to_csv(raw_dir / "demographics-2018_June_29.csv", index=False)

    return raw_dir


def test_build_ms_oct_manifest_recognizes_confirmed_prefixes(tmp_path):
    raw_dir = _write_archive(tmp_path, {"hc01": "hc", "hc02": "hc", "ms01": "ms"})
    manifest = build_ms_oct_manifest(raw_dir=raw_dir)

    assert len(manifest) == 3
    assert set(manifest.loc[manifest["group"] == "HC", "patient_id"]) == {"hc01", "hc02"}
    assert set(manifest.loc[manifest["group"] == "MS", "patient_id"]) == {"ms01"}
    assert manifest.set_index("patient_id")["label"].to_dict() == {"hc01": 0, "hc02": 0, "ms01": 1}


def test_build_ms_oct_manifest_raises_on_empty_dir(tmp_path):
    with pytest.raises(ManifestBuildError):
        build_ms_oct_manifest(raw_dir=tmp_path / "does_not_exist")


def test_build_ms_oct_manifest_proceeds_without_missing_delineation_file(tmp_path, capsys):
    raw_dir = _write_archive(tmp_path, {"hc01": "hc"})
    (raw_dir / "delineation" / "hc01_spectralis_macula_v1_s1_R.mat").unlink()

    manifest = build_ms_oct_manifest(raw_dir=raw_dir)
    assert len(manifest) == 1
    assert manifest.iloc[0]["mat_path"] is None
    assert "no matching delineation file" in capsys.readouterr().out


def test_build_ms_oct_manifest_leaves_hc0_collision_ids_as_nan_age(tmp_path, capsys):
    """Regression test for the real, confirmed demographics.csv bug: IDs
    hc01-hc09 all collapse to the literal string 'hc0'. Age/gender must be
    left NaN for those patients (not guessed from row order), while an
    unambiguous ID (hc10) still gets its real demographics merged in."""
    demo_rows = [{"ID": "hc0", "Age": 20.0 + i, "Gender": "F", "Eye": "OD", "Diagnosis": "CONTROL"} for i in range(9)]
    demo_rows.append({"ID": "hc10", "Age": 46.9, "Gender": "M", "Eye": "OD", "Diagnosis": "CONTROL"})
    demo_rows.append({"ID": "ms01", "Age": 34.4, "Gender": "M", "Eye": "OD", "Diagnosis": "MS"})

    patients = {f"hc{i:02d}": "hc" for i in range(1, 11)}
    patients["ms01"] = "ms"
    raw_dir = _write_archive(tmp_path, patients, demo_rows=demo_rows)

    manifest = build_ms_oct_manifest(raw_dir=raw_dir).set_index("patient_id")

    for i in range(1, 10):
        assert np.isnan(manifest.loc[f"hc{i:02d}", "age"])
    assert manifest.loc["hc10", "age"] == 46.9
    assert manifest.loc["hc10", "gender"] == "M"
    assert manifest.loc["ms01", "age"] == 34.4
    assert "per-patient LINK is genuinely unrecoverable" in capsys.readouterr().out


def test_build_ms_oct_manifest_raises_on_label_count_mismatch_with_demographics(tmp_path):
    """If demographics.csv's CONTROL/MS row counts don't match the actual
    hc##/ms## file counts, that's a real inconsistency that must be
    surfaced loudly, not silently trusted."""
    demo_rows = [
        {"ID": "hc01", "Age": 50.0, "Gender": "F", "Eye": "OD", "Diagnosis": "CONTROL"},
        {"ID": "ms01", "Age": 30.0, "Gender": "M", "Eye": "OD", "Diagnosis": "MS"},
        {"ID": "ms02", "Age": 31.0, "Gender": "M", "Eye": "OD", "Diagnosis": "MS"},  # extra MS row, no matching file
    ]
    raw_dir = _write_archive(tmp_path, {"hc01": "hc", "ms01": "ms"}, demo_rows=demo_rows)

    with pytest.raises(ManifestBuildError, match="cross-check FAILED"):
        build_ms_oct_manifest(raw_dir=raw_dir)


def test_build_real_ms_oct_cohort_loads_and_resizes_full_manifest(tmp_path, monkeypatch):
    """End-to-end: builds the manifest, loads every patient's multi-slice
    volume (monkeypatched, real shape not needed here — just the (N,
    n_slices, H, W) contract), resizes each slice, and returns arrays
    matching build_real_bissig_cohort's contract."""
    raw_dir = _write_archive(tmp_path, {"hc01": "hc", "hc02": "hc", "ms01": "ms", "ms02": "ms"})

    rng = np.random.default_rng(0)
    fake_volumes = {
        row: rng.integers(0, 256, size=(5, 20, 30), dtype=np.uint8)
        for row in ["hc01", "hc02", "ms01", "ms02"]
    }

    def fake_read_vol(vol_path):
        for pid, vol in fake_volumes.items():
            if pid in str(vol_path):
                return vol
        raise AssertionError(f"unexpected vol_path {vol_path}")

    monkeypatch.setattr(ms_oct_reader, "_read_vol", fake_read_vol)

    images, labels, kept_manifest = build_real_ms_oct_cohort(raw_dir=raw_dir, image_size=16)
    assert images.shape == (4, 5, 16, 16)  # (N, n_slices, H, W)
    assert images.min() >= 0.0 and images.max() <= 1.0
    assert labels.tolist().count(1) == 2  # ms01, ms02
    assert labels.tolist().count(0) == 2  # hc01, hc02
    assert len(kept_manifest) == 4


def test_build_real_ms_oct_cohort_matches_confirmed_real_shape(tmp_path, monkeypatch):
    """Uses the EXACT confirmed real eyepy output shape (49, 496, 1024)
    uint8 for one patient, verifying the resize pipeline handles the real
    dimensions correctly end to end, not just small test-only shapes."""
    raw_dir = _write_archive(tmp_path, {"hc14": "hc"})
    rng = np.random.default_rng(0)
    real_shaped_vol = rng.integers(0, 256, size=REAL_VOL_SHAPE, dtype=np.uint8)

    monkeypatch.setattr(ms_oct_reader, "_read_vol", lambda vol_path: real_shaped_vol)

    images, labels, kept_manifest = build_real_ms_oct_cohort(raw_dir=raw_dir, image_size=32)
    assert images.shape == (1, 49, 32, 32)
    assert images.min() >= 0.0 and images.max() <= 1.0
    assert labels.tolist() == [0]


def test_build_real_ms_oct_cohort_truncates_to_common_slice_count(tmp_path, monkeypatch):
    raw_dir = _write_archive(tmp_path, {"hc01": "hc", "ms01": "ms"})
    rng = np.random.default_rng(0)
    fake_volumes = {
        "hc01": rng.integers(0, 256, size=(5, 10, 10), dtype=np.uint8),
        "ms01": rng.integers(0, 256, size=(3, 10, 10), dtype=np.uint8),
    }

    def fake_read_vol(vol_path):
        for pid, vol in fake_volumes.items():
            if pid in str(vol_path):
                return vol
        raise AssertionError(f"unexpected vol_path {vol_path}")

    monkeypatch.setattr(ms_oct_reader, "_read_vol", fake_read_vol)

    images, labels, kept_manifest = build_real_ms_oct_cohort(raw_dir=raw_dir, image_size=8)
    assert images.shape == (2, 3, 8, 8)  # truncated to the smaller n_slices=3


def test_build_real_ms_oct_cohort_skips_unreadable_patient_instead_of_crashing(tmp_path, monkeypatch):
    raw_dir = _write_archive(tmp_path, {"hc01": "hc", "ms01": "ms"})
    good_vol = np.zeros((3, 10, 10), dtype=np.uint8)

    def fake_read_vol(vol_path):
        if "ms01" in str(vol_path):
            raise VolReadError("simulated corrupt file")
        return good_vol

    monkeypatch.setattr(ms_oct_reader, "_read_vol", fake_read_vol)

    images, labels, kept_manifest = build_real_ms_oct_cohort(raw_dir=raw_dir, image_size=8)
    assert len(kept_manifest) == 1
    assert kept_manifest.iloc[0]["patient_id"] == "hc01"


# --- Manual layer delineation (.mat) tests ---
# Real confirmed facts these tests rely on (see module docstring): 9
# surfaces, 8 layers; 32 real files store `control_pts` (49, 11) sparse
# (21,2) control points with columns 2 and 10 always empty; 3 real files
# (ms14/ms16/ms17) store `bd_pts` (1024, 49, 9) already dense.

CONSTANT_SURFACE_YS = [10.0, 15.0, 25.0, 30.0, 35.0, 45.0, 50.0, 55.0, 65.0]
# Consecutive differences -> expected per-layer thickness in PIXELS:
EXPECTED_LAYER_PX = [5.0, 10.0, 5.0, 5.0, 10.0, 5.0, 5.0, 10.0]


def _make_bd_pts_mat(n_bscans: int, surface_ys: list[float]) -> dict:
    bd = np.zeros((B_SCAN_WIDTH, n_bscans, len(surface_ys)), dtype=np.float64)
    for k, y in enumerate(surface_ys):
        bd[:, :, k] = y
    return {"bd_pts": bd}


def _make_control_pts_mat(n_bscans: int, surface_ys: list[float]) -> dict:
    """Real layout: (n_bscans, 11) object array, columns 2 and 10 empty
    (0,0) uint8 arrays, the other 9 columns each a (21,2) (x,y) array
    spanning the full width (x: 1..1024, matching every real file)."""
    real_cols = [0, 1, 3, 4, 5, 6, 7, 8, 9]
    xs = np.linspace(1, B_SCAN_WIDTH, 21)
    cp = np.empty((n_bscans, 11), dtype=object)
    for b in range(n_bscans):
        for j in range(11):
            cp[b, j] = np.zeros((0, 0), dtype=np.uint8)
        for surface_idx, col in enumerate(real_cols):
            y = surface_ys[surface_idx]
            cp[b, col] = np.stack([xs, np.full_like(xs, y)], axis=1)
    return {"control_pts": cp, "segmode": np.array([[1]], dtype=np.uint8)}


def test_load_patient_delineation_reads_dense_bd_pts_format(monkeypatch):
    mat = _make_bd_pts_mat(n_bscans=3, surface_ys=CONSTANT_SURFACE_YS)
    monkeypatch.setattr(ms_oct_reader, "_read_mat", lambda mat_path: mat)

    delin = load_patient_delineation("fake/path.mat")
    assert delin.shape == (3, B_SCAN_WIDTH, 9)
    for k, y in enumerate(CONSTANT_SURFACE_YS):
        assert np.allclose(delin[:, :, k], y)


def test_load_patient_delineation_interpolates_sparse_control_pts_format(monkeypatch):
    mat = _make_control_pts_mat(n_bscans=2, surface_ys=CONSTANT_SURFACE_YS)
    monkeypatch.setattr(ms_oct_reader, "_read_mat", lambda mat_path: mat)

    delin = load_patient_delineation("fake/path.mat")
    assert delin.shape == (2, B_SCAN_WIDTH, 9)
    for k, y in enumerate(CONSTANT_SURFACE_YS):
        assert np.allclose(delin[:, :, k], y)  # constant control points -> constant interpolated curve


def test_load_patient_delineation_rejects_unexpected_empty_column_pattern(monkeypatch):
    """Regression guard: if a future file's control_pts doesn't match the
    confirmed (2, 10) empty-column pattern, this must fail loudly rather
    than silently apply the wrong surface-name mapping."""
    mat = _make_control_pts_mat(n_bscans=1, surface_ys=CONSTANT_SURFACE_YS)
    # Corrupt it: fill in column 2 (normally always empty) with real points too.
    xs = np.linspace(1, B_SCAN_WIDTH, 21)
    mat["control_pts"][0, 2] = np.stack([xs, np.full_like(xs, 99.0)], axis=1)

    monkeypatch.setattr(ms_oct_reader, "_read_mat", lambda mat_path: mat)
    with pytest.raises(DelineationReadError, match="empty-column pattern"):
        load_patient_delineation("fake/path.mat")


def test_load_patient_delineation_raises_when_neither_key_present(monkeypatch):
    monkeypatch.setattr(ms_oct_reader, "_read_mat", lambda mat_path: {"__header__": b"junk"})
    with pytest.raises(DelineationReadError, match="neither"):
        load_patient_delineation("fake/path.mat")


def test_compute_layer_thicknesses_um_matches_hand_computed_differences():
    delineation = np.zeros((2, 4, 9))
    for k, y in enumerate(CONSTANT_SURFACE_YS):
        delineation[:, :, k] = y

    thickness = compute_layer_thicknesses_um(delineation)
    assert set(thickness) == set(LAYER_NAMES)
    for name, expected_px in zip(LAYER_NAMES, EXPECTED_LAYER_PX):
        assert thickness[name] == pytest.approx(expected_px * ms_oct_reader.AXIAL_RESOLUTION_UM)


def test_compute_layer_thicknesses_um_rnfl_and_gcip_are_first_two_layers():
    """RNFL and GCIP are what pipeline/run_ms_oct_layer_thickness_test.py
    and models.retinal_features.extract_ms_oct_manual_layer_features
    actually use — pin their position/name so a reordering of
    SURFACE_NAMES/LAYER_NAMES can't silently swap what those consume."""
    assert LAYER_NAMES[0] == "RNFL"
    assert LAYER_NAMES[1] == "GCIP"
    assert SURFACE_NAMES[0] == "ILM"
    assert SURFACE_NAMES[-1] == "BM"


def test_load_demographics_by_diagnosis_group_uses_all_rows_despite_id_collision(tmp_path):
    """Regression test for the real hc0 ID-collision bug: unlike
    build_ms_oct_manifest (which must drop age/gender to NaN for
    ambiguous-ID patients), this function only needs Diagnosis, which is
    unambiguous per row — so all rows, including ID-collided ones, must
    be usable for a group-level comparison."""
    demo_rows = [{"ID": "hc0", "Age": 20.0 + i, "Gender": "F", "Eye": "OD", "Diagnosis": "CONTROL"} for i in range(9)]
    demo_rows.append({"ID": "hc10", "Age": 46.9, "Gender": "M", "Eye": "OD", "Diagnosis": "CONTROL"})
    demo_rows.append({"ID": "ms01", "Age": 34.4, "Gender": "M", "Eye": "OD", "Diagnosis": "MS"})
    raw_dir = _write_archive(tmp_path, {f"hc{i:02d}": "hc" for i in range(1, 11)} | {"ms01": "ms"}, demo_rows=demo_rows)

    result = load_demographics_by_diagnosis_group(raw_dir=raw_dir)
    assert len(result) == 11  # ALL rows kept, none dropped for ID ambiguity
    assert (result["group"] == "HC").sum() == 10
    assert (result["group"] == "MS").sum() == 1
    # The 9 ID-collided rows' real, distinct ages must all be present and usable.
    hc_ages = sorted(result.loc[result["group"] == "HC", "Age"])
    assert hc_ages == sorted([20.0 + i for i in range(9)] + [46.9])


def test_load_patient_volume_normalizes_and_does_not_resize(monkeypatch):
    fake_raw = np.array([[[0, 255], [128, 64]]], dtype=np.uint8)  # shape (1, 2, 2)
    monkeypatch.setattr(ms_oct_reader, "_read_vol", lambda vol_path: fake_raw)

    volume = load_patient_volume("fake/path.vol")
    assert volume.shape == (1, 2, 2)  # unchanged, no resize
    assert volume.dtype == np.float32
    np.testing.assert_allclose(volume, fake_raw.astype(np.float32) / 255.0)
