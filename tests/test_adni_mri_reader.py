import numpy as np
import pandas as pd
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from neurovision.data.adni_mri_reader import (
    AdniMriReadError,
    _ptid_to_patient_id,
    build_adni_mri_manifest,
    build_real_adni_mri_cohort,
    extract_representative_slices,
    load_mri_volume,
)

# NOTE (2026-08-03 correction): an earlier version of this module wrote
# synthetic .nii fixtures and labeled their shape/dtype/value-range
# "confirmed real MPRAGE" — that was never actually checked against a
# real scan, and the real ADNI MRI download turns out to be DICOM
# (.dcm), which nibabel/that old reader couldn't even open. This module
# now writes synthetic DICOM series instead. ROWS/COLS/N_SLICES/SLOPE
# below are an arbitrary but internally consistent placeholder contract
# for these tests (loosely sized down from values genuinely observed in
# a real download — see adni_mri_reader.py's module docstring — but not
# tied to any one real scan).
ROWS, COLS = 32, 32
N_SLICES = 6
SLOPE = 3.0
INTERCEPT = 0.0

# Separate, larger shape used only by extract_representative_slices tests
# below, which build a volume array directly (no DICOM I/O involved) and
# need enough room for a centered 20-voxel cube in every axis.
SLICE_TEST_SHAPE = (256, 256, 170)


def _write_dcm_slice(path, pixel_array, instance_number=None, slope=1.0, intercept=0.0,
                      image_position=None, image_orientation=None):
    """Write a single synthetic DICOM slice via pydicom itself (not
    hand-crafted bytes), with only the tags load_mri_volume actually
    depends on. instance_number/image_position/image_orientation are
    each omitted entirely from the file when None, so tests can
    construct series deliberately missing one or more of these."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = pixel_array.shape
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = rows, cols
    if instance_number is not None:
        ds.InstanceNumber = instance_number
    ds.RescaleSlope = slope
    ds.RescaleIntercept = intercept
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = pixel_array.astype(np.uint16).tobytes()
    if image_position is not None:
        ds.ImagePositionPatient = list(image_position)
    if image_orientation is not None:
        ds.ImageOrientationPatient = list(image_orientation)
    ds.save_as(str(path))


def _write_synthetic_dcm_series(image_dir, rows=ROWS, cols=COLS, n_slices=N_SLICES,
                                 seed=0, value_max=1131, slope=SLOPE, intercept=INTERCEPT,
                                 instance_numbers=None):
    """Write a synthetic DICOM series (one .dcm file per slice, via
    _write_dcm_slice), matching the real tag set load_mri_volume depends
    on: Rows/Columns, InstanceNumber (sort order), RescaleSlope/
    RescaleIntercept, uint16 PixelData. Returns the (rows, cols,
    n_slices) float32 volume load_mri_volume is expected to reconstruct
    (post-rescale, ordered by InstanceNumber)."""
    image_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    if instance_numbers is None:
        instance_numbers = list(range(1, n_slices + 1))

    raw_by_instance = {}
    for inst in instance_numbers:
        arr = rng.integers(0, value_max + 1, size=(rows, cols)).astype(np.uint16)
        raw_by_instance[inst] = arr
        # unique filename per file (not just per `inst`), since some tests
        # call this helper more than once into the same image_dir
        _write_dcm_slice(image_dir / f"slice_{generate_uid()}.dcm", arr,
                          instance_number=inst, slope=slope, intercept=intercept)

    ordered = [raw_by_instance[inst] for inst in sorted(raw_by_instance)]
    return np.stack([a.astype(np.float32) * slope + intercept for a in ordered], axis=-1)


def _make_mri_folder(raw_dir, ptid, date_time="2011-06-02_08_14_32.0", image_id="I100001", **kwargs):
    """<raw_dir>/<PTID>/MPRAGE/<date_time>/<Image_ID>/ holding a synthetic
    DICOM series — this directory nesting is confirmed against a real
    ADNI download (see adni_mri_reader.py's module docstring)."""
    image_dir = raw_dir / ptid / "MPRAGE" / date_time / image_id
    volume = _write_synthetic_dcm_series(image_dir, **kwargs)
    return volume, image_dir


def _make_adnimerge_csv(tmp_path, rows, name="ADNIMERGE.csv"):
    path = tmp_path / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _adnimerge_row(rid, dx_bl="CN", dx="CN", viscode="bl"):
    return {"RID": rid, "AGE": 70, "PTGENDER": "Female", "PTEDUCAT": 16, "MMSE": 28,
            "APOE4": 1, "DX_bl": dx_bl, "DX": dx, "VISCODE": viscode, "EXAMDATE": "2020-01-01",
            "Hippocampus": 6800, "Ventricles": 30000, "WholeBrain": 1050000, "Entorhinal": 3500,
            "Fusiform": 17500, "MidTemp": 19500, "ICV": 1500000}


# --- _ptid_to_patient_id ----------------------------------------------------

def test_ptid_to_patient_id_parses_real_format():
    assert _ptid_to_patient_id("999_S_0001") == 1
    assert _ptid_to_patient_id("999_S_0002") == 2


def test_ptid_to_patient_id_rejects_malformed_ptid():
    with pytest.raises(AdniMriReadError, match="does not match ADNI's real PTID format"):
        _ptid_to_patient_id("not_a_real_ptid")


# --- build_adni_mri_manifest -------------------------------------------------

def test_build_adni_mri_manifest_finds_real_structure(tmp_path):
    _make_mri_folder(tmp_path, "999_S_0001")
    _make_mri_folder(tmp_path, "999_S_0002")
    manifest = build_adni_mri_manifest(tmp_path)
    assert sorted(manifest["patient_id"]) == [1, 2]
    assert set(manifest["ptid"]) == {"999_S_0001", "999_S_0002"}


def test_build_adni_mri_manifest_raises_on_empty_dir(tmp_path):
    with pytest.raises(AdniMriReadError, match="is empty"):
        build_adni_mri_manifest(tmp_path)


def test_build_adni_mri_manifest_raises_when_no_dcm_files(tmp_path):
    (tmp_path / "999_S_0001" / "MPRAGE").mkdir(parents=True)
    with pytest.raises(AdniMriReadError, match="No .dcm files found"):
        build_adni_mri_manifest(tmp_path)


def test_build_adni_mri_manifest_raises_on_unexpected_layout(tmp_path):
    """A DICOM series that doesn't sit under <PTID>/MPRAGE/<date_time>/
    <Image_ID>/ must be caught explicitly, not silently misparsed."""
    bad_dir = tmp_path / "999_S_0001" / "not_mprage"
    _write_synthetic_dcm_series(bad_dir)
    with pytest.raises(AdniMriReadError, match="does not match the expected structure"):
        build_adni_mri_manifest(tmp_path)


def test_build_adni_mri_manifest_picks_earliest_scan_per_patient(tmp_path):
    """A patient with more than one MPRAGE acquisition must collapse to
    ONE manifest row — the earliest by date_time."""
    _, early_path = _make_mri_folder(tmp_path, "999_S_0001", date_time="2010-01-01_08_00_00.0",
                                      image_id="I100001", seed=1)
    _, late_path = _make_mri_folder(tmp_path, "999_S_0001", date_time="2012-01-01_08_00_00.0",
                                     image_id="I100002", seed=2)
    manifest = build_adni_mri_manifest(tmp_path)
    assert len(manifest) == 1
    assert manifest.iloc[0]["path"] == str(early_path)


# --- load_mri_volume ---------------------------------------------------------

def test_load_mri_volume_reads_series_in_instance_order_and_applies_rescale(tmp_path):
    expected, image_dir = _make_mri_folder(tmp_path, "999_S_0001")
    volume = load_mri_volume(image_dir)
    assert volume.shape == (ROWS, COLS, N_SLICES)
    assert np.array_equal(volume, expected)


def test_load_mri_volume_sorts_out_of_order_files_by_instance_number(tmp_path):
    """Files are written with instance numbers out of filename order —
    load_mri_volume must still reconstruct the correct spatial order."""
    image_dir = tmp_path / "series"
    expected = _write_synthetic_dcm_series(image_dir, instance_numbers=[3, 1, 2])
    volume = load_mri_volume(image_dir)
    assert np.array_equal(volume, expected)


def test_load_mri_volume_applies_nontrivial_rescale_slope_and_intercept(tmp_path):
    """Verified against hand-computed expected values written directly in
    this test (NOT via the same formula load_mri_volume uses internally —
    a test that reuses the production formula can't catch a bug in that
    formula), with a non-zero intercept: every real intercept observed in
    the actual ADNI download was 0.0 (see module docstring), so nothing
    before this test ever exercised RescaleIntercept actually doing
    something."""
    image_dir = tmp_path / "series"
    raw = np.array([[0, 10], [100, 1000]], dtype=np.uint16)
    _write_dcm_slice(image_dir / "slice_000.dcm", raw, instance_number=1,
                      slope=2.5, intercept=-100.5)

    volume = load_mri_volume(image_dir)

    assert volume.shape == (2, 2, 1)
    # hand-computed: raw * 2.5 - 100.5
    expected = np.array([[-100.5, -75.5], [149.5, 2399.5]], dtype=np.float32)
    np.testing.assert_allclose(volume[:, :, 0], expected)


def test_load_mri_volume_falls_back_to_position_when_instance_number_missing(tmp_path):
    """No file in the series has InstanceNumber at all -- must fall back
    to the standard DICOM approach (ImagePositionPatient projected onto
    the ImageOrientationPatient slice-normal), not an arbitrary order.
    Files are written in an order that matches neither the true spatial
    order nor filename order, so a passing test can't be a coincidence
    of write order or glob() sort order."""
    image_dir = tmp_path / "series"
    orientation = [1, 0, 0, 0, 1, 0]  # row=+X, col=+Y -> slice-normal = +Z
    # (pixel fill value, z position), NOT in ascending-z or write order
    slices_by_true_index = [(0, 30.0), (1, 0.0), (2, 20.0), (3, 10.0)]
    write_order = [2, 0, 3, 1]  # scrambled vs. both value order and z order
    for k, i in enumerate(write_order):
        value, z = slices_by_true_index[i]
        arr = np.full((8, 8), value, dtype=np.uint16)
        _write_dcm_slice(image_dir / f"slice_{k:03d}.dcm", arr, instance_number=None,
                          image_position=[0.0, 0.0, z], image_orientation=orientation)

    volume = load_mri_volume(image_dir)

    assert volume.shape == (8, 8, 4)
    # ascending z (0, 10, 20, 30) -> values (1, 3, 2, 0)
    for k, expected_value in enumerate([1, 3, 2, 0]):
        assert (volume[:, :, k] == expected_value).all()


def test_load_mri_volume_falls_back_to_position_when_instance_number_duplicated(tmp_path):
    """Two files sharing the same InstanceNumber must not be silently
    resolved by an arbitrary tie-break (e.g. file discovery order) --
    must fall back to position, same as the missing case above."""
    image_dir = tmp_path / "series"
    orientation = [1, 0, 0, 0, 1, 0]
    for k, (value, z) in enumerate([(0, 30.0), (1, 0.0)]):
        arr = np.full((8, 8), value, dtype=np.uint16)
        _write_dcm_slice(image_dir / f"slice_{k:03d}.dcm", arr, instance_number=1,
                          image_position=[0.0, 0.0, z], image_orientation=orientation)

    volume = load_mri_volume(image_dir)

    assert volume.shape == (8, 8, 2)
    assert (volume[:, :, 0] == 1).all()  # z=0.0 sorts first
    assert (volume[:, :, 1] == 0).all()  # z=30.0 sorts second


def test_load_mri_volume_raises_when_no_reliable_ordering_exists(tmp_path):
    """InstanceNumber missing AND no ImagePositionPatient/
    ImageOrientationPatient fallback available -- must raise rather than
    silently assuming an order."""
    image_dir = tmp_path / "series"
    for k in range(2):
        arr = np.zeros((8, 8), dtype=np.uint16)
        _write_dcm_slice(image_dir / f"slice_{k:03d}.dcm", arr, instance_number=None)
    with pytest.raises(AdniMriReadError, match="cannot determine a reliable slice order"):
        load_mri_volume(image_dir)


def test_load_mri_volume_raises_on_missing_dir(tmp_path):
    with pytest.raises(AdniMriReadError, match="not found"):
        load_mri_volume(tmp_path / "does_not_exist")


def test_load_mri_volume_raises_on_empty_dir(tmp_path):
    empty_dir = tmp_path / "empty_series"
    empty_dir.mkdir()
    with pytest.raises(AdniMriReadError, match="No .dcm files found"):
        load_mri_volume(empty_dir)


def test_load_mri_volume_raises_on_inconsistent_slice_shapes(tmp_path):
    image_dir = tmp_path / "series"
    _write_synthetic_dcm_series(image_dir, rows=32, cols=32, n_slices=2, instance_numbers=[1, 2])
    _write_synthetic_dcm_series(image_dir, rows=16, cols=16, n_slices=1, instance_numbers=[3])
    with pytest.raises(AdniMriReadError, match="inconsistent slice shapes"):
        load_mri_volume(image_dir)


# --- extract_representative_slices -------------------------------------------

def test_extract_representative_slices_shape_and_range():
    rng = np.random.default_rng(0)
    volume = rng.integers(0, 1132, size=SLICE_TEST_SHAPE, dtype=np.int16)
    slices = extract_representative_slices(volume, image_size=32)
    assert slices.shape == (3, 32, 32)
    assert slices.dtype == np.float32
    assert (slices >= 0).all() and (slices <= 1).all()


def test_extract_representative_slices_uses_central_indices():
    """Axial/sagittal/coronal must come from the volume's CENTER, not an
    edge — verified with a volume that's all zeros except a small bright
    cube centered on the exact geometric center. Each of the 3
    orthogonal central slices passes directly through that cube (a
    single center VOXEL would risk being blurred away by resize
    interpolation — a small cube survives it robustly), while an
    all-zero control volume produces all-zero slices."""
    x, y, z = SLICE_TEST_SHAPE
    volume = np.zeros(SLICE_TEST_SHAPE, dtype=np.int16)
    volume[x // 2 - 10 : x // 2 + 10, y // 2 - 10 : y // 2 + 10, z // 2 - 10 : z // 2 + 10] = 1131
    slices = extract_representative_slices(volume, image_size=64)
    for s in slices:
        assert s.max() > 0

    zero_volume = np.zeros(SLICE_TEST_SHAPE, dtype=np.int16)
    zero_slices = extract_representative_slices(zero_volume, image_size=64)
    assert zero_slices.max() == 0


def test_extract_representative_slices_raises_on_non_3d_input():
    with pytest.raises(AdniMriReadError, match="Expected a 3D volume"):
        extract_representative_slices(np.zeros((10, 10)), image_size=16)


def test_extract_representative_slices_normalizes_independent_of_scanner_max():
    """Real ADNI scans are expected to vary in raw intensity range by
    site/scanner protocol (not independently confirmed here — see module
    NOTE above). normalize_volume must derive min/max from each volume's
    own data, not a shared constant, so two volumes at very different raw
    scales must each independently land in [0, 1] with no cross-
    contamination between them."""
    low = np.random.default_rng(1).integers(0, 501, size=SLICE_TEST_SHAPE, dtype=np.int16)
    high = np.random.default_rng(2).integers(0, 4001, size=SLICE_TEST_SHAPE, dtype=np.int16)

    low_slices = extract_representative_slices(low, image_size=32)
    high_slices = extract_representative_slices(high, image_size=32)

    for slices in (low_slices, high_slices):
        assert slices.min() >= 0.0
        assert slices.max() <= 1.0


# --- build_real_adni_mri_cohort ----------------------------------------------

def test_build_real_adni_mri_cohort_matches_bissig_shape_contract(tmp_path):
    """(images, labels, manifest) with images shape (N_patients, 3, H, W)
    — the same (N_patients, n_slices, H, W) contract
    oct_reader.build_real_bissig_cohort returns, so this drops into
    preprocessing.slices_to_2d_dataset unchanged."""
    raw_dir = tmp_path / "mri"
    _make_mri_folder(raw_dir, "999_S_0001", seed=1)
    _make_mri_folder(raw_dir, "999_S_0002", seed=2)
    adnimerge_path = _make_adnimerge_csv(tmp_path, [
        _adnimerge_row(1, dx_bl="CN", dx="CN"),
        _adnimerge_row(2, dx_bl="MCI", dx="Dementia"),
    ])

    images, labels, manifest = build_real_adni_mri_cohort(raw_dir, adnimerge_path, image_size=32)

    assert images.shape == (2, 3, 32, 32)
    assert set(labels) == {0, 1}
    assert set(manifest["patient_id"]) == {1, 2}
    idx_225 = manifest.index[manifest["patient_id"] == 1][0]
    idx_1195 = manifest.index[manifest["patient_id"] == 2][0]
    assert labels[idx_225] == 0  # CN at baseline, CN current -> not converted
    assert labels[idx_1195] == 1  # MCI at baseline, Dementia current -> converted


def test_build_real_adni_mri_cohort_skips_patient_absent_from_adnimerge(tmp_path):
    raw_dir = tmp_path / "mri"
    _make_mri_folder(raw_dir, "999_S_0001", seed=1)
    _make_mri_folder(raw_dir, "999_S_9999", seed=2)  # not in ADNIMERGE below
    adnimerge_path = _make_adnimerge_csv(tmp_path, [
        _adnimerge_row(1, dx_bl="CN", dx="CN"),
    ])

    images, labels, manifest = build_real_adni_mri_cohort(raw_dir, adnimerge_path, image_size=16)

    assert len(images) == 1
    assert list(manifest["patient_id"]) == [1]


def test_build_real_adni_mri_cohort_raises_when_nothing_cross_references(tmp_path):
    raw_dir = tmp_path / "mri"
    _make_mri_folder(raw_dir, "999_S_0001", seed=1)
    adnimerge_path = _make_adnimerge_csv(tmp_path, [
        _adnimerge_row(999, dx_bl="CN", dx="CN"),  # different patient entirely
    ])
    with pytest.raises(AdniMriReadError, match="Every patient failed"):
        build_real_adni_mri_cohort(raw_dir, adnimerge_path, image_size=16)
