import struct

import numpy as np
import pytest

from neurovision.data.oct_reader import (
    AnalyzeReadError,
    ManifestBuildError,
    build_bissig_manifest,
    build_real_bissig_cohort,
    compute_aspect_preserving_shape,
    load_patient_volume,
    parse_analyze_header,
    read_analyze_image,
)


def _write_analyze_pair(tmp_path, name, array: np.ndarray, dtype_code: int = 16, endian: str = "<"):
    """Write a minimal real ANALYZE 7.5 .hdr + .img pair. `array` shape is
    (z, y, x) = (n_slices, height, width), matching what read_analyze_image
    returns. dtype_code 16 = float32 (the confirmed real-world case)."""
    z, y, x = array.shape
    hdr = tmp_path / f"{name}.hdr"
    img = tmp_path / f"{name}.img"

    # Minimal ANALYZE 7.5 header: only the fields this codebase reads are
    # populated with real values; the rest are zero-filled, matching how a
    # real header pads unused/legacy fields.
    buf = bytearray(348)
    struct.pack_into(f"{endian}i", buf, 0, 348)  # sizeof_hdr
    buf[4:14] = b"float     "  # data_type[10], cosmetic only
    dim = (3, x, y, z, 0, 0, 0, 0)
    struct.pack_into(f"{endian}8h", buf, 40, *dim)
    struct.pack_into(f"{endian}h", buf, 70, dtype_code)
    struct.pack_into(f"{endian}h", buf, 72, 32)  # bitpix
    struct.pack_into(f"{endian}8f", buf, 76, *([1.0] * 8))  # pixdim, arbitrary

    hdr.write_bytes(bytes(buf))
    array.astype(np.float32 if endian == "<" else np.dtype(np.float32).newbyteorder(">")).tofile(img)
    return img, hdr


def test_parse_analyze_header_reads_real_confirmed_layout(tmp_path):
    """Regression test for the exact real-world bug: dim/datatype must be
    read from the confirmed byte offsets (40 and 70), not guessed."""
    vol = np.zeros((5, 90, 2851), dtype=np.float32)  # AD057's real confirmed shape
    _, hdr = _write_analyze_pair(tmp_path, "test", vol)
    header = parse_analyze_header(hdr)
    assert header["sizeof_hdr"] == 348
    assert header["dim"][1:4] == (2851, 90, 5)  # (x, y, z)
    assert header["datatype"] == 16


def test_read_analyze_image_roundtrip_matches_real_dimensions(tmp_path):
    """Uses AD057's real confirmed dimensions and verifies the computed
    byte size matches exactly, the same cross-check done against the
    real file (2851*90*5*4 == 5,131,800 bytes)."""
    original = np.arange(5 * 90 * 2851, dtype=np.float32).reshape(5, 90, 2851) % 1000
    img, _ = _write_analyze_pair(tmp_path, "AD057_LIGHT", original)
    assert img.stat().st_size == 2851 * 90 * 5 * 4 == 5_131_800  # exact real-world match

    read_back = read_analyze_image(img)
    assert read_back.shape == (5, 90, 2851)
    np.testing.assert_array_equal(read_back, original)


def test_read_analyze_image_raises_on_size_mismatch(tmp_path):
    hdr = tmp_path / "bad.hdr"
    img = tmp_path / "bad.img"
    buf = bytearray(348)
    struct.pack_into("<i", buf, 0, 348)
    struct.pack_into("<8h", buf, 40, 3, 100, 100, 1, 0, 0, 0, 0)
    struct.pack_into("<h", buf, 70, 16)
    hdr.write_bytes(bytes(buf))
    np.zeros(5, dtype=np.float32).tofile(img)  # far too few elements
    with pytest.raises(AnalyzeReadError):
        read_analyze_image(img)


def test_parse_analyze_header_rejects_non_analyze_file(tmp_path):
    hdr = tmp_path / "notanalyze.hdr"
    hdr.write_bytes(b"ENVI\nsamples = 10\nlines = 10\n" + b"\x00" * 300)
    with pytest.raises(AnalyzeReadError):
        parse_analyze_header(hdr)


def test_build_bissig_manifest_recognizes_confirmed_prefixes(tmp_path):
    """Mimics the REAL archive layout confirmed on 2026-07-13/14: a
    wrapper folder containing AD/CO/AQ/YA-prefixed patient folders."""
    wrapper = tmp_path / "[[[OCT RAW FOR DRYAD]]][2020-01JAN-16]"
    wrapper.mkdir()
    for folder_name in ["AD057", "CO015", "AQ599", "YA209", "YA226_for_Experiment_2"]:
        folder = wrapper / folder_name
        folder.mkdir()
        vol = np.random.default_rng(0).random((2, 4, 4)).astype(np.float32)
        _write_analyze_pair(folder, f"_flat-normed_{folder_name}_LIGHT", vol)

    manifest = build_bissig_manifest(raw_dir=tmp_path)  # excludes AQ/YA by default
    assert set(manifest["group"]) == {"AD", "HC"}
    assert len(manifest) == 2

    manifest_all = build_bissig_manifest(raw_dir=tmp_path, include_excluded_groups=True)
    assert set(manifest_all["group"]) == {"AD", "HC", "EXCLUDE_AQP4", "EXCLUDE_YOUNG_ADULT"}
    assert len(manifest_all) == 5


def test_build_bissig_manifest_collapses_experiment_2_duplicate_to_same_patient_id(tmp_path):
    """YA226 and YA226_for_Experiment_2 are the SAME person scanned twice —
    they must map to the same patient_id."""
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    for folder_name in ["YA226", "YA226_for_Experiment_2"]:
        folder = wrapper / folder_name
        folder.mkdir()
        vol = np.zeros((2, 4, 4), dtype=np.float32)
        _write_analyze_pair(folder, f"_flat-normed_{folder_name}_LIGHT", vol)

    manifest = build_bissig_manifest(raw_dir=tmp_path, include_excluded_groups=True)
    assert manifest["patient_id"].tolist() == ["YA226", "YA226"]


def test_build_bissig_manifest_raises_on_empty_dir(tmp_path):
    with pytest.raises(ManifestBuildError):
        build_bissig_manifest(raw_dir=tmp_path)


def test_build_bissig_manifest_gives_specific_diagnostic_for_dangling_symlink(tmp_path):
    """Regression test for a real scenario hit during actual Jetson
    deployment: a symlink correctly created, but pointing at a target
    that was never populated (e.g. an rsync transfer that was never run).
    Must give a distinct, actionable error - not the generic 'extract the
    archive' message, which sends you toward the wrong fix entirely."""
    real_target = tmp_path / "never_actually_populated"
    # Deliberately do NOT create real_target - that's the whole point.
    symlink_path = tmp_path / "bissig_oct_link"
    symlink_path.symlink_to(real_target)

    with pytest.raises(ManifestBuildError, match="dangling"):
        build_bissig_manifest(raw_dir=symlink_path)


def test_manifest_detects_internal_id_mismatch_like_real_AD443(tmp_path):
    """Regression test for a real, confirmed archive quirk: folder AD443
    contains files internally prefixed AD433 (a typo in the original
    dataset). The manifest must detect this via the actual filenames
    present, not assume folder name == internal file prefix."""
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    folder = wrapper / "AD443"
    folder.mkdir()
    vol = np.zeros((2, 4, 4), dtype=np.float32)
    _write_analyze_pair(folder, "_flat-normed_AD433_LIGHT", vol)  # note: AD433, not AD443

    manifest = build_bissig_manifest(raw_dir=tmp_path)
    row = manifest.iloc[0]
    assert row["patient_id"] == "AD443"  # patient_id still follows the folder name
    assert row["internal_id"] == "AD433"  # but internal_id matches the real files

    loaded = load_patient_volume(row, condition="LIGHT", variant="flat_normed")
    assert loaded.shape == (2, 4, 4)  # loads successfully despite the mismatch


def test_load_patient_volume_uses_flat_normed_by_default(tmp_path):
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    folder = wrapper / "AD057"
    folder.mkdir()
    vol = np.random.default_rng(1).random((3, 6, 6)).astype(np.float32) * 5000
    _write_analyze_pair(folder, "_flat-normed_AD057_LIGHT", vol)

    manifest = build_bissig_manifest(raw_dir=tmp_path)
    row = manifest.iloc[0]
    loaded = load_patient_volume(row, condition="LIGHT", variant="flat_normed")
    assert loaded.shape == (3, 6, 6)
    assert loaded.min() >= 0.0 and loaded.max() <= 1.0


def test_build_real_bissig_cohort_loads_and_resizes_full_manifest(tmp_path):
    """End-to-end check of the function that runs against real data:
    builds the manifest, loads every patient's multi-slice volume,
    resizes each slice, and returns arrays matching
    synthetic_image_cohort(modality='oct')'s (N, n_slices, H, W) contract."""
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    rng = np.random.default_rng(0)
    for name, shape in [("AD057", (4, 6, 8)), ("AD362", (4, 10, 10)), ("CO015", (4, 5, 5)), ("CO091", (4, 7, 9))]:
        folder = wrapper / name
        folder.mkdir()
        vol = rng.random(shape).astype(np.float32) * 1000
        _write_analyze_pair(folder, f"_flat-normed_{name}_LIGHT", vol)

    images, labels, kept_manifest = build_real_bissig_cohort(raw_dir=tmp_path, image_size=16)
    assert images.shape == (4, 4, 16, 16)  # (N, n_slices, H, W) - all resized to common shape
    assert labels.tolist().count(1) == 2  # AD057, AD362
    assert labels.tolist().count(0) == 2  # CO015, CO091
    assert len(kept_manifest) == 4


def test_build_real_bissig_cohort_truncates_to_common_slice_count(tmp_path):
    """Different patients can have different real slice counts (dim[3]
    varied in the real archive) - the cohort builder must truncate to a
    common count rather than fail to stack."""
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    rng = np.random.default_rng(0)
    for name, n_slices in [("AD057", 5), ("CO015", 3)]:
        folder = wrapper / name
        folder.mkdir()
        vol = rng.random((n_slices, 6, 6)).astype(np.float32) * 1000
        _write_analyze_pair(folder, f"_flat-normed_{name}_LIGHT", vol)

    images, labels, kept_manifest = build_real_bissig_cohort(raw_dir=tmp_path, image_size=8)
    assert images.shape == (2, 3, 8, 8)  # truncated to the smaller n_slices=3


def test_build_real_bissig_cohort_skips_unreadable_patient_instead_of_crashing(tmp_path):
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    good = wrapper / "AD057"
    good.mkdir()
    _write_analyze_pair(good, "_flat-normed_AD057_LIGHT", np.zeros((2, 5, 5), dtype=np.float32))

    bad = wrapper / "CO015"  # exists but missing its LIGHT file entirely
    bad.mkdir()

    images, labels, kept_manifest = build_real_bissig_cohort(raw_dir=tmp_path, image_size=8)
    assert len(kept_manifest) == 1
    assert kept_manifest.iloc[0]["patient_id"] == "AD057"


def test_load_patient_volume_diff_computes_light_minus_dark_on_raw_values(tmp_path):
    """DIFF must subtract raw pixel values BEFORE normalization, not two
    independently-normalized-to-[0,1] volumes — otherwise the physical
    meaning of 'reflectivity change' is lost."""
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    folder = wrapper / "AD057"
    folder.mkdir()
    light = np.full((2, 4, 4), 500.0, dtype=np.float32)
    dark = np.full((2, 4, 4), 300.0, dtype=np.float32)
    _write_analyze_pair(folder, "_flat-normed_AD057_LIGHT", light)
    _write_analyze_pair(folder, "_flat-normed_AD057_DARK", dark)

    manifest = build_bissig_manifest(raw_dir=tmp_path)
    row = manifest.iloc[0]
    diff = load_patient_volume(row, condition="DIFF", variant="flat_normed")

    # Constant light (500) minus constant dark (300) = constant 200 everywhere,
    # so after normalization the whole thing should collapse to a single value
    # (no artificial variance introduced by the normalization step).
    assert diff.shape == (2, 4, 4)
    assert np.allclose(diff, diff.flat[0])


def test_load_patient_volume_diff_raises_on_shape_mismatch(tmp_path):
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    folder = wrapper / "AD057"
    folder.mkdir()
    _write_analyze_pair(folder, "_flat-normed_AD057_LIGHT", np.zeros((2, 4, 4), dtype=np.float32))
    _write_analyze_pair(folder, "_flat-normed_AD057_DARK", np.zeros((3, 4, 4), dtype=np.float32))  # different n_slices

    manifest = build_bissig_manifest(raw_dir=tmp_path)
    row = manifest.iloc[0]
    with pytest.raises(AnalyzeReadError):
        load_patient_volume(row, condition="DIFF", variant="flat_normed")


def test_load_patient_volume_diff_strict_slice_match_false_recovers_mismatched_patient(tmp_path):
    """Regression test for the real scenario: AD443/AD508/CO127/CO638/CO928
    have different LIGHT vs DARK slice counts (4 vs 5) and were being
    skipped entirely. strict_slice_match=False must recover them by
    truncating both to the shared slice count, not just fail differently."""
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    folder = wrapper / "AD057"
    folder.mkdir()
    light = np.full((4, 4, 4), 500.0, dtype=np.float32)  # 4 slices
    dark = np.full((5, 4, 4), 300.0, dtype=np.float32)   # 5 slices - mismatch, like the real AD443 case
    _write_analyze_pair(folder, "_flat-normed_AD057_LIGHT", light)
    _write_analyze_pair(folder, "_flat-normed_AD057_DARK", dark)

    manifest = build_bissig_manifest(raw_dir=tmp_path)
    row = manifest.iloc[0]

    # Default (strict) still raises, as it should.
    with pytest.raises(AnalyzeReadError):
        load_patient_volume(row, condition="DIFF", variant="flat_normed", strict_slice_match=True)

    # Robustness variant recovers it, truncated to the shared 4 slices.
    diff = load_patient_volume(row, condition="DIFF", variant="flat_normed", strict_slice_match=False)
    assert diff.shape == (4, 4, 4)


def test_build_real_bissig_cohort_allow_slice_mismatch_recovers_more_patients(tmp_path):
    """End-to-end: with a mix of matched and mismatched patients, the
    strict variant should skip the mismatched one; the relaxed variant
    should recover it."""
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()

    matched = wrapper / "AD057"
    matched.mkdir()
    _write_analyze_pair(matched, "_flat-normed_AD057_LIGHT", np.full((3, 4, 4), 400.0, dtype=np.float32))
    _write_analyze_pair(matched, "_flat-normed_AD057_DARK", np.full((3, 4, 4), 200.0, dtype=np.float32))

    mismatched = wrapper / "CO015"
    mismatched.mkdir()
    _write_analyze_pair(mismatched, "_flat-normed_CO015_LIGHT", np.full((3, 4, 4), 400.0, dtype=np.float32))
    _write_analyze_pair(mismatched, "_flat-normed_CO015_DARK", np.full((4, 4, 4), 200.0, dtype=np.float32))

    strict_images, _, strict_manifest = build_real_bissig_cohort(
        raw_dir=tmp_path, condition="DIFF", image_size=8, strict_slice_match=True
    )
    assert len(strict_manifest) == 1  # CO015 skipped

    relaxed_images, _, relaxed_manifest = build_real_bissig_cohort(
        raw_dir=tmp_path, condition="DIFF", image_size=8, strict_slice_match=False
    )
    assert len(relaxed_manifest) == 2  # CO015 recovered


def test_compute_aspect_preserving_shape_preserves_real_bissig_ratio_within_5_percent():
    """Real confirmed Bissig source shape (90 height x 2851 width, see
    module docstring) at the existing square baseline's pixel budget
    (128*128=16384) — must land close to the source's ~31.7:1 ratio, not
    the distorted 1:1 the existing square resize forces."""
    source_height, source_width = 90, 2851
    budget = 128 * 128
    height, width = compute_aspect_preserving_shape(source_height, source_width, budget)

    source_ratio = source_width / source_height
    result_ratio = width / height
    relative_error = abs(result_ratio - source_ratio) / source_ratio
    assert relative_error < 0.05, f"ratio drifted {relative_error:.1%} from source (got {(height, width)})"
    assert height * width <= budget


def test_compute_aspect_preserving_shape_never_exceeds_pixel_budget():
    """Exhaustive-ish sweep across a range of aspect ratios and budgets —
    the naive sqrt(budget/ratio) computation can round UP past the
    budget for some inputs if not floored/adjusted; every case here must
    come in at or under budget, never over."""
    budget = 128 * 128
    for source_height, source_width in [
        (90, 2851), (2851, 90), (1, 1), (1, 1000), (1000, 1), (300, 300), (17, 293), (293, 17),
    ]:
        height, width = compute_aspect_preserving_shape(source_height, source_width, budget)
        assert height >= 1 and width >= 1
        assert height * width <= budget, f"({source_height},{source_width}) -> ({height},{width}) exceeds budget {budget}"


def test_compute_aspect_preserving_shape_rejects_nonpositive_input():
    with pytest.raises(ValueError):
        compute_aspect_preserving_shape(0, 100, 16384)
    with pytest.raises(ValueError):
        compute_aspect_preserving_shape(100, 0, 16384)
    with pytest.raises(ValueError):
        compute_aspect_preserving_shape(100, 100, 0)


def test_build_real_bissig_cohort_tuple_image_size_produces_genuinely_rectangular_output(tmp_path):
    """The whole point of this feature: passing image_size as a (height,
    width) tuple must NOT force a square, unlike the original int
    behavior — confirms build_real_bissig_cohort actually wires the tuple
    through to _resize_slice_preserve_aspect rather than silently
    squaring it or ignoring it."""
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    folder = wrapper / "AD057"
    folder.mkdir()
    # A source shape with a real, non-trivial aspect ratio (not close to 1:1).
    vol = np.random.default_rng(0).random((3, 90, 2851)).astype(np.float32)
    _write_analyze_pair(folder, "_flat-normed_AD057_LIGHT", vol)

    target_height, target_width = compute_aspect_preserving_shape(90, 2851, 128 * 128)
    images, labels, kept_manifest = build_real_bissig_cohort(
        raw_dir=tmp_path, image_size=(target_height, target_width)
    )

    assert images.shape == (1, 3, target_height, target_width)
    assert target_height != target_width  # genuinely rectangular, not accidentally square
    assert images.min() >= 0.0 and images.max() <= 1.0


def test_build_real_bissig_cohort_int_image_size_still_forces_square(tmp_path):
    """Regression check: the original int behavior must be completely
    unchanged by adding tuple support."""
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    folder = wrapper / "AD057"
    folder.mkdir()
    vol = np.random.default_rng(0).random((2, 90, 2851)).astype(np.float32)
    _write_analyze_pair(folder, "_flat-normed_AD057_LIGHT", vol)

    images, labels, kept_manifest = build_real_bissig_cohort(raw_dir=tmp_path, image_size=16)
    assert images.shape == (1, 2, 16, 16)
