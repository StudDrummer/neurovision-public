import numpy as np
import pytest
from PIL import Image

from neurovision.data.octa_reader import (
    ManifestBuildError,
    Rose1LayerLoadError,
    build_rose1_layer_manifest,
    build_rose1_manifest,
    infer_group_from_path,
    load_octa_image,
    load_rose1_layer_images,
)


def _write_png(path, size=8, value=128):
    Image.fromarray(np.full((size, size), value, dtype=np.uint8), mode="L").save(path)


def _write_tif_L(path, size=304, value=128):
    """Grayscale .tif, matching the real confirmed SVC/DVC img/ format."""
    Image.fromarray(np.full((size, size), value, dtype=np.uint8), mode="L").save(path)


def _write_png_RGBA(path, size=304, value=64):
    """RGBA .png, matching the real confirmed SVC_DVC img/ format (a real
    archive inconsistency from SVC/DVC's grayscale .tif -- see
    octa_reader.py's module docstring)."""
    arr = np.full((size, size, 4), value, dtype=np.uint8)
    arr[..., 3] = 255  # opaque alpha
    Image.fromarray(arr, mode="RGBA").save(path)


def _build_real_rose1_layout(tmp_path, layer="SVC", n_train=30, n_test=9, writer=_write_tif_L, ext="tif"):
    """Reproduce the CONFIRMED real ROSE-1 archive layout (see
    octa_reader.py's module docstring): an arbitrary wrapper folder above
    "ROSE-1", then <layer>/<split>/img/<NN>.<ext>, numbered 01..N and
    RESET per split (train's and test's "01" are different subjects)."""
    layer_dir = tmp_path / "some_wrapper" / "ROSE-1" / layer
    for split, n in (("train", n_train), ("test", n_test)):
        img_dir = layer_dir / split / "img"
        img_dir.mkdir(parents=True)
        for i in range(1, n + 1):
            writer(img_dir / f"{i:02d}.{ext}")
    return tmp_path


def test_infer_group_from_path_recognizes_ad_and_hc_hints():
    assert infer_group_from_path("/data/AD/subject01.png") == "AD"
    assert infer_group_from_path("/data/alzheimer_group/scan.png") == "AD"
    assert infer_group_from_path("/data/HC/subject02.png") == "HC"
    assert infer_group_from_path("/data/healthy_controls/scan.png") == "HC"
    assert infer_group_from_path("/data/unlabeled/scan.png") is None


def test_build_rose1_manifest_raises_on_empty_dir(tmp_path):
    with pytest.raises(ManifestBuildError, match="Unzip the ROSE-1 archive"):
        build_rose1_manifest(raw_dir=tmp_path)


def test_build_rose1_manifest_raises_when_no_images_found(tmp_path):
    (tmp_path / "readme.txt").write_text("no images here")
    with pytest.raises(ManifestBuildError, match="No image files found"):
        build_rose1_manifest(raw_dir=tmp_path)


def test_build_rose1_manifest_raises_on_unclassifiable_group(tmp_path):
    unlabeled_dir = tmp_path / "unlabeled_group"
    unlabeled_dir.mkdir()
    _write_png(unlabeled_dir / "subject01.png")
    with pytest.raises(ManifestBuildError, match="could not be"):
        build_rose1_manifest(raw_dir=tmp_path)


def test_build_rose1_manifest_builds_correctly_on_expected_layout(tmp_path):
    """Matches the module's own documented best-guess structure: AD/ and
    HC/ subfolders (per AD_GROUP_HINTS/HC_GROUP_HINTS)."""
    ad_dir = tmp_path / "AD"
    hc_dir = tmp_path / "HC"
    ad_dir.mkdir()
    hc_dir.mkdir()
    for i in range(3):
        _write_png(ad_dir / f"ad_subject{i}.png")
    for i in range(2):
        _write_png(hc_dir / f"hc_subject{i}.png")

    manifest = build_rose1_manifest(raw_dir=tmp_path)
    assert len(manifest) == 5
    assert manifest["group"].value_counts().to_dict() == {"AD": 3, "HC": 2}
    assert manifest["label"].sum() == 3  # AD -> label 1


def test_load_octa_image_returns_normalized_array(tmp_path):
    ad_dir = tmp_path / "AD"
    ad_dir.mkdir()
    img_path = ad_dir / "subject01.png"
    _write_png(img_path, size=16, value=255)

    manifest = build_rose1_manifest(raw_dir=tmp_path)
    row = manifest.iloc[0]
    loaded = load_octa_image(row, image_size=8)
    assert loaded.shape == (8, 8)
    assert loaded.min() >= 0.0 and loaded.max() <= 1.0
    assert np.isclose(loaded.max(), 1.0)  # value=255 should normalize to ~1.0


def test_build_rose1_layer_manifest_matches_real_confirmed_layout(tmp_path):
    """30 train + 9 test = 39 rows, all unlabeled, split/file_stem kept
    separate rather than collapsed -- see module docstring."""
    raw_dir = _build_real_rose1_layout(tmp_path, layer="SVC", n_train=30, n_test=9)
    manifest = build_rose1_layer_manifest("SVC", raw_dir=raw_dir)

    assert len(manifest) == 39
    assert manifest["split"].value_counts().to_dict() == {"train": 30, "test": 9}
    assert (manifest["layer"] == "SVC").all()
    assert manifest["label"].isna().all()  # no AD/HC label exists in the real archive
    assert manifest["patient_id"].is_unique


def test_build_rose1_layer_manifest_train_and_test_numbering_does_not_collide(tmp_path):
    """train/01 and test/01 are different, unrelated subjects in the real
    archive (numbering resets per split) -- must not be merged into one row
    or one patient_id."""
    raw_dir = _build_real_rose1_layout(tmp_path, layer="SVC", n_train=2, n_test=2)
    manifest = build_rose1_layer_manifest("SVC", raw_dir=raw_dir)

    train_01 = manifest[(manifest["split"] == "train") & (manifest["file_stem"] == "01")]
    test_01 = manifest[(manifest["split"] == "test") & (manifest["file_stem"] == "01")]
    assert len(train_01) == 1 and len(test_01) == 1
    assert train_01.iloc[0]["patient_id"] != test_01.iloc[0]["patient_id"]
    assert train_01.iloc[0]["path"] != test_01.iloc[0]["path"]


def test_build_rose1_layer_manifest_rejects_unknown_layer(tmp_path):
    with pytest.raises(ValueError, match="layer must be one of"):
        build_rose1_layer_manifest("NOT_A_REAL_LAYER", raw_dir=tmp_path)


def test_build_rose1_layer_manifest_raises_when_layer_dir_missing(tmp_path):
    with pytest.raises(Rose1LayerLoadError, match="No directory named 'SVC'"):
        build_rose1_layer_manifest("SVC", raw_dir=tmp_path)


def test_build_rose1_layer_manifest_raises_on_ambiguous_layer_dir(tmp_path):
    """Two directories both named 'SVC' under raw_dir -- can't tell which
    one is the real ROSE-1 layer folder, so this must fail loudly rather
    than silently pick one."""
    for wrapper in ("wrapper_a", "wrapper_b"):
        img_dir = tmp_path / wrapper / "ROSE-1" / "SVC" / "train" / "img"
        img_dir.mkdir(parents=True)
        _write_tif_L(img_dir / "01.tif")
    with pytest.raises(Rose1LayerLoadError, match="Multiple directories named 'SVC'"):
        build_rose1_layer_manifest("SVC", raw_dir=tmp_path)


def test_build_rose1_layer_manifest_raises_when_split_missing(tmp_path):
    """Layer folder exists but is missing the train/ or test/ split
    entirely -- a real structural problem, not a normal empty-split case."""
    img_dir = tmp_path / "ROSE-1" / "SVC" / "train" / "img"
    img_dir.mkdir(parents=True)
    _write_tif_L(img_dir / "01.tif")
    with pytest.raises(Rose1LayerLoadError, match=r"test.*img.*does not exist"):
        build_rose1_layer_manifest("SVC", raw_dir=tmp_path)


def test_build_rose1_layer_manifest_raises_when_img_dir_empty(tmp_path):
    for split in ("train", "test"):
        (tmp_path / "ROSE-1" / "SVC" / split / "img").mkdir(parents=True)
    with pytest.raises(Rose1LayerLoadError, match="No image files found"):
        build_rose1_layer_manifest("SVC", raw_dir=tmp_path)


def test_load_rose1_layer_images_matches_real_304x304_resolution(tmp_path):
    """Regression check for the documented real resolution: every image
    is loaded natively at 304x304 when image_size is not overridden."""
    raw_dir = _build_real_rose1_layout(tmp_path, layer="SVC", n_train=3, n_test=2, writer=_write_tif_L)
    images, manifest = load_rose1_layer_images("SVC", raw_dir=raw_dir)

    assert images.shape == (5, 304, 304)
    assert images.dtype == np.float32
    assert images.min() >= 0.0 and images.max() <= 1.0
    assert len(manifest) == 5
    assert list(manifest["path"]) == [str(p) for p in manifest["path"]]  # row-aligned, sanity


def test_load_rose1_layer_images_resizes_when_requested(tmp_path):
    raw_dir = _build_real_rose1_layout(tmp_path, layer="SVC", n_train=2, n_test=1, writer=_write_tif_L)
    images, _ = load_rose1_layer_images("SVC", raw_dir=raw_dir, image_size=64)
    assert images.shape == (3, 64, 64)


def test_load_rose1_layer_images_handles_real_svc_dvc_rgba_png_quirk(tmp_path):
    """CONFIRMED real quirk: SVC_DVC ships as RGBA .png, not grayscale
    .tif like SVC/DVC -- must still collapse to a single-channel array,
    same shape/dtype as the .tif layers."""
    raw_dir = _build_real_rose1_layout(
        tmp_path, layer="SVC_DVC", n_train=2, n_test=1, writer=_write_png_RGBA, ext="png"
    )
    images, manifest = load_rose1_layer_images("SVC_DVC", raw_dir=raw_dir)

    assert images.shape == (3, 304, 304)  # no leftover RGBA channel dimension
    assert images.dtype == np.float32
    assert (manifest["layer"] == "SVC_DVC").all()


def test_build_rose1_layer_manifest_tolerates_arbitrary_wrapper_nesting(tmp_path):
    """The real archive has ROSE-1 nested under a further wrapper folder
    whose exact name isn't guaranteed -- confirm this isn't hardcoded."""
    img_dir = tmp_path / "some_zip_root" / "yet_another_level" / "ROSE-1" / "DVC" / "train" / "img"
    img_dir.mkdir(parents=True)
    _write_tif_L(img_dir / "01.tif")
    test_img_dir = tmp_path / "some_zip_root" / "yet_another_level" / "ROSE-1" / "DVC" / "test" / "img"
    test_img_dir.mkdir(parents=True)
    _write_tif_L(test_img_dir / "01.tif")

    manifest = build_rose1_layer_manifest("DVC", raw_dir=tmp_path)
    assert len(manifest) == 2
