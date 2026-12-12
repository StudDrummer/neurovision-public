"""
Reader for the ROSE-1 OCTA dataset (Ma et al., IEEE TMI 2021; hosted on
Zenodo, record 12775880, and mirrored at imed.nimte.ac.cn/dataofrose.html).

Same "adjustable by design" philosophy as oct_reader.py: ROSE-1 ships with
a documented split (90 train / 27 test, 39 subjects total) and centerline-
+ pixel-level vessel annotations. The exact folder/file naming inside the
zip you receive after the access request can vary by release, so this
module scans and fails loudly rather than guessing silently.

Known, documented facts about ROSE-1 (safe to rely on):
    - 39 subjects: 26 AD, 13 healthy controls (Ma et al. 2021, Table/Sec III-A)
    - 117 total images: en-face SVC, DVC, and SVC+DVC per subject
    - image resolution 304x304, 3x3mm foveal scan
    - centerline-level and pixel-level annotations provided for a subset

CONFIRMED REAL LAYOUT (checked directly against the real extracted archive,
2026-07-XX -- this is what build_rose1_layer_manifest/load_rose1_layer_images
below are written against; build_rose1_manifest/infer_group_from_path above
predate this check and were a guessed layout, see their own note below):

    <raw_dir>/.../ROSE-1/<layer>/<split>/img/<NN>.<ext>

  - <layer> in {SVC, DVC, SVC_DVC}; <split> in {train, test}. "ROSE-1" may
    sit under further wrapper folders (e.g. a top-level "ROSE/" from how
    the archive was extracted) -- not hardcoded, since (as with bissig's
    wrapper folder) the exact nesting can vary by how someone unzips it.
  - Per layer: 30 files in train/img, 9 in test/img (both numbered
    01..N, reset per split -- train's 01.tif and test's 01.tif are two
    different, unrelated subjects, NOT the same subject appearing twice).
    30+9=39 subjects per layer, matching the documented 39-subject total;
    39*3=117 matches the documented 117-image total; the module
    docstring's "90 train / 27 test" is that same total (30 and 9 files
    respectively, times 3 layers), not a per-layer count.
  - CONFIRMED REAL EXTENSION QUIRK: SVC and DVC img/ files are grayscale
    ('L' mode) .tif, exactly as documented. SVC_DVC's img/ files are
    instead RGBA .png -- a real archive inconsistency, not a doc error.
    load_rose1_layer_images always converts to grayscale on load so this
    doesn't leak into the returned array's shape or dtype.
  - No AD/HC group label exists anywhere in this real structure -- not in
    a filename, not in a subfolder name, not in a labels file. The
    train/test split above is a segmentation-benchmark split (it governs
    which images ship with which gt/thick_gt/thin_gt masks), NOT an AD/HC
    group split -- treating it as one would be an unverified labeling
    assumption. build_rose1_layer_manifest returns label=None for every
    row for exactly this reason; wire in real labels only once an actual
    subject-list/labels file is obtained for this dataset.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from neurovision.config import ROSE1_RAW_DIR

DEFAULT_IMAGE_GLOB = "**/*.png"
AD_GROUP_HINTS = ("ad", "alz", "disease")
HC_GROUP_HINTS = ("hc", "control", "healthy", "normal")

ROSE1_LAYERS = ("SVC", "DVC", "SVC_DVC")
ROSE1_SPLITS = ("train", "test")
ROSE1_IMAGE_EXTENSIONS = ("*.tif", "*.tiff", "*.png", "*.jpg", "*.bmp")


class ManifestBuildError(RuntimeError):
    pass


def infer_group_from_path(path_str: str) -> str | None:
    lower = path_str.lower()
    if any(h in lower for h in AD_GROUP_HINTS):
        return "AD"
    if any(h in lower for h in HC_GROUP_HINTS):
        return "HC"
    return None


def build_rose1_manifest(
    raw_dir: Path = ROSE1_RAW_DIR,
    image_glob: str = DEFAULT_IMAGE_GLOB,
) -> pd.DataFrame:
    """Scan raw_dir recursively for OCTA en-face images and build a manifest.

    Pre-dates the real-archive check (see module docstring's "CONFIRMED
    REAL LAYOUT" section): this function's AD/HC group inference assumes
    a labeled folder layout that the real ROSE-1 archive does not actually
    have -- pointed at the real archive, every file's group is
    unclassifiable and this raises ManifestBuildError below. For the real
    archive, use build_rose1_layer_manifest / load_rose1_layer_images
    instead, which return unlabeled data rather than guessing."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists() or not any(raw_dir.iterdir()):
        raise ManifestBuildError(
            f"{raw_dir} is empty. Unzip the ROSE-1 archive here first "
            f"(see docs/DATA_ACQUISITION.md, Step 3)."
        )

    image_paths = sorted(raw_dir.glob(image_glob))
    if not image_paths:
        # Try common alternate extensions before giving up.
        for ext in ("**/*.tif", "**/*.tiff", "**/*.jpg", "**/*.bmp"):
            image_paths = sorted(raw_dir.glob(ext))
            if image_paths:
                break
    if not image_paths:
        raise ManifestBuildError(
            f"No image files found under {raw_dir} with pattern '{image_glob}'. "
            f"Run `find {raw_dir} -maxdepth 3` and update DEFAULT_IMAGE_GLOB "
            f"in octa_reader.py to match the actual archive layout."
        )

    rows = []
    for p in image_paths:
        group = infer_group_from_path(str(p))
        rows.append({"patient_id": p.stem, "group": group, "path": str(p)})

    manifest = pd.DataFrame(rows)
    n_unknown = manifest["group"].isna().sum()
    if n_unknown:
        raise ManifestBuildError(
            f"{n_unknown} of {len(manifest)} files under {raw_dir} could not be "
            f"classified as AD or HC from their path. Inspect the ROSE-1 "
            f"documentation (it typically ships a labels.csv or splits the "
            f"data into AD/ and NC/ subfolders) and either point this reader "
            f"at that label file or extend AD_GROUP_HINTS/HC_GROUP_HINTS."
        )
    manifest["label"] = (manifest["group"] == "AD").astype(int)
    return manifest.reset_index(drop=True)


def load_octa_image(patient_row: pd.Series, image_size: int = 128) -> np.ndarray:
    """Load a single OCTA en-face image, grayscale, resized, normalized to [0,1]."""
    img = Image.open(patient_row["path"]).convert("L").resize((image_size, image_size))
    return np.asarray(img, dtype=np.float32) / 255.0


class Rose1LayerLoadError(RuntimeError):
    pass


def _find_rose1_layer_dir(layer: str, raw_dir: Path) -> Path:
    """Locate the one directory named exactly `layer` under raw_dir,
    tolerating an arbitrary wrapper-folder nesting above it (the real
    archive has "ROSE-1" itself under a further "ROSE/" folder, the same
    kind of variable-depth wrapper oct_reader.py's rglob-based scan
    tolerates for bissig) rather than hardcoding the full relative path."""
    matches = sorted(p for p in raw_dir.rglob(layer) if p.is_dir())
    if not matches:
        raise Rose1LayerLoadError(
            f"No directory named {layer!r} found anywhere under {raw_dir}. "
            f"Run `find {raw_dir} -maxdepth 5 -type d` and compare against "
            f"the confirmed real layout in this module's docstring "
            f"(<raw_dir>/.../ROSE-1/{{SVC,DVC,SVC_DVC}}/{{train,test}}/img/)."
        )
    if len(matches) > 1:
        raise Rose1LayerLoadError(
            f"Multiple directories named {layer!r} found under {raw_dir}: "
            f"{matches} -- expected exactly one real ROSE-1 layer folder."
        )
    return matches[0]


def build_rose1_layer_manifest(layer: str, raw_dir: Path = ROSE1_RAW_DIR) -> pd.DataFrame:
    """
    Scan the real ROSE-1 archive for one vessel layer's img/ files across
    both the train and test splits (see module docstring's "CONFIRMED REAL
    LAYOUT" section for the full real-structure writeup this is checked
    against).

    Every row's `label` is None: no AD/HC group information exists
    anywhere in this real archive, and the train/test split is a
    segmentation-benchmark split, not a group split -- this function does
    not guess one from the other. `split` and `file_stem` are kept as
    separate columns (rather than collapsed into one id) because the
    numbering resets per split: train's "01" and test's "01" are
    different, unrelated subjects.
    """
    if layer not in ROSE1_LAYERS:
        raise ValueError(f"layer must be one of {ROSE1_LAYERS}, got {layer!r}")

    raw_dir = Path(raw_dir)
    layer_dir = _find_rose1_layer_dir(layer, raw_dir)

    rows = []
    for split in ROSE1_SPLITS:
        img_dir = layer_dir / split / "img"
        if not img_dir.exists():
            raise Rose1LayerLoadError(
                f"{img_dir} does not exist. Expected the real ROSE-1 layout "
                f"{layer_dir}/{{train,test}}/img/ -- run `find {layer_dir} "
                f"-maxdepth 3` and check the actual archive layout."
            )
        candidates = [p for ext in ROSE1_IMAGE_EXTENSIONS for p in img_dir.glob(ext)]
        if not candidates:
            raise Rose1LayerLoadError(
                f"No image files found in {img_dir} (looked for "
                f"{ROSE1_IMAGE_EXTENSIONS})."
            )
        for p in sorted(candidates, key=lambda p: p.name):
            rows.append({
                "patient_id": f"{layer}_{split}_{p.stem}",
                "layer": layer,
                "split": split,
                "file_stem": p.stem,
                "path": str(p),
                "label": None,
            })

    return pd.DataFrame(rows).reset_index(drop=True)


def load_rose1_layer_images(
    layer: str,
    raw_dir: Path = ROSE1_RAW_DIR,
    image_size: int | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Load every real image for one ROSE-1 vessel layer (train+test combined)
    into a single (N, H, W) float32 array in [0, 1], row-aligned with the
    manifest from build_rose1_layer_manifest -- so each image's original
    split/file_stem/path stays attached for whenever real AD/HC labels
    become available. Every image is unlabeled for now (see
    build_rose1_layer_manifest's docstring).

    image_size: if None (default), images are returned at their native
    resolution -- confirmed 304x304 for every real file (SVC/DVC/SVC_DVC
    alike; see module docstring). Pass an int to resize instead. Every
    image is converted to single-channel grayscale on load regardless of
    its native mode -- SVC/DVC's real files are already grayscale ('L')
    .tif, but SVC_DVC's are RGBA .png (a real archive inconsistency, not a
    bug here) -- so the returned array has one consistent shape/dtype
    across all three layers.
    """
    manifest = build_rose1_layer_manifest(layer, raw_dir=raw_dir)

    images = []
    for path in manifest["path"]:
        img = Image.open(path).convert("L")
        if image_size is not None:
            img = img.resize((image_size, image_size))
        images.append(np.asarray(img, dtype=np.float32) / 255.0)

    return np.stack(images), manifest
