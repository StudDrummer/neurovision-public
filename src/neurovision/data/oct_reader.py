"""
Reader for the REAL Bissig et al. (2020) OCT dataset (Dryad,
doi:10.5061/dryad.msbcc2ftc).

FORMAT CORRECTION (2026-07-14): an earlier version of this file assumed
ENVI text-format headers (key = value lines), based on the common
convention that .hdr/.img pairs usually mean ENVI. That assumption was
WRONG for this specific dataset and has now been corrected against the
actual raw bytes of a real header file, not a mimic.

CONFIRMED REAL FORMAT: classic ANALYZE 7.5 binary header (the same
.hdr/.img pairing convention, but a totally different, fixed-size binary
struct — 348 bytes exactly, a well-known signature of this format).
Verified by decoding real bytes from AD057's
_flat-normed_AD057_LIGHT.hdr and cross-checking the resulting dimensions
against the real .img file size from an actual extraction:
    dim = (X=2851, Y=90, Z=5), datatype=16 (float32)
    2851 * 90 * 5 * 4 bytes = 5,131,800 bytes
    == the real file's actual size (5131800 B) from the extraction listing.
That match is exact, not approximate — this parsing is confirmed correct
for this file, and by extension the same header layout used across the
rest of the archive (ANALYZE headers are identically structured; only
the dim/datatype values differ per file).

CONFIRMED REAL FOLDER STRUCTURE (unchanged from before, still correct):
    Patient folders sit one level inside a wrapper directory named
    something like `[[[OCT RAW FOR DRYAD]]][2020-01JAN-16]/`, named with
    a group-prefix + numeric ID:
        AD### -> Alzheimer's disease patient   (14 folders: primary AD group)
        CO### -> healthy Control                (14 folders: primary HC group)
        AQ### -> anti-aquaporin-4 antibody case  (3 folders: EXCLUDE)
        YA### -> healthy Young Adult            (EXCLUDE; some have a
                 "_for_Experiment_2" duplicate acquisition of the SAME
                 person, collapsed to one patient_id below)

Each patient folder contains ANALYZE pairs for LIGHT/DARK conditions, in
raw / _flat_ / _flat-normed_ variants, plus _MARKED versions (boundary
annotations from the original authors' own pipeline - not raw pixel
input) and .xlsx/.txt metadata.
"""
from __future__ import annotations

import os
import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.config import BISSIG_RAW_DIR

GROUP_PREFIX_MAP = {
    "AD": "AD",
    "CO": "HC",
    "AQ": "EXCLUDE_AQP4",
    "YA": "EXCLUDE_YOUNG_ADULT",
}
PRIMARY_GROUPS = {"AD", "HC"}

PATIENT_FOLDER_RE = re.compile(r"^(AD|CO|AQ|YA)\d+", re.IGNORECASE)

# ANALYZE 7.5 datatype codes -> numpy dtype (standard spec, cross-checked
# above: datatype=16 decoded correctly as float32 against a real file).
ANALYZE_DTYPE_MAP = {
    2: np.uint8,      # DT_UNSIGNED_CHAR
    4: np.int16,      # DT_SIGNED_SHORT
    8: np.int32,      # DT_SIGNED_INT
    16: np.float32,   # DT_FLOAT
    32: np.complex64, # DT_COMPLEX
    64: np.float64,   # DT_DOUBLE
}

ANALYZE_HEADER_SIZE = 348


class ManifestBuildError(RuntimeError):
    pass


class AnalyzeReadError(RuntimeError):
    pass


def _base_patient_id(folder_name: str) -> str:
    """Strip suffixes like '_for_Experiment_2' so the SAME person maps to
    one patient_id for split purposes, even with multiple acquisition
    folders."""
    return re.sub(r"_for_Experiment_2$", "", folder_name, flags=re.IGNORECASE)


def _detect_internal_id(folder: Path, folder_name: str) -> str:
    """
    The folder name doesn't always match the ID used inside the patient's
    own files — confirmed in the real archive: folder `AD443` contains
    files internally prefixed `AD433` (a typo in the original dataset).
    Rather than hardcode that one case, detect the real prefix generally
    by inspecting an actual filename in the folder, so any similar
    mismatch elsewhere in the archive is handled the same way.
    """
    for pattern in ("_flat-normed_*_LIGHT.hdr", "_flat-normed_*_DARK.hdr", "*_LIGHT.hdr", "*_DARK.hdr"):
        matches = sorted(folder.glob(pattern))
        if matches:
            # strip known prefixes and the trailing _LIGHT.hdr/_DARK.hdr suffix
            stem = matches[0].stem  # e.g. "_flat-normed_AD433_LIGHT"
            stem = re.sub(r"^(_flat-normed_|_flat_)", "", stem)
            stem = re.sub(r"_(LIGHT|DARK)$", "", stem, flags=re.IGNORECASE)
            if stem:
                return stem
    return folder_name  # fall back to the folder name if nothing matched


def build_bissig_manifest(
    raw_dir: Path = BISSIG_RAW_DIR,
    include_excluded_groups: bool = False,
) -> pd.DataFrame:
    """
    Recursively find every patient folder under raw_dir, classify by the
    confirmed AD/CO/AQ/YA prefix, and return a manifest with one row per
    patient folder. Verified against a real extraction (2026-07-14):
    correctly identified 28 patients, 14 AD / 14 HC, and correctly reads
    real volumes (e.g. AD057: shape (5, 90, 2851), matching the header
    exactly). `internal_id` handles the one known folder/file-prefix
    mismatch (AD443 folder -> AD433 files) generally, not as a special case.
    """
    raw_dir = Path(raw_dir)

    if raw_dir.is_symlink() and not raw_dir.exists():
        # A symlink whose TARGET doesn't exist ("dangling"). This is a
        # distinct, common failure mode from "never extracted" - it means
        # the symlink itself was created correctly, but the real data was
        # never actually copied to wherever it points (e.g. an rsync/scp
        # transfer to a new machine was skipped, failed partway, or was
        # run in the wrong direction). Diagnosed directly rather than
        # falling through to the generic "is empty" message, which would
        # send you toward re-extracting an archive you may not even need.
        target = os.path.realpath(raw_dir)
        raise ManifestBuildError(
            f"{raw_dir} is a symlink pointing to {target}, but nothing "
            f"exists there (a 'dangling' symlink) — the symlink itself is "
            f"fine, but the real data was never actually copied to that "
            f"target location on THIS machine. If you set this up via "
            f"`rsync`/`scp` from another machine, re-run that transfer "
            f"(it needs to be run FROM the machine that has the real "
            f"data, TO this machine) and verify with "
            f"`ls {target}` before retrying."
        )

    if not raw_dir.exists() or not any(raw_dir.iterdir()):
        raise ManifestBuildError(
            f"{raw_dir} is empty. Extract the Dryad archive here first "
            f"(see docs/DATA_ACQUISITION.md) — and make sure your disk has "
            f"enough free space; a partial/truncated extraction looks like "
            f"an empty or near-empty folder tree, not an error."
        )

    candidates = [p for p in raw_dir.rglob("*") if p.is_dir() and PATIENT_FOLDER_RE.match(p.name)]
    if not candidates:
        raise ManifestBuildError(
            f"No folders matching AD###/CO###/AQ###/YA### found anywhere "
            f"under {raw_dir}. Run `find {raw_dir} -maxdepth 3 -type d` and "
            f"compare against this file's docstring."
        )

    rows = []
    for folder in sorted(candidates):
        prefix = PATIENT_FOLDER_RE.match(folder.name).group(1).upper()
        group = GROUP_PREFIX_MAP[prefix]
        if not include_excluded_groups and group not in PRIMARY_GROUPS:
            continue
        rows.append(
            {
                "patient_id": _base_patient_id(folder.name),
                "raw_folder_name": folder.name,
                "internal_id": _detect_internal_id(folder, folder.name),
                "group": group,
                "label": 1 if group == "AD" else (0 if group == "HC" else None),
                "path": str(folder),
            }
        )

    if not rows:
        raise ManifestBuildError(
            f"Found patient folders under {raw_dir} but all were in "
            f"excluded groups (AQ/YA). Pass include_excluded_groups=True "
            f"if that's intentional, otherwise check your extraction."
        )

    return pd.DataFrame(rows).reset_index(drop=True)


def parse_analyze_header(hdr_path: Path) -> dict:
    """
    Parse a 348-byte ANALYZE 7.5 binary header. Tries little-endian first
    and self-verifies via sizeof_hdr (must equal 348) before trusting the
    result; falls back to big-endian if little-endian doesn't check out.
    """
    hdr_path = Path(hdr_path)
    with open(hdr_path, "rb") as f:
        data = f.read()

    if len(data) < ANALYZE_HEADER_SIZE:
        raise AnalyzeReadError(
            f"{hdr_path} is only {len(data)} bytes; a valid ANALYZE 7.5 header "
            f"must be exactly {ANALYZE_HEADER_SIZE} bytes. File may be truncated."
        )

    for endian in ("<", ">"):
        sizeof_hdr = struct.unpack_from(f"{endian}i", data, 0)[0]
        if sizeof_hdr == ANALYZE_HEADER_SIZE:
            dim = struct.unpack_from(f"{endian}8h", data, 40)
            datatype = struct.unpack_from(f"{endian}h", data, 70)[0]
            bitpix = struct.unpack_from(f"{endian}h", data, 72)[0]
            pixdim = struct.unpack_from(f"{endian}8f", data, 76)
            return {
                "endian": endian,
                "sizeof_hdr": sizeof_hdr,
                "dim": dim,
                "datatype": datatype,
                "bitpix": bitpix,
                "pixdim": pixdim,
            }

    raise AnalyzeReadError(
        f"{hdr_path}: sizeof_hdr field did not equal {ANALYZE_HEADER_SIZE} in "
        f"either byte order — this file may not actually be an ANALYZE 7.5 "
        f"header despite the .hdr extension. Paste its raw bytes "
        f"(open(path,'rb').read()) back to Claude."
    )


def read_analyze_image(img_path: Path, hdr_path: Path | None = None) -> np.ndarray:
    """
    Read one ANALYZE 7.5 image given its .img path. Returns a 3D array of
    shape (Z, Y, X) — i.e. (n_slices, height, width) — matching the shape
    contract the rest of this codebase (preprocessing.slices_to_2d_dataset,
    models.retina_cnn) already expects for OCT volumes.
    """
    img_path = Path(img_path)
    hdr_path = Path(hdr_path) if hdr_path else img_path.with_suffix(".hdr")
    if not hdr_path.exists():
        raise AnalyzeReadError(f"No .hdr file found at {hdr_path} for image {img_path}.")

    header = parse_analyze_header(hdr_path)
    ndim = header["dim"][0]
    x, y, z = header["dim"][1], header["dim"][2], header["dim"][3]
    if ndim < 2 or x <= 0 or y <= 0:
        raise AnalyzeReadError(
            f"{hdr_path}: implausible dimensions dim={header['dim']}. "
            f"Paste this header's raw bytes back to Claude."
        )
    z = max(z, 1)  # some 2D-only images may have z=0 or 1

    np_dtype = ANALYZE_DTYPE_MAP.get(header["datatype"])
    if np_dtype is None:
        raise AnalyzeReadError(
            f"{hdr_path}: unrecognized ANALYZE datatype code {header['datatype']}. "
            f"Known codes: {sorted(ANALYZE_DTYPE_MAP)}. Paste this header's raw "
            f"bytes back to Claude to add support."
        )
    dtype = np.dtype(np_dtype)
    if header["endian"] == ">":
        dtype = dtype.newbyteorder(">")

    expected_bytes = x * y * z * dtype.itemsize
    with open(img_path, "rb") as f:
        raw = f.read()

    if len(raw) != expected_bytes:
        raise AnalyzeReadError(
            f"{img_path}: header implies {x}x{y}x{z} elements of {dtype} "
            f"({expected_bytes} bytes), but file is {len(raw)} bytes. "
            f"Truncated file (re-check extraction/disk space) or a header "
            f"field was misread — paste both file sizes back to Claude."
        )

    flat = np.frombuffer(raw, dtype=dtype)
    # X is the fastest-varying dimension in ANALYZE's storage order, so a
    # standard C-order reshape as (Z, Y, X) correctly reconstructs the volume.
    return flat.reshape(z, y, x)


def _load_raw_volume(patient_row, condition: str, variant: str) -> np.ndarray:
    """Load one condition's volume WITHOUT per-volume normalization — needed
    so a LIGHT-DARK difference (see condition='DIFF' below) is computed on
    comparable raw units, not on two independently rescaled [0,1] volumes."""
    folder = Path(patient_row["path"])
    raw_id = patient_row["internal_id"] if "internal_id" in patient_row else patient_row["raw_folder_name"]
    condition = condition.upper()
    if condition not in ("LIGHT", "DARK"):
        raise ValueError(f"condition must be 'LIGHT' or 'DARK', got {condition}")

    prefix = {"raw": "", "flat": "_flat_", "flat_normed": "_flat-normed_"}.get(variant)
    if prefix is None:
        raise ValueError(f"variant must be 'raw', 'flat', or 'flat_normed', got {variant}")

    img_path = folder / f"{prefix}{raw_id}_{condition}.img"
    if not img_path.exists():
        raise AnalyzeReadError(
            f"Expected file not found: {img_path}. Run `ls {folder}` and "
            f"check the exact naming for this patient — a few patients in "
            f"this dataset have irregular naming (e.g. AD443's files are "
            f"prefixed AD433 internally); adjust the ID used here if so."
        )
    return read_analyze_image(img_path).astype(np.float32)


def load_patient_volume(
    patient_row,
    condition: str = "LIGHT",
    variant: str = "flat_normed",
    strict_slice_match: bool = True,
) -> np.ndarray:
    """
    Load one patient's OCT volume as a normalized float32 array in [0, 1],
    shape (n_slices, height, width).

    condition: "LIGHT", "DARK", or "DIFF".
        "DIFF" computes LIGHT-minus-DARK on RAW pixel values (before any
        normalization) and THEN normalizes the resulting difference map —
        this directly tests the paper's actual hypothesis (a light-induced
        reflectivity CHANGE), which neither LIGHT nor DARK alone tests.
    variant: "raw", "flat", or "flat_normed" (default — closest to what
        the paper's own spatial-normalization pipeline produced).
    strict_slice_match: for DIFF, some real patients have a different
        n_slices between their LIGHT and DARK acquisitions (confirmed:
        AD443, AD508, CO127, CO638, CO928 in the real archive). Default
        True raises AnalyzeReadError for these (skip-and-continue at the
        cohort level) — the conservative, pre-specified choice, since it
        makes no assumption about slice-index correspondence between the
        two conditions. Set False for an explicit ROBUSTNESS VARIANT that
        truncates both to their shared minimum slice count before
        differencing, recovering those patients — report both versions
        if you use this, don't silently swap the primary analysis to it.
    """
    condition = condition.upper()

    if condition == "DIFF":
        light = _load_raw_volume(patient_row, "LIGHT", variant)
        dark = _load_raw_volume(patient_row, "DARK", variant)
        if light.shape != dark.shape:
            if strict_slice_match:
                raise AnalyzeReadError(
                    f"LIGHT shape {light.shape} != DARK shape {dark.shape} for "
                    f"{patient_row.get('patient_id', '?')} — cannot compute a "
                    f"differential; skipping this patient. Pass "
                    f"strict_slice_match=False for the robustness-variant "
                    f"behavior that truncates to shared slices instead."
                )
            if light.shape[1:] != dark.shape[1:]:
                raise AnalyzeReadError(
                    f"LIGHT/DARK differ in height/width ({light.shape[1:]} vs "
                    f"{dark.shape[1:]}) for {patient_row.get('patient_id', '?')}, "
                    f"not just slice count — truncation can't fix this; skipping."
                )
            n_shared = min(light.shape[0], dark.shape[0])
            light, dark = light[:n_shared], dark[:n_shared]
        diff = light - dark
        d_min, d_max = diff.min(), diff.max()
        return (diff - d_min) / (d_max - d_min + 1e-8)

    if condition not in ("LIGHT", "DARK"):
        raise ValueError(f"condition must be 'LIGHT', 'DARK', or 'DIFF', got {condition}")

    raw = _load_raw_volume(patient_row, condition, variant)
    v_min, v_max = raw.min(), raw.max()
    return (raw - v_min) / (v_max - v_min + 1e-8)


def _resize_slice(image: np.ndarray, target_size: int) -> np.ndarray:
    """Resize one 2D slice to (target_size, target_size) via PIL. Forces a
    square output regardless of the source aspect ratio — real Bissig
    slices are ~90 (height) x 2851 (width), so this compresses width
    ~22x while stretching height ~1.4x at the default 128x128. Kept as
    the original, unchanged default; see
    _resize_slice_preserve_aspect/compute_aspect_preserving_shape below
    for the non-distorting alternative."""
    from PIL import Image

    img_uint8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    resized = Image.fromarray(img_uint8).resize((target_size, target_size), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _resize_slice_preserve_aspect(image: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
    """Resize one 2D slice to exactly (target_height, target_width) via
    PIL — same as _resize_slice but takes explicit height/width instead
    of forcing a square, so a source aspect ratio far from 1:1 (e.g. real
    Bissig's ~90:2851) isn't distorted. Pair with
    compute_aspect_preserving_shape to derive a non-distorting
    target_height/target_width from a pixel budget rather than picking
    one by hand."""
    from PIL import Image

    img_uint8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    # PIL's Image.resize takes (width, height) — the reverse of this
    # codebase's (H, W) array-shape convention used everywhere else — so
    # the swap here is deliberate, not a bug.
    resized = Image.fromarray(img_uint8).resize((target_width, target_height), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def compute_aspect_preserving_shape(
    source_height: int, source_width: int, target_pixel_budget: int
) -> tuple[int, int]:
    """
    Return a (height, width) that preserves the source's true aspect
    ratio (width/height) while spending at most target_pixel_budget total
    pixels — e.g. at budget 128*128=16384 and real Bissig's confirmed
    90x2851 source, returns roughly (22, 696): height and width both
    shrink from the naive 128x128 square, but their RATIO stays close to
    the source's ~31.7:1, instead of being forced to 1:1.

    Both dimensions are floored (not rounded) after the initial
    sqrt(budget/aspect_ratio) computation, then shrunk further one step
    at a time if needed — this guarantees the result never exceeds
    target_pixel_budget, at the cost of sometimes using a little less of
    the budget than requested, which is the safer failure direction for a
    "budget" (never over, occasionally a bit under).
    """
    if source_height <= 0 or source_width <= 0:
        raise ValueError(
            f"source_height/source_width must be positive, got ({source_height}, {source_width})"
        )
    if target_pixel_budget <= 0:
        raise ValueError(f"target_pixel_budget must be positive, got {target_pixel_budget}")

    aspect_ratio = source_width / source_height  # preserve width:height
    height = max(1, int((target_pixel_budget / aspect_ratio) ** 0.5))
    width = max(1, int(height * aspect_ratio))

    while height * width > target_pixel_budget and min(height, width) > 1:
        if height >= width:
            height -= 1
        else:
            width -= 1

    return height, width


def build_real_bissig_cohort(
    raw_dir: Path = BISSIG_RAW_DIR,
    condition: str = "LIGHT",
    variant: str = "flat_normed",
    image_size: int | tuple[int, int] = 128,
    strict_slice_match: bool = True,
) -> tuple[np.ndarray, np.ndarray, "pd.DataFrame"]:
    """
    Build the real, non-synthetic training cohort: load every primary-group
    (AD/HC) patient's volume, resize each slice to a common shape, and
    stack. Returns (images, labels, manifest) where images has shape
    (N_patients, n_slices, H, W) — matching what
    `data.synthetic.synthetic_image_cohort(modality="oct")` returns, so
    this drops directly into `preprocessing.slices_to_2d_dataset` and
    `pipeline/train_retina_model.py` exactly like the synthetic path does.

    image_size: an int (original behavior, unchanged — every slice forced
    into a (image_size, image_size) SQUARE, distorting any source aspect
    ratio far from 1:1) OR a (height, width) tuple (every slice resized to
    that exact shape via _resize_slice_preserve_aspect, without forcing
    square — pair with compute_aspect_preserving_shape to pick a
    non-distorting height/width from a pixel budget).

    strict_slice_match: passed through to load_patient_volume for
    condition="DIFF" — see that function's docstring. Has no effect for
    condition in {LIGHT, DARK}.

    NOTE: different patients may have a different real n_slices (dim[3]
    varied per file in the real archive — AD057 had 5). Volumes are
    truncated/padded to a common slice count (the minimum seen across the
    loaded cohort) so they can be stacked into one array; this is printed
    so it's never silently invisible.
    """
    manifest = build_bissig_manifest(raw_dir=raw_dir, include_excluded_groups=False)

    raw_volumes, keep_rows = [], []
    for _, row in manifest.iterrows():
        try:
            vol = load_patient_volume(row, condition=condition, variant=variant, strict_slice_match=strict_slice_match)
            raw_volumes.append(vol)
            keep_rows.append(row)
        except AnalyzeReadError as e:
            print(f"[build_real_bissig_cohort] SKIPPING {row['patient_id']}: {e}")

    if not raw_volumes:
        raise ManifestBuildError(
            "Every patient failed to load — check condition/variant filename "
            "assumptions against `ls` output for one real patient folder."
        )

    n_slices_seen = sorted({v.shape[0] for v in raw_volumes})
    common_n_slices = min(n_slices_seen)
    if len(n_slices_seen) > 1:
        print(f"[build_real_bissig_cohort] Slice counts vary across patients "
              f"({n_slices_seen}) — truncating all to {common_n_slices} slices "
              f"so they can be stacked into one array.")

    if isinstance(image_size, tuple):
        target_height, target_width = image_size
        resize_slice = lambda sl: _resize_slice_preserve_aspect(sl, target_height, target_width)  # noqa: E731
    else:
        resize_slice = lambda sl: _resize_slice(sl, image_size)  # noqa: E731

    images = np.stack([
        np.stack([resize_slice(vol[s]) for s in range(common_n_slices)])
        for vol in raw_volumes
    ])
    labels = np.array([row["label"] for row in keep_rows])
    kept_manifest = pd.DataFrame(keep_rows).reset_index(drop=True)

    n_loaded, n_total = len(raw_volumes), len(manifest)
    if n_loaded < n_total:
        print(f"[build_real_bissig_cohort] Loaded {n_loaded}/{n_total} patients "
              f"({n_total - n_loaded} skipped — see messages above).")

    return images, labels, kept_manifest
