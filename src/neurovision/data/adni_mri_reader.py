"""
Reader for real ADNI MRI (MPRAGE T1) DICOM volumes.

HISTORY: an earlier version of this module claimed "verified against
real files" / "CONFIRMED real volume properties ... decoded from an
actual real MPRAGE .nii via nibabel". That was false — no real ADNI MRI
file was ever loaded; the test suite only generated synthetic .nii
fixtures via nibabel and asserted they matched invented numbers. It also
targeted the wrong format: the real ADNI MRI download is DICOM (.dcm),
not NIfTI, so the old `rglob("*.nii")` found nothing against real data.
This version was rewritten against and confirmed directly on the real
download at ~/neurovision_data/adni_mri_v2/ (22 patients, 5,160 .dcm
files) on 2026-08-03.

CONFIRMED real archive structure:
    <raw_dir>/<PTID>/MPRAGE/<date_time>/<Image_ID>/<many .dcm files>
        PTID: ADNI's real subject ID, "<SiteID>_S_<SubjectID>" (e.g.
              "999_S_0001") — parsed directly from THIS folder level, not
              from the filename. RID in ADNIMERGE is the numeric
              SubjectID with leading zeros stripped (0907 -> 907) — see
              _ptid_to_patient_id.
        MPRAGE: scan/sequence type — this reader only handles MPRAGE
                (T1-weighted structural).
        date_time: one folder per acquisition, timestamp-named (e.g.
                   "2006-09-11_11_38_13.0"); a patient with more than one
                   MPRAGE scan has more than one of these.
        Image_ID: ADNI's per-image identifier folder ("I######"),
                  containing one .dcm file PER SLICE (~100-200 files
                  observed), not a single volume file — unlike a NIfTI
                  conversion, a whole directory is one scan.

CONFIRMED real per-slice DICOM properties (sampled across 10+
patients/series in the real download above):
    Rows/Columns: vary by site/protocol — 256x256 and 192x192 both seen.
                  NOT a fixed shape; never hard-code one.
    n_slices per series: also varies (160 and 170 both seen).
    PixelSpacing: varies (1.0x1.0mm and 1.25x1.25mm both seen).
    SliceThickness: ~1.2mm in every series sampled.
    stored pixel dtype: uint16 (unsigned) — NOT int16 as the old,
                        unverified docstring claimed.
    RescaleSlope: varies by series (~2.85-4.40 observed) and is NOT
                  always 1.0 — MUST be applied (with RescaleIntercept,
                  observed always 0.0) to get true intensities. The old
                  version never applied this at all, since it never
                  loaded real DICOM in the first place.
    InstanceNumber: unique, contiguous 1..n_slices per series in every
                    case checked — used here (via _order_slices) to sort
                    slices back into correct spatial order. NOT assumed
                    to always hold on every possible real download,
                    though: if InstanceNumber is ever missing, non-
                    numeric, or duplicated on some file, _order_slices
                    falls back to the standard DICOM approach
                    (ImagePositionPatient projected onto the
                    ImageOrientationPatient slice-normal) instead of
                    silently guessing an order, and raises
                    AdniMriReadError if neither key is usable.
    real intensity range after rescale: varies by scan (up to ~1500+
                    observed), NOT the fixed "0-1131" the old docstring
                    claimed.

Three representative 2D slices are extracted per volume — central
axial, sagittal, coronal — each independently normalized to [0,1] via
the same normalize_volume pattern already in preprocessing.py, then
resized to a common square shape (since axial/sagittal/coronal native
shapes differ). The result matches oct_reader.build_real_bissig_cohort's
(N_patients, n_slices, H, W) contract exactly (n_slices=3 here), so this
drops into preprocessing.slices_to_2d_dataset / the same
patient-grouped-split pipeline unchanged.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from PIL import Image

from neurovision.data.adni_loader import build_conversion_outcome, load_adnimerge
from neurovision.data.preprocessing import normalize_volume

PTID_RE = re.compile(r"^\d+_S_(\d+)$")


class AdniMriReadError(RuntimeError):
    pass


def _ptid_to_patient_id(ptid: str) -> int:
    """PTID's real format is '<SiteID>_S_<SubjectID>' (e.g. '999_S_0001')
    — RID in ADNIMERGE is the numeric SubjectID with leading zeros
    stripped (0225 -> 225), which is what lets an MRI-derived patient_id
    join directly onto adni_loader's ADNIMERGE-derived patient_id."""
    match = PTID_RE.match(ptid)
    if not match:
        raise AdniMriReadError(
            f"'{ptid}' does not match ADNI's real PTID format "
            f"'<SiteID>_S_<SubjectID>' (e.g. '999_S_0001'). Check the "
            f"folder name against a real ADNI MRI download and, if the "
            f"format genuinely differs, update PTID_RE in adni_mri_reader.py."
        )
    return int(match.group(1))


def build_adni_mri_manifest(raw_dir: Path) -> pd.DataFrame:
    """
    Recursively find every MPRAGE DICOM series under raw_dir, matching
    <raw_dir>/<PTID>/MPRAGE/<date_time>/<Image_ID>/<many .dcm files>
    (confirmed against a real ADNI MRI download — see module docstring),
    and return one row per PATIENT (not per scan), with `path` pointing
    at the Image_ID directory (the whole series), not a single file:
    when a patient has more than one MPRAGE acquisition, the earliest by
    date_time folder name wins — ADNI's date_time folders sort
    lexicographically as chronological (e.g. "2011-06-02_08_14_32.0"),
    the same "prefer baseline" precedent as
    adni_loader.merge_medical_history_and_vitals's VITALS baseline-visit
    selection.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists() or not any(raw_dir.iterdir()):
        raise AdniMriReadError(
            f"{raw_dir} is empty. Place real ADNI MRI downloads here first "
            f"(see docs/DATA_ACQUISITION.md) — expected structure "
            f"<raw_dir>/<PTID>/MPRAGE/<date_time>/<Image_ID>/<many .dcm files>."
        )

    dcm_paths = sorted(raw_dir.rglob("*.dcm"))
    if not dcm_paths:
        raise AdniMriReadError(
            f"No .dcm files found anywhere under {raw_dir}. Run "
            f"`find {raw_dir} -iname '*.dcm'` and compare against this "
            f"file's docstring."
        )

    image_dirs = sorted({p.parent for p in dcm_paths})
    rows = []
    for image_dir in image_dirs:
        parts = image_dir.relative_to(raw_dir).parts
        if len(parts) != 4 or parts[1] != "MPRAGE":
            raise AdniMriReadError(
                f"{image_dir} does not match the expected structure "
                f"<raw_dir>/<PTID>/MPRAGE/<date_time>/<Image_ID>/ "
                f"(got path parts {parts}). Compare against a real ADNI MRI "
                f"download and update this reader if the layout differs."
            )
        ptid, date_time, image_id = parts[0], parts[2], parts[3]
        rows.append(
            {
                "patient_id": _ptid_to_patient_id(ptid),
                "ptid": ptid,
                "date_time": date_time,
                "image_id": image_id,
                "path": str(image_dir),
            }
        )

    manifest = pd.DataFrame(rows)
    manifest = (
        manifest.sort_values(["patient_id", "date_time"])
        .drop_duplicates(subset="patient_id", keep="first")
        .reset_index(drop=True)
    )
    return manifest


def _instance_numbers_or_none(datasets: list) -> list[int] | None:
    """Return one int InstanceNumber per dataset, IF every dataset has
    one, it parses as an int, and they're all unique across the series.
    Otherwise return None so the caller falls back to position-based
    ordering rather than sorting on an untrustworthy key (missing or
    duplicate InstanceNumber must never silently produce an assumed
    order)."""
    numbers = []
    for ds in datasets:
        value = getattr(ds, "InstanceNumber", None)
        if value is None:
            return None
        try:
            numbers.append(int(value))
        except (TypeError, ValueError):
            return None
    if len(set(numbers)) != len(numbers):
        return None
    return numbers


def _slice_normal_projections_or_none(datasets: list) -> list[float] | None:
    """Standard DICOM fallback slice ordering, used when InstanceNumber
    can't be trusted: project each slice's ImagePositionPatient onto the
    series' slice-normal direction (the cross product of the row/column
    direction cosines in ImageOrientationPatient). Returns one scalar per
    dataset, or None if any required tag is missing/malformed on any
    file."""
    projections = []
    for ds in datasets:
        orientation = getattr(ds, "ImageOrientationPatient", None)
        position = getattr(ds, "ImagePositionPatient", None)
        if orientation is None or position is None or len(orientation) != 6 or len(position) != 3:
            return None
        try:
            row_dir = np.array([float(v) for v in orientation[0:3]])
            col_dir = np.array([float(v) for v in orientation[3:6]])
            pos = np.array([float(v) for v in position])
        except (TypeError, ValueError):
            return None
        normal = np.cross(row_dir, col_dir)
        projections.append(float(np.dot(normal, pos)))
    return projections


def _order_slices(datasets: list, image_dir: Path) -> list:
    """Sort a DICOM series into spatial order. InstanceNumber is used
    when every file has one, parses as an int, and they're all unique
    (confirmed real: this held for every series checked against a real
    ADNI download — see module docstring). If InstanceNumber is missing,
    non-numeric, or duplicated on any file, falls back to the standard
    DICOM approach (ImagePositionPatient projected onto the
    ImageOrientationPatient slice-normal). If neither key is usable,
    raises rather than proceeding with an assumed order."""
    keys = _instance_numbers_or_none(datasets)
    if keys is None:
        keys = _slice_normal_projections_or_none(datasets)
    if keys is None:
        raise AdniMriReadError(
            f"{image_dir}: cannot determine a reliable slice order — "
            f"InstanceNumber is missing, non-numeric, or duplicated across "
            f"files, and the standard fallback (ImagePositionPatient "
            f"projected onto the ImageOrientationPatient slice-normal) is "
            f"also missing or malformed on at least one file. Refusing to "
            f"proceed with an assumed order."
        )
    order = sorted(range(len(datasets)), key=lambda i: keys[i])
    return [datasets[i] for i in order]


def load_mri_volume(image_dir: Path) -> np.ndarray:
    """
    Load one MPRAGE DICOM series — a directory of .dcm slice files, one
    per slice (confirmed real: ~100-200 files per Image_ID folder, NOT a
    single volume file) — via pydicom. Slices are ordered by
    _order_slices: InstanceNumber when it's present, numeric, and unique
    across the series (confirmed real: true for every series checked
    against a real ADNI download); otherwise the standard
    ImagePositionPatient/slice-normal fallback; otherwise an explicit
    error rather than an assumed order. RescaleSlope/RescaleIntercept
    (confirmed to vary by scan — see module docstring) are applied so
    the returned array holds true intensities, not raw stored integers.
    Shape/dtype are not enforced beyond "3D volume with consistent
    per-slice dimensions", since real ADNI scans vary by site/protocol
    (confirmed: both 256x256 and 192x192 seen).
    """
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise AdniMriReadError(f"{image_dir} not found.")

    dcm_paths = sorted(image_dir.glob("*.dcm"))
    if not dcm_paths:
        raise AdniMriReadError(f"No .dcm files found in {image_dir}.")

    datasets = [pydicom.dcmread(p) for p in dcm_paths]
    datasets = _order_slices(datasets, image_dir)

    shapes = {(int(ds.Rows), int(ds.Columns)) for ds in datasets}
    if len(shapes) > 1:
        raise AdniMriReadError(
            f"{image_dir}: inconsistent slice shapes {shapes} within one series."
        )

    slices = []
    for ds in datasets:
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        slices.append(ds.pixel_array.astype(np.float32) * slope + intercept)

    volume = np.stack(slices, axis=-1)
    if volume.ndim != 3:
        raise AdniMriReadError(
            f"{image_dir}: expected a 3D volume, got shape {volume.shape}."
        )
    return volume


def _resize_2d(slice_2d: np.ndarray, image_size: int) -> np.ndarray:
    """Normalize one 2D slice to [0,1] (preprocessing.normalize_volume),
    then resize to (image_size, image_size) via PIL — same
    normalize-then-uint8-quantize-then-resize convention as
    oct_reader._resize_slice, so real MRI and real OCT slices reach the
    downstream pipeline through the same kind of transform."""
    normed = normalize_volume(slice_2d)
    img_uint8 = (np.clip(normed, 0, 1) * 255).astype(np.uint8)
    resized = Image.fromarray(img_uint8).resize((image_size, image_size), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def extract_representative_slices(volume: np.ndarray, image_size: int) -> np.ndarray:
    """
    Extract 3 representative 2D slices from a 3D MRI volume — central
    axial (fixed Z), sagittal (fixed X), coronal (fixed Y) — each
    independently normalized to [0,1] and resized to a common
    (image_size, image_size) square. Returns (3, image_size, image_size)
    float32, in a fixed [axial, sagittal, coronal] order.
    """
    if volume.ndim != 3:
        raise AdniMriReadError(f"Expected a 3D volume, got shape {volume.shape}.")
    x, y, z = volume.shape
    axial = volume[:, :, z // 2]
    sagittal = volume[x // 2, :, :]
    coronal = volume[:, y // 2, :]
    return np.stack([
        _resize_2d(axial, image_size),
        _resize_2d(sagittal, image_size),
        _resize_2d(coronal, image_size),
    ])


def build_real_adni_mri_cohort(
    raw_dir: Path,
    adnimerge_csv_path: Path,
    image_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Build the real, non-synthetic MRI cohort: scan raw_dir for real
    MPRAGE volumes, extract 3 representative slices per patient, and
    cross-check every extracted PTID's derived patient_id against a real
    ADNIMERGE.csv — via adni_loader.build_conversion_outcome, this
    project's one locked definition of converted_to_ad — to attach a
    real label. Returns (images, labels, manifest) with images shape
    (N_patients, 3, image_size, image_size), matching
    oct_reader.build_real_bissig_cohort's (N_patients, n_slices, H, W)
    contract exactly, so this drops into
    preprocessing.slices_to_2d_dataset / the same patient-grouped-split
    pipeline unchanged.

    Patients present in raw_dir but absent from ADNIMERGE (or excluded
    by build_conversion_outcome's baseline-CN/MCI criterion) are skipped
    with a printed message — same "loud, not silent" precedent as
    build_real_bissig_cohort.
    """
    mri_manifest = build_adni_mri_manifest(raw_dir)

    raw = load_adnimerge(adnimerge_csv_path)
    outcome_df = build_conversion_outcome(raw).set_index("patient_id")

    images, labels, kept_rows = [], [], []
    for _, row in mri_manifest.iterrows():
        pid = row["patient_id"]
        if pid not in outcome_df.index:
            print(
                f"[build_real_adni_mri_cohort] SKIPPING patient_id={pid} (ptid={row['ptid']}): "
                f"not found in the ADNIMERGE-derived cohort (absent from ADNIMERGE, or excluded "
                f"by build_conversion_outcome's baseline CN/MCI criterion)."
            )
            continue
        try:
            volume = load_mri_volume(row["path"])
            slices = extract_representative_slices(volume, image_size=image_size)
        except AdniMriReadError as e:
            print(f"[build_real_adni_mri_cohort] SKIPPING patient_id={pid}: {e}")
            continue
        images.append(slices)
        labels.append(int(outcome_df.loc[pid, "converted_to_ad"]))
        kept_rows.append(row)

    if not images:
        raise AdniMriReadError(
            "Every patient failed to load or cross-reference against ADNIMERGE — "
            "check raw_dir/adnimerge_csv_path and the messages above."
        )

    images = np.stack(images)
    labels = np.array(labels)
    manifest = pd.DataFrame(kept_rows).reset_index(drop=True)

    n_loaded, n_total = len(images), len(mri_manifest)
    if n_loaded < n_total:
        print(
            f"[build_real_adni_mri_cohort] Loaded {n_loaded}/{n_total} patients "
            f"({n_total - n_loaded} skipped — see messages above)."
        )

    return images, labels, manifest
