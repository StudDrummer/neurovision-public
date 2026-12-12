"""
Reader for the REAL He et al. (2019) MS-OCT dataset ("OCT Manual
Delineations", Data in Brief 22:601-604, doi:10.1016/j.dib.2018.12.073).

CONFIRMED REAL FORMAT: Heidelberg Spectralis proprietary .vol (macula cube
scans). Unlike Bissig's ANALYZE 7.5 headers (data/oct_reader.py), .vol is
proprietary and undocumented — there is no public spec to hand-roll a
byte-level parser against and verify it correctly. This reader uses eyepy
(pip install eyepy), a real, community-vetted .vol reader validated by use
in a published peer-reviewed tool (OCTolyzer).

DEPENDENCY PIN (confirmed directly, 2026-08-11): eyepy 0.20.0 requires
construct-typing>=0.7.0 per its own metadata, but its actual code is
INCOMPATIBLE with construct-typing>=0.8.0 (`import eyepy` raises
`DataclassFieldError` from e2e_format.py's Chunk dataclass). Pin
construct-typing==0.7.0 — see requirements.txt.

CONFIRMED REAL DATA (2026-08-11, all 35 real .vol files under
vol/, not a sample): every file decodes via `eyepy.import_heyex_vol(path)`
to `.data` of shape (49, 496, 1024) — (n_bscans, height, width) — dtype
uint8, values in [0, 255]. Same shape and dtype across the full archive
(single-site, single-protocol acquisition), so no truncation-to-common-
slice-count logic is actually exercised on this dataset, unlike Bissig —
kept anyway for defensive symmetry with build_real_bissig_cohort, in case
a future append to this archive isn't as uniform.

CONFIRMED REAL FOLDER STRUCTURE:
    <raw_dir>/vol/{hc,ms}##_spectralis_macula_v1_s1_R.vol   (35 files:
        14 hc## = healthy control, 21 ms## = MS patient; every filename
        ends in _R — right eye only, matching demographics.csv's Eye=OD
        for all 35 rows)
    <raw_dir>/delineation/{hc,ms}##_spectralis_macula_v1_s1_R.mat
        (manual expert layer delineations — 35 files, stems match vol/ 1:1)
    <raw_dir>/demographics-2018_June_29.csv (columns: ID, Age, Gender,
        Eye, Diagnosis)

CONFIRMED REAL DELINEATION FORMAT (2026-08-11, checked across all 35 real
.mat files, not a sample): two distinct on-disk layouts coexist in this
archive —
    - 32 files store a MATLAB variable `control_pts`, shape (49, 11)
      object array. Each cell holds a *sparse* (21, 2) array of (x, y)
      pixel control points spanning the full B-scan width (x: 1..1024).
      Confirmed IDENTICAL empty-column pattern across all 32 files:
      columns 2 and 10 (0-indexed) are always empty — 9 of the 11 slots
      are populated.
    - 3 files (ms14, ms16, ms17) instead store `bd_pts`, shape
      (1024, 49, 9) — already a *dense* per-column boundary y-coordinate,
      one row per A-scan column, no interpolation needed. This directly
      confirms the "11 slots, 9 populated" pattern from the other format:
      bd_pts has exactly 9 surfaces, matching control_pts' 9 non-empty
      columns index-for-index (populated columns [0,1,3,4,5,6,7,8,9] of
      the 11-slot layout map onto bd_pts' compact indices [0..8]).

CONFIRMED REAL SURFACE/LAYER NAMES: cross-checked against the dataset's
own documentation (He et al. 2019 describe "nine surfaces" separating
"RNFL; GCL combined with IPL; INL; OPL; ONL; IS; OS; RPE", with ILM, ELM,
and Bruch's Membrane (BM) as the other three named surfaces) — this
independently explains the empty-column pattern above: column 2 would
have been a GCL/IPL split that this dataset never delineates (GCL and IPL
are only ever given COMBINED, as "GCIP" — consistent with real MS-OCT
clinical literature, e.g. the APOSTEL OCT consensus, which reports GCIP
rather than GCL alone because the GCL/IPL boundary isn't reliably
segmentable), and column 10 is simply unused (nothing beyond BM). See
SURFACE_NAMES/LAYER_NAMES below for the resulting order. Internally
consistent with real data too: per-layer mean thickness computed from
these boundaries (see compute_layer_thicknesses_um) lands in
physiologically plausible ranges (RNFL ~29-56 um, GCIP ~51-67 um, ONL
~33-67 um across a 6-patient spot-check) — not proof, but a real
cross-check against known retinal anatomy, not just a citation.

Axial pixel spacing (3.9 um/pixel) is the Spectralis macula-cube protocol
value reported by the same source (49 B-scans, 496x1024 each, B-scan
spacing 123.6 um, lateral 5.8 um) — matches the confirmed real (49, 496,
1024) volume shape from _read_vol exactly, so thickness-in-microns here
uses that value, not an assumption.

CONFIRMED REAL DATA-QUALITY ISSUE in demographics-2018_June_29.csv,
INVESTIGATED AT THE RAW-BYTES LEVEL (2026-08-12, `xxd`/`cat -A` on the
actual file, not just pandas' parsed view): this is a genuine defect in
the SOURCE file, not a parsing bug in this loader or in pandas. The raw
bytes show 9 REAL, SEPARATE data rows for hc01-hc09 — each with its own
distinct Age/Gender/Eye/Diagnosis (9 different real-looking ages:
19.99-55.42) — but the ID FIELD ITSELF is the literal 3-byte ASCII string
"hc0" (no hidden/non-ASCII/truncated-digit characters at all; confirmed
via a full non-ASCII byte scan of the file) on every one of those 9
rows, identical each time. So: the demographic DATA for these 9 patients
genuinely exists in the file — it just can't be linked back to which
specific hc01..hc09 it belongs to, because that link was never written.
Two different consequences follow, and this loader/its callers keep them
separate rather than collapsing them into one blanket "missing" verdict:
  - PATIENT-LEVEL analyses (an (age, GCIP-thickness) pair for a SPECIFIC
    patient — see pipeline/run_ms_oct_confounder_check.py's age-adjusted
    GCIP check) genuinely cannot use these 9 people — there is no
    recoverable per-patient link, and guessing a row-order mapping would
    be exactly the kind of unverifiable guess this project avoids. This
    is where age/gender legitimately stay NaN per-patient (see
    build_ms_oct_manifest below).
  - GROUP-LEVEL analyses (does the HC group's age/gender distribution
    differ from the MS group's — no per-patient linkage needed, only
    "this row is Diagnosis==CONTROL") CAN legitimately use all 9 rows'
    real values, since Diagnosis is unambiguous per row even though ID
    isn't. See load_demographics_by_diagnosis_group below — used by
    run_ms_oct_confounder_check.py's age/gender group-comparison step
    for the full N=14 HC / N=21 MS, not the patient-linked N=5/N=21
    subset used for the age-ADJUSTED (per-patient) GCIP check.
Diagnosis label counts still cross-check exactly against the vol/ file
counts (14 CONTROL rows == 14 hc## files, 21 MS rows == 21 ms## files),
which is what group/label for MODELING actually relies on — that always
comes from the filename prefix, never from the CSV either way.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

from neurovision.config import MS_OCT_RAW_DIR

GROUP_PREFIX_MAP = {"hc": "HC", "ms": "MS"}
PATIENT_ID_RE = re.compile(r"^(hc|ms)(\d+)_", re.IGNORECASE)

# IDs unambiguous in the real demographics CSV (everything except the
# hc01-hc09 -> "hc0" collision described in the module docstring).
_AMBIGUOUS_DEMOGRAPHICS_IDS = {f"hc{i:02d}" for i in range(1, 10)}

# The 9 real surfaces, innermost (vitreous side) to outermost (choroid
# side) — confirmed order, see module docstring.
SURFACE_NAMES = ["ILM", "RNFL_GCIP", "GCIP_INL", "INL_OPL", "OPL_ONL", "ELM", "IS_OS", "OS_RPE", "BM"]
# The 8 layers BETWEEN consecutive surfaces above. GCIP = GCL+IPL
# combined — this dataset never delineates GCL and IPL separately (see
# module docstring), so there is no "GCL-only" thickness available here.
LAYER_NAMES = ["RNFL", "GCIP", "INL", "OPL", "ONL", "IS", "OS", "RPE"]

# In the sparse control_pts (49, 11) layout, these are the 9 populated
# column indices (0-indexed), in surface order — columns 2 and 10 are
# always empty (confirmed across all 32 real files using this layout).
_CONTROL_PTS_REAL_COLUMNS = [0, 1, 3, 4, 5, 6, 7, 8, 9]

# Spectralis macula-cube protocol axial pixel spacing (um/pixel) for this
# dataset's confirmed real acquisition (49 B-scans, 496x1024) — see
# module docstring for the source.
AXIAL_RESOLUTION_UM = 3.9

B_SCAN_WIDTH = 1024


class ManifestBuildError(RuntimeError):
    pass


class VolReadError(RuntimeError):
    pass


class DelineationReadError(RuntimeError):
    pass


def _read_vol(vol_path: Path) -> np.ndarray:
    """Thin wrapper around eyepy so tests can monkeypatch this one function
    instead of needing real (proprietary, undocumented) .vol bytes. Returns
    the raw B-scan stack: shape (n_bscans, height, width), dtype uint8,
    values in [0, 255] — the confirmed real shape for this dataset."""
    try:
        import eyepy as ep
    except ImportError as e:
        raise VolReadError(
            "eyepy is not importable. `pip install eyepy` and make sure "
            "construct-typing==0.7.0 is installed (construct-typing>=0.8.0 "
            "breaks eyepy's import — see this module's docstring and "
            "requirements.txt)."
        ) from e

    try:
        ev = ep.import_heyex_vol(Path(vol_path))
    except Exception as e:
        raise VolReadError(f"eyepy failed to read {vol_path}: {e}") from e
    return ev.data


def load_patient_volume(vol_path: Path) -> np.ndarray:
    """
    Load one patient's raw B-scan volume as normalized float32 in [0, 1],
    AT NATIVE RESOLUTION (n_bscans, height, width) — no resize, unlike
    build_real_ms_oct_cohort which resizes for CNN input. Mirrors
    oct_reader.load_patient_volume's naming/contract for the Bissig
    dataset. Uses a fixed /255.0 scale (see build_real_ms_oct_cohort's
    docstring for why fixed beats per-volume min-max here: eyepy's .data
    is confirmed uint8 in [0, 255] for every real file in this archive).
    """
    return _read_vol(vol_path).astype(np.float32) / 255.0


def _read_mat(mat_path: Path) -> dict:
    """Thin wrapper around scipy.io.loadmat so tests can monkeypatch this
    one function with a fake control_pts/bd_pts dict instead of needing
    real .mat bytes."""
    try:
        return sio.loadmat(Path(mat_path), simplify_cells=False)
    except Exception as e:
        raise DelineationReadError(f"scipy.io.loadmat failed to read {mat_path}: {e}") from e


def load_patient_delineation(mat_path: Path) -> np.ndarray:
    """
    Load one patient's expert manual layer delineation as a dense array of
    shape (n_bscans, B_SCAN_WIDTH, 9) — y-pixel depth of each of the 9
    real surfaces (see SURFACE_NAMES) at every A-scan column of every
    B-scan. Transparently handles both real on-disk formats confirmed in
    this archive (see module docstring):
      - `bd_pts` (3 files): already dense, just reordered.
      - `control_pts` (32 files): sparse (21, 2) (x, y) control points per
        B-scan per surface, linearly interpolated to every integer column
        1..B_SCAN_WIDTH (control points span the full width in every real
        file checked — x runs 1 to 1024 — so this is interpolation, never
        extrapolation).
    """
    mat = _read_mat(mat_path)
    if "bd_pts" in mat:
        bd = mat["bd_pts"]  # (B_SCAN_WIDTH, n_bscans, 9)
        if bd.shape[0] != B_SCAN_WIDTH or bd.shape[2] != len(SURFACE_NAMES):
            raise DelineationReadError(
                f"{mat_path}: bd_pts has unexpected shape {bd.shape}, expected "
                f"({B_SCAN_WIDTH}, n_bscans, {len(SURFACE_NAMES)})."
            )
        return np.transpose(bd, (1, 0, 2)).astype(np.float64)

    if "control_pts" in mat:
        cp = mat["control_pts"]  # (n_bscans, 11), object array of (21,2) point sets
        n_bscans = cp.shape[0]
        empty_cols = tuple(j for j in range(cp.shape[1]) if all(cp[i, j].size == 0 for i in range(n_bscans)))
        if set(empty_cols) != {2, 10}:
            raise DelineationReadError(
                f"{mat_path}: control_pts empty-column pattern is {empty_cols}, expected "
                f"(2, 10) — this file may use a different surface layout than the rest "
                f"of the archive. Inspect it before trusting the SURFACE_NAMES mapping."
            )
        dense = np.full((n_bscans, B_SCAN_WIDTH, len(SURFACE_NAMES)), np.nan)
        x_grid = np.arange(1, B_SCAN_WIDTH + 1)
        for b in range(n_bscans):
            for surface_idx, col in enumerate(_CONTROL_PTS_REAL_COLUMNS):
                pts = cp[b, col]
                dense[b, :, surface_idx] = np.interp(x_grid, pts[:, 0], pts[:, 1])
        return dense

    raise DelineationReadError(
        f"{mat_path}: neither 'control_pts' nor 'bd_pts' found (keys={sorted(k for k in mat if not k.startswith('__'))})."
    )


def compute_layer_thicknesses_um(delineation: np.ndarray) -> dict[str, float]:
    """
    delineation: (n_bscans, B_SCAN_WIDTH, 9) from load_patient_delineation.
    Returns {layer_name: mean thickness in microns}, averaged over every
    B-scan and every A-scan column — one scalar per layer per patient,
    the same "single mean scalar per patient" convention
    models.retinal_features.extract_oct_layer_proxy_features uses.
    """
    thickness_px = np.diff(delineation, axis=2)  # (n_bscans, B_SCAN_WIDTH, 8)
    mean_thickness_px = np.nanmean(thickness_px, axis=(0, 1))
    return {name: float(px * AXIAL_RESOLUTION_UM) for name, px in zip(LAYER_NAMES, mean_thickness_px)}


def _load_demographics(csv_path: Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise ManifestBuildError(f"Demographics CSV not found at {csv_path}.")
    return pd.read_csv(csv_path)


_DIAGNOSIS_TO_GROUP = {"CONTROL": "HC", "MS": "MS"}


def load_demographics_by_diagnosis_group(raw_dir: Path = MS_OCT_RAW_DIR) -> pd.DataFrame:
    """
    Every demographics.csv row (all 35, including the 9 hc01-hc09 rows
    whose ID collapsed to "hc0" — see module docstring), grouped ONLY by
    Diagnosis, with a `group` column (HC/MS). Unlike build_ms_oct_manifest
    (which merges age/gender onto individual patient_id rows and must
    leave the 9 ambiguous-ID patients as NaN, since there's no way to know
    WHICH of hc01..hc09 a given row is), this function never needs
    per-patient identity — Diagnosis is unambiguous on every row even
    though ID isn't — so it's the correct source for GROUP-level
    comparisons (e.g. "does HC age differ from MS age") that don't need
    to pair age with any other per-patient measurement.
    """
    demo_path = Path(raw_dir) / "demographics-2018_June_29.csv"
    demo_df = _load_demographics(demo_path)
    demo_df = demo_df.copy()
    demo_df["group"] = demo_df["Diagnosis"].map(_DIAGNOSIS_TO_GROUP)
    unmapped = demo_df["group"].isna()
    if unmapped.any():
        raise ManifestBuildError(
            f"Unexpected Diagnosis value(s) in {demo_path}: {sorted(demo_df.loc[unmapped, 'Diagnosis'].unique())}. "
            f"Expected only 'CONTROL' or 'MS'."
        )
    return demo_df


def build_ms_oct_manifest(raw_dir: Path = MS_OCT_RAW_DIR) -> pd.DataFrame:
    """
    Find every real .vol file under raw_dir/vol/, classify by the confirmed
    hc##/ms## filename prefix, match its delineation .mat file, and
    best-effort merge demographics.csv. Returns a manifest with one row per
    patient (this dataset has exactly one scan per patient, unlike Bissig's
    LIGHT/DARK pairs).
    """
    raw_dir = Path(raw_dir)
    vol_dir = raw_dir / "vol"
    mat_dir = raw_dir / "delineation"
    demo_path = raw_dir / "demographics-2018_June_29.csv"

    if not vol_dir.exists() or not any(vol_dir.iterdir()):
        raise ManifestBuildError(
            f"{vol_dir} is empty or missing. Expected the real archive layout: "
            f"{raw_dir}/vol/*.vol, {raw_dir}/delineation/*.mat, "
            f"{raw_dir}/demographics-2018_June_29.csv."
        )

    vol_files = sorted(p for p in vol_dir.glob("*.vol") if PATIENT_ID_RE.match(p.name))
    if not vol_files:
        raise ManifestBuildError(
            f"No files matching hc##_*.vol / ms##_*.vol found under {vol_dir}. "
            f"Run `ls {vol_dir}` and compare against this module's docstring."
        )

    demo_by_id: dict[str, pd.Series] = {}
    if demo_path.exists():
        demo_df = _load_demographics(demo_path)
        for pid, group in demo_df.groupby("ID"):
            if pid in _AMBIGUOUS_DEMOGRAPHICS_IDS or len(group) > 1:
                continue  # ambiguous ID (e.g. the hc0 collision) - skip, not guess
            demo_by_id[pid] = group.iloc[0]
    else:
        print(f"[ms_oct_reader] No demographics CSV at {demo_path} — age/gender left unset.")

    rows = []
    for vol_path in vol_files:
        m = PATIENT_ID_RE.match(vol_path.name)
        prefix, num = m.group(1).lower(), m.group(2)
        patient_id = f"{prefix}{num}"
        group = GROUP_PREFIX_MAP[prefix]

        mat_path = mat_dir / f"{vol_path.stem}.mat"
        if not mat_path.exists():
            print(f"[ms_oct_reader] {patient_id}: no matching delineation file "
                  f"at {mat_path} — proceeding without it (not needed for classification).")
            mat_path = None

        demo_row = demo_by_id.get(patient_id)
        rows.append(
            {
                "patient_id": patient_id,
                "group": group,
                "label": 1 if group == "MS" else 0,
                "vol_path": str(vol_path),
                "mat_path": str(mat_path) if mat_path else None,
                "age": float(demo_row["Age"]) if demo_row is not None else np.nan,
                "gender": demo_row["Gender"] if demo_row is not None else None,
            }
        )

    manifest = pd.DataFrame(rows).reset_index(drop=True)

    n_ambiguous = sum(1 for r in rows if r["patient_id"] in _AMBIGUOUS_DEMOGRAPHICS_IDS)
    if n_ambiguous:
        print(
            f"[ms_oct_reader] {n_ambiguous} patients ({sorted(_AMBIGUOUS_DEMOGRAPHICS_IDS & set(manifest['patient_id']))}) "
            f"have PER-PATIENT age/gender=NaN here: demographics-2018_June_29.csv has 9 real, separate rows with "
            f"9 distinct real age/gender values for these patients, but the ID FIELD ITSELF is the literal string "
            f"'hc0' on all 9 (confirmed at the raw-bytes level, not a parsing artifact) — the per-patient LINK is "
            f"genuinely unrecoverable, so it's left unresolved here rather than guessed via row order. Their "
            f"group/label (HC, from the filename) is unaffected. The 9 real age/gender VALUES themselves are not "
            f"lost, though — see load_demographics_by_diagnosis_group() for the group-level (no per-patient link "
            f"needed) use of all 14 real HC rows."
        )

    if demo_path.exists():
        demo_df = _load_demographics(demo_path)
        n_control_csv = int((demo_df["Diagnosis"] == "CONTROL").sum())
        n_ms_csv = int((demo_df["Diagnosis"] == "MS").sum())
        n_hc_files = int((manifest["group"] == "HC").sum())
        n_ms_files = int((manifest["group"] == "MS").sum())
        if n_control_csv != n_hc_files or n_ms_csv != n_ms_files:
            raise ManifestBuildError(
                f"Label cross-check FAILED: demographics.csv has {n_control_csv} CONTROL / "
                f"{n_ms_csv} MS rows, but vol/ has {n_hc_files} hc## / {n_ms_files} ms## files. "
                f"Do not trust filename-derived labels until this is reconciled."
            )

    return manifest


def _resize_slice(image: np.ndarray, target_size: int) -> np.ndarray:
    """Resize one 2D B-scan to (target_size, target_size) via PIL. Real
    source slices are 496 (height) x 1024 (width) — a ~1:2.06 ratio, mild
    enough that a square resize (matching oct_reader._resize_slice's
    convention) doesn't grossly distort it, unlike Bissig's ~1:31.7."""
    from PIL import Image

    img_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    resized = Image.fromarray(img_uint8).resize((target_size, target_size), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def build_real_ms_oct_cohort(
    raw_dir: Path = MS_OCT_RAW_DIR,
    image_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, "pd.DataFrame"]:
    """
    Build the real, non-synthetic MS-OCT cohort: load every patient's
    B-scan volume via eyepy, resize each B-scan to (image_size, image_size),
    and stack. Returns (images, labels, manifest) where images has shape
    (N_patients, n_bscans, H, W) — matching build_real_bissig_cohort's
    contract, so this drops directly into
    preprocessing.slices_to_2d_dataset and pipeline/train_retina_model.py.

    Pixel values are scaled by a fixed /255.0 (not per-volume min-max
    stretch): eyepy's .data is confirmed uint8 in [0, 255] for every real
    file in this archive, a fixed native range, so a fixed linear scale
    keeps absolute intensity comparable across patients — unlike Bissig's
    ANALYZE floats, which have no fixed native range and so are min-max
    normalized per volume in oct_reader.py.
    """
    manifest = build_ms_oct_manifest(raw_dir=raw_dir)

    raw_volumes, keep_rows = [], []
    for _, row in manifest.iterrows():
        try:
            vol = _read_vol(row["vol_path"])
            raw_volumes.append(vol)
            keep_rows.append(row)
        except VolReadError as e:
            print(f"[build_real_ms_oct_cohort] SKIPPING {row['patient_id']}: {e}")

    if not raw_volumes:
        raise ManifestBuildError(
            "Every patient failed to load — check eyepy/construct-typing "
            "versions (see this module's docstring) and re-run."
        )

    n_slices_seen = sorted({v.shape[0] for v in raw_volumes})
    common_n_slices = min(n_slices_seen)
    if len(n_slices_seen) > 1:
        print(f"[build_real_ms_oct_cohort] Slice counts vary across patients "
              f"({n_slices_seen}) — truncating all to {common_n_slices} slices "
              f"so they can be stacked into one array.")

    images = np.stack([
        np.stack([_resize_slice(vol[s], image_size) for s in range(common_n_slices)])
        for vol in raw_volumes
    ])
    labels = np.array([row["label"] for row in keep_rows])
    kept_manifest = pd.DataFrame(keep_rows).reset_index(drop=True)

    n_loaded, n_total = len(raw_volumes), len(manifest)
    if n_loaded < n_total:
        print(f"[build_real_ms_oct_cohort] Loaded {n_loaded}/{n_total} patients "
              f"({n_total - n_loaded} skipped — see messages above).")

    return images, labels, kept_manifest
