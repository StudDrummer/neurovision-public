"""
Reader for the per-patient .xlsx thickness-profile files in the real
Bissig et al. (2020) OCT dataset (Dryad, doi:10.5061/dryad.msbcc2ftc).

CONFIRMED REAL LAYOUT: checked directly against AD057.xlsx, then AD362,
AD387, AD414 to confirm the same layout holds before generalizing, then
cross-checked against every one of the 45 real .xlsx files under the
archive (2026-07-XX) to catch any patient that differs up front rather
than discovering it later mid-pipeline. One sheet, 'BRIGHT':

  - Row 1: section headers ("DARK 500 microns to 2750 microns" in col A,
    "LIGHT 500 microns to 2750 microns" in col K) -- markers only, not parsed.
  - Row 2: col A = "<internal_id>_DARK", col K = "<internal_id>_LIGHT",
    with 1..5 in B:F / L:P labeling the 5 repeated B-scans. <internal_id>
    is read directly off this row rather than assumed to equal the
    patient's folder name, since it does NOT always match (AD443's file
    is internally "AD433", AQ599's is internally "AQ559") -- the same
    real archive quirk oct_reader.py's `_detect_internal_id` handles for
    the ANALYZE files.
  - Row 3: 'angle' (per-scan acquisition angle) -- not extracted here,
    not needed by anything that consumes this loader.
  - Row 4: 'whole' (whole-retina thickness), row 5: 'RPEtoOLM', row 6:
    'RNFL' -- one raw value per repeated scan in B:F (DARK) / L:P
    (LIGHT). We average these 5 raw values ourselves rather than reading
    the existing =AVERAGE()/=STDEV() formula cells (columns H/I for DARK,
    R/S for LIGHT): openpyxl returns the formula STRING for a formula
    cell, not its computed value, unless the workbook was last saved by
    Excel with cached results present -- computing from the raw cells
    sidesteps that entirely.
  - Rows 7-96 (90 rows): CORRECTED 2026-09-14 -- this was previously
    documented (and named in code as `profile_dark`/`profile_light`) as "a
    fine-grained spatial thickness profile". That was wrong. Checked
    directly against the archive's own data dictionary -- the loose pooled
    export "PROFILE_DATA_for_Dryad_Experiments_1_3_4.xlsx", sheet
    'COLUMN_INFO' -- column names `neg3p75`, `zero0p0`, ... `pos107p50`
    are documented there as "Reflectivity at X%Depth", i.e. rows 7-96 are
    an axial REFLECTIVITY-vs-normalized-depth curve (like a single
    average A-scan intensity profile), not a thickness measurement at
    all. Column A of these rows holds the %-depth position, in fixed
    1.25% steps from -3.75% to +107.5% (90 points) -- confirmed identical
    across all 31 real AD/CO/AQ patient files (the primary+AQ cohort), not
    just spot-checked.
    The same COLUMN_INFO sheet documents `THICK_WHOLE` as "the average
    thickness of the retina (measured from the retina/vitreous border to
    the center of the RPE band)" -- i.e. `whole` spans depth 0% (ILM) to
    depth 100% (RPE band center) BY DEFINITION. This is confirmed against
    real data, not just inferred from the wording: in every real profile
    checked, the reflectivity curve's global maximum (the RPE band, the
    single brightest structure in the retina) lands within a fraction of
    a percent of depth=100.00% exactly. `estimate_gcipl_thickness()`
    below uses this same 0%/100% calibration, anchored by the real
    `whole`/`RNFL`/`RPEtoOLM` scalars, to locate the GC-IPL layer boundary
    within this reflectivity curve.
    profile_dark/profile_light keep their existing field names (several
    pipeline scripts already key off them) but are documented correctly
    here now; DEPTH_POSITIONS gives the real, fixed %-depth axis they sit on.

CONFIRMED REAL LAYOUT DIFFERENCES (from scanning all 45 real .xlsx files):
  - AD443's folder contains "AD433_withoutDRUSEN.xlsx" (not "AD443.xlsx"),
    and AQ599's folder contains "AQ559.xlsx" (not "AQ599.xlsx") -- both
    handled generically by find_patient_xlsx() (globs for the one .xlsx
    file present, no name assumed) and by reading <internal_id> off the
    sheet itself rather than the folder name.
  - Missing/excluded scans are real and use TWO different encodings:
    AD443/AD508/AQ730/CO127 each have one entire repeated-scan column as
    the literal string 'NA' throughout (matching AD443's
    '_withoutDRUSEN' filename -- a scan the original authors excluded);
    CO638/CO928 have the exact same one-column-excluded pattern but
    encoded as genuinely blank cells instead. AQ795 additionally has 9
    spatial-profile rows (18-96 range) where BOTH conditions are
    entirely missing -- a real acquisition gap, not a single bad scan.
    _row_average() treats both 'NA' and blank as missing and averages
    over whatever's left, returning NaN only when a whole row is
    missing, rather than raising and dropping the entire patient.
  - All AD (14), CO (14), and AQ (3) patients otherwise match the layout
    above exactly (5 repeated scans, LIGHT block at column K/L:P).
  - The YA (young adult) patients are LAID OUT DIFFERENTLY, not just
    named differently: 15 repeated scans (not 5), in columns B:P (DARK)
    and V:AJ (LIGHT, not L:P), with an extra 'DIM' sheet present for most
    of them (absent on the "_for_Experiment_2" duplicate files). Since
    YA is already an excluded group in oct_reader.py's manifest, this
    loader does not attempt to support that layout -- it raises
    BissigXlsxSchemaError instead of silently misreading it, which is
    what actually surfaces the difference when include_excluded_groups=True.
  - Two loose, non-patient files sit directly in the wrapper folder
    ("PROFILE_DATA_for_Dryad_Experiment_2.xlsx",
    "PROFILE_DATA_for_Dryad_Experiments_1_3_4.xlsx", sheets 'COLUMN INFO'/
    'DATA') -- these are the original authors' pooled exports, not
    per-patient files, and are already excluded since they don't live
    inside an AD/CO/AQ/YA-prefixed folder (see oct_reader.PATIENT_FOLDER_RE).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from neurovision.config import BISSIG_RAW_DIR
from neurovision.data.oct_reader import build_bissig_manifest

BRIGHT_SHEET_NAME = "BRIGHT"
LABEL_ROW = 2
LIGHT_LABEL_COL = 11  # column K
DARK_VALUE_COLS = list(range(2, 7))     # B:F -- 5 repeated scans
LIGHT_VALUE_COLS = list(range(12, 17))  # L:P -- 5 repeated scans

WHOLE_ROW = 4
RPETOOLM_ROW = 5
RNFL_ROW = 6
PROFILE_ROWS = list(range(7, 97))  # 7..96 inclusive -- confirmed real, ~90 points

# The real, fixed %-depth axis rows 7-96 sit on -- confirmed identical
# across all 31 real AD/CO/AQ patient .xlsx files (see module docstring).
# 0% = ILM (vitreous/retina border), 100% = RPE band center, matching the
# archive's own definition of `whole` (WHOLE_ROW).
DEPTH_POSITIONS = np.array([-3.75 + 1.25 * i for i in range(len(PROFILE_ROWS))])


class BissigXlsxSchemaError(RuntimeError):
    pass


# --- GC-IPL estimation constants -------------------------------------------
# Tuned once against all 56 real (patient, condition) profiles in the
# primary AD/CO cohort + AQ (2026-09-14), NOT against AD/HC label -- the
# tuning target was cross-patient/cross-condition CONSISTENCY of the
# detected boundary positions (a patient's retinal anatomy should not
# differ between the LIGHT and DARK conditions), which is label-blind and
# does not leak the outcome this is later tested against:
#   - smoothing window 5, prominence >= 2% of the window's reflectivity
#     range: rejects single-sample noise wiggles.
#   - a peak search window capped at RNFL-end + 25 percentage points:
#     without this cap, a later, taller reflectivity hump (plausibly the
#     OPL) sometimes out-prominences the real IPL peak and gets picked
#     instead, for a small minority of patients whose IPL rise is
#     shallower than usual -- this happened for real files during
#     development (AD387, AD647, AD727, AD807, CO100, CO787, CO839) before
#     the cap was added. With the cap: peak location 31.8% +/- 0.7 SD and
#     boundary location 42.8% +/- 0.6 SD depth across all 56 real
#     (patient, condition) pairs -- tight enough that this is very likely
#     tracking a real, consistent anatomical landmark, not noise. Still an
#     unvalidated APPROXIMATION: there is no manually-segmented GC-IPL
#     ground truth anywhere in the Bissig archive to check it against.
GCIPL_SMOOTH_WINDOW = 5
GCIPL_MIN_PROMINENCE_FRAC = 0.02
GCIPL_SEARCH_MARGIN_PCT = 2.5   # skip a small margin right after RNFL-end:
                                # the reflectivity curve is still tailing
                                # off from the RNFL band there (real
                                # profiles show this), which otherwise
                                # reads as a spurious tiny first "peak".
GCIPL_SEARCH_SPAN_CAP_PCT = 25.0


def estimate_gcipl_thickness(
    whole: float,
    rnfl: float,
    rpetoolm: float,
    reflectivity_profile: np.ndarray,
    depth_positions: np.ndarray = DEPTH_POSITIONS,
) -> dict:
    """
    APPROXIMATE the GC-IPL (ganglion cell + inner plexiform layer)
    thickness for one patient/condition from the real expert-measured
    whole/RNFL/RPEtoOLM scalars plus the real reflectivity-vs-%-depth
    curve (see module docstring). This is NOT a clinical-grade
    segmentation and there is no manually-segmented ground truth in this
    dataset to validate it against -- it should be reported and read as
    an approximation, same spirit as models/retinal_features.py's
    explicit "not dressed up as clinical-grade RNFL/GC-IPL segmentation"
    disclaimer.

    Method:
      1. Anchor the RNFL/GCL boundary and the OLM position on the same
         0-100% depth axis as the reflectivity curve, using the archive's
         own definitions (whole spans 0%=ILM to 100%=RPE-center; RNFL
         starts at 0%; RPEtoOLM ends at 100%):
             d_rnfl_end = rnfl / whole * 100
             d_olm      = 100 - rpetoolm / whole * 100
      2. Within (d_rnfl_end, d_olm) -- the GCL+IPL+INL+OPL+ONL complex --
         find the first prominent reflectivity peak after a small margin
         (the IPL band, bright relative to the dark GCL/INL around it),
         restricted to a bounded search span so a later, taller hump
         (plausibly OPL) can't out-compete it (see constants above).
      3. Find the next prominent local minimum after that peak (the
         IPL/INL transition -- the outer border of GC-IPL).
      4. GC-IPL thickness = (that boundary - d_rnfl_end) / 100 * whole.

    Returns a dict with `gcipl` (float, NaN on failure), `reason` ("ok" or
    why estimation failed), and, on success, the three depth-percent
    anchors used (`d_rnfl_end`, `d_gcipl_end`, `d_olm`) so callers can
    sanity-check them rather than trust a bare number.
    """
    if not (np.isfinite(whole) and np.isfinite(rnfl) and np.isfinite(rpetoolm)) or whole <= 0:
        return {"gcipl": float("nan"), "reason": "missing or invalid whole/RNFL/RPEtoOLM scalar"}

    d_rnfl_end = rnfl / whole * 100
    d_olm = 100 - rpetoolm / whole * 100
    if d_olm - d_rnfl_end < 5:
        return {
            "gcipl": float("nan"),
            "reason": f"degenerate GCL-to-OLM window [{d_rnfl_end:.1f}%, {d_olm:.1f}%]",
        }

    depth_positions = np.asarray(depth_positions, dtype=float)
    profile = np.asarray(reflectivity_profile, dtype=float)
    window_mask = (depth_positions >= d_rnfl_end) & (depth_positions <= d_olm)
    win_depth = depth_positions[window_mask]
    win_val = profile[window_mask]

    nan_mask = np.isnan(win_val)
    if nan_mask.all():
        return {"gcipl": float("nan"), "reason": "entire GCL-to-OLM window is missing/NaN"}
    if nan_mask.any():
        win_val = np.interp(win_depth, win_depth[~nan_mask], win_val[~nan_mask])
    if len(win_val) < 8:
        return {"gcipl": float("nan"), "reason": "too few profile points in window for peak-finding"}

    smoothed = uniform_filter1d(win_val, size=GCIPL_SMOOTH_WINDOW, mode="nearest")
    value_range = smoothed.max() - smoothed.min()
    if value_range <= 0:
        return {"gcipl": float("nan"), "reason": "flat reflectivity in window"}
    min_prominence = value_range * GCIPL_MIN_PROMINENCE_FRAC

    search_mask = (win_depth >= d_rnfl_end + GCIPL_SEARCH_MARGIN_PCT) & (
        win_depth <= d_rnfl_end + GCIPL_SEARCH_SPAN_CAP_PCT
    )
    peaks, props = find_peaks(smoothed, prominence=min_prominence)
    kept = search_mask[peaks]
    peaks, prominences = peaks[kept], props["prominences"][kept]
    if len(peaks) == 0:
        return {"gcipl": float("nan"), "reason": "no prominent reflectivity peak in expected IPL search window"}
    peak_idx = peaks[np.argmax(prominences)]  # highest-prominence candidate within the bounded window

    troughs, _ = find_peaks(-smoothed, prominence=min_prominence)
    troughs_after = troughs[troughs > peak_idx]
    if len(troughs_after) == 0:
        return {"gcipl": float("nan"), "reason": "no prominent reflectivity trough found after the IPL peak"}
    trough_idx = troughs_after[0]

    d_gcipl_end = win_depth[trough_idx]
    gcipl_thickness = (d_gcipl_end - d_rnfl_end) / 100 * whole
    return {
        "gcipl": gcipl_thickness,
        "reason": "ok",
        "d_rnfl_end": d_rnfl_end,
        "d_gcipl_end": d_gcipl_end,
        "d_olm": d_olm,
    }


def find_patient_xlsx(patient_folder: Path) -> Path:
    """Locate the one .xlsx file in a patient folder. The filename does
    not always match the folder name (AD443's file is
    "AD433_withoutDRUSEN.xlsx", AQ599's is "AQ559.xlsx") so this globs
    rather than assuming a name."""
    patient_folder = Path(patient_folder)
    candidates = sorted(patient_folder.glob("*.xlsx"))
    if not candidates:
        raise BissigXlsxSchemaError(f"No .xlsx file found in {patient_folder}.")
    if len(candidates) > 1:
        raise BissigXlsxSchemaError(
            f"Multiple .xlsx files found in {patient_folder}: {candidates} -- "
            f"expected exactly one per-patient file."
        )
    return candidates[0]


def _row_average(ws, row: int, cols: list[int], xlsx_path, na_tracker: list) -> float:
    """Average the raw per-scan values in `cols`, treating BOTH the
    literal string 'NA' and a genuinely blank cell (None) as a missing
    scan -- confirmed real: AD443/AD508/CO127/AQ730 each have one entire
    repeated-scan column as the string 'NA' throughout (a scan the
    original authors excluded, matching AD443's '_withoutDRUSEN'
    filename), while CO638/CO928 have the SAME one-column-excluded
    pattern encoded as blank cells instead; AQ795 has 9 spatial-profile
    rows where BOTH conditions are entirely 'NA' (a real acquisition
    gap). Returns NaN if every value in the row is missing, rather than
    raising -- a partial gap in one patient's profile shouldn't drop the
    whole patient. Anything that's neither numeric, 'NA', nor blank is
    still a hard error, since that means the layout assumption itself is
    wrong."""
    raw_vals = [ws.cell(row=row, column=c).value for c in cols]
    valid_vals = []
    for c, v in zip(cols, raw_vals):
        if v is None or (isinstance(v, str) and v.strip().upper() == "NA"):
            na_tracker.append((row, c))
            continue
        if not isinstance(v, (int, float)):
            raise BissigXlsxSchemaError(
                f"{xlsx_path}: row {row}, col {c} expected a raw numeric value, "
                f"'NA', or a blank cell, got {v!r}. This usually means the "
                f"layout assumption (5 repeated scans in these exact columns) "
                f"doesn't hold for this file -- open it directly and compare "
                f"against a confirmed file like AD057.xlsx before adjusting "
                f"the column constants."
            )
        valid_vals.append(v)
    if not valid_vals:
        return float("nan")
    return float(np.mean(valid_vals))


def read_patient_thickness(xlsx_path: Path) -> dict:
    """
    Parse one patient's .xlsx into whole/RPEtoOLM/RNFL averages (DARK and
    LIGHT) plus the ~90-point spatial thickness profile for each
    condition. Raises BissigXlsxSchemaError with an actionable message if
    the sheet/row/column layout doesn't match the confirmed real
    structure (see module docstring) -- this is how a YA-style patient or
    any other outlier gets surfaced instead of silently misread.
    """
    xlsx_path = Path(xlsx_path)
    wb = openpyxl.load_workbook(xlsx_path, data_only=False)
    if BRIGHT_SHEET_NAME not in wb.sheetnames:
        raise BissigXlsxSchemaError(
            f"{xlsx_path}: no '{BRIGHT_SHEET_NAME}' sheet found (sheets present: "
            f"{wb.sheetnames})."
        )
    ws = wb[BRIGHT_SHEET_NAME]

    dark_label = ws.cell(row=LABEL_ROW, column=1).value
    light_label = ws.cell(row=LABEL_ROW, column=LIGHT_LABEL_COL).value
    if not (isinstance(dark_label, str) and dark_label.endswith("_DARK")):
        raise BissigXlsxSchemaError(
            f"{xlsx_path}: expected '<id>_DARK' in row {LABEL_ROW} col A, got "
            f"{dark_label!r}. This file's layout may differ from the confirmed "
            f"real structure (e.g. the real YA* patients use a different "
            f"column layout) -- inspect it directly before adding support."
        )
    if not (isinstance(light_label, str) and light_label.endswith("_LIGHT")):
        raise BissigXlsxSchemaError(
            f"{xlsx_path}: expected '<id>_LIGHT' in row {LABEL_ROW} col "
            f"{LIGHT_LABEL_COL} (K), got {light_label!r}. This file's layout "
            f"may differ from the confirmed real structure (e.g. the real "
            f"YA* patients have 15 repeated scans and put LIGHT in a "
            f"different column, not K) -- inspect it directly before adding "
            f"support."
        )
    internal_id_dark = dark_label[: -len("_DARK")]
    internal_id_light = light_label[: -len("_LIGHT")]
    if internal_id_dark != internal_id_light:
        raise BissigXlsxSchemaError(
            f"{xlsx_path}: DARK label implies id {internal_id_dark!r} but "
            f"LIGHT label implies {internal_id_light!r} -- these should always "
            f"match within one file."
        )

    for row, expected_label in (
        (WHOLE_ROW, "whole"),
        (RPETOOLM_ROW, "RPEtoOLM"),
        (RNFL_ROW, "RNFL"),
    ):
        actual = ws.cell(row=row, column=1).value
        if actual != expected_label:
            raise BissigXlsxSchemaError(
                f"{xlsx_path}: expected row {row} col A to be {expected_label!r}, "
                f"got {actual!r}."
            )

    na_tracker: list = []
    result: dict = {"internal_id": internal_id_dark}
    for metric, row in (("whole", WHOLE_ROW), ("rpetoolm", RPETOOLM_ROW), ("rnfl", RNFL_ROW)):
        result[f"{metric}_dark"] = _row_average(ws, row, DARK_VALUE_COLS, xlsx_path, na_tracker)
        result[f"{metric}_light"] = _row_average(ws, row, LIGHT_VALUE_COLS, xlsx_path, na_tracker)

    result["profile_dark"] = np.array(
        [_row_average(ws, r, DARK_VALUE_COLS, xlsx_path, na_tracker) for r in PROFILE_ROWS]
    )
    result["profile_light"] = np.array(
        [_row_average(ws, r, LIGHT_VALUE_COLS, xlsx_path, na_tracker) for r in PROFILE_ROWS]
    )

    # GC-IPL is not directly present anywhere in this file (see module
    # docstring) -- APPROXIMATED from the reflectivity profile plus the
    # real whole/RNFL/RPEtoOLM scalars. See estimate_gcipl_thickness's own
    # docstring for the method and its real limitations.
    for cond in ("dark", "light"):
        gcipl = estimate_gcipl_thickness(
            whole=result[f"whole_{cond}"],
            rnfl=result[f"rnfl_{cond}"],
            rpetoolm=result[f"rpetoolm_{cond}"],
            reflectivity_profile=result[f"profile_{cond}"],
        )
        result[f"gcipl_{cond}"] = gcipl["gcipl"]
        result[f"gcipl_{cond}_reason"] = gcipl["reason"]
        if gcipl["reason"] != "ok":
            print(
                f"[bissig_xlsx_reader] {xlsx_path}: GC-IPL estimation ({cond}) "
                f"failed -- {gcipl['reason']}. gcipl_{cond} set to NaN."
            )

    if na_tracker:
        affected_rows = sorted({r for r, _ in na_tracker})
        print(
            f"[bissig_xlsx_reader] {xlsx_path}: {len(na_tracker)} cells were "
            f"missing ('NA' or blank -- an excluded/missing scan) across rows "
            f"{affected_rows[0]}-{affected_rows[-1]} ({len(affected_rows)} rows "
            f"affected) -- averaged over the remaining valid scans per row, or "
            f"NaN where a row was entirely missing."
        )

    return result


def build_bissig_thickness_table(
    raw_dir: Path = BISSIG_RAW_DIR,
    include_excluded_groups: bool = False,
) -> pd.DataFrame:
    """
    Build one row per patient combining oct_reader.build_bissig_manifest's
    folder/group info with this file's thickness metrics (whole/RPEtoOLM/
    RNFL, real expert-measured), the reflectivity-vs-depth profile, and
    gcipl_dark/gcipl_light (APPROXIMATED -- see estimate_gcipl_thickness;
    not present anywhere in the real file, unlike the other three).
    Patients whose .xlsx doesn't match the confirmed layout (e.g. YA
    patients, if include_excluded_groups=True) are skipped with a printed
    reason rather than crashing the whole build -- same pattern as
    build_real_bissig_cohort in oct_reader.py.
    """
    manifest = build_bissig_manifest(raw_dir=raw_dir, include_excluded_groups=include_excluded_groups)

    rows = []
    for _, row in manifest.iterrows():
        try:
            xlsx_path = find_patient_xlsx(Path(row["path"]))
            thickness = read_patient_thickness(xlsx_path)
        except BissigXlsxSchemaError as e:
            print(f"[build_bissig_thickness_table] SKIPPING {row['patient_id']}: {e}")
            continue

        if row.get("internal_id") != thickness["internal_id"]:
            print(
                f"[build_bissig_thickness_table] {row['patient_id']}: ANALYZE "
                f"internal_id ({row.get('internal_id')!r}) != xlsx internal_id "
                f"({thickness['internal_id']!r})"
            )

        merged = row.to_dict()
        merged.update(thickness)
        merged["xlsx_path"] = str(xlsx_path)
        rows.append(merged)

    if not rows:
        raise BissigXlsxSchemaError(
            "Every patient failed to load -- check the sheet/row/column layout "
            "assumptions against a real .xlsx file for this cohort."
        )

    n_loaded, n_total = len(rows), len(manifest)
    if n_loaded < n_total:
        print(
            f"[build_bissig_thickness_table] Loaded {n_loaded}/{n_total} patients "
            f"({n_total - n_loaded} skipped -- see messages above)."
        )

    return pd.DataFrame(rows).reset_index(drop=True)
