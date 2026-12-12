import math

import numpy as np
import openpyxl
import pytest
from openpyxl import Workbook

from neurovision.data.bissig_xlsx_reader import (
    DEPTH_POSITIONS,
    GCIPL_SEARCH_SPAN_CAP_PCT,
    BissigXlsxSchemaError,
    build_bissig_thickness_table,
    estimate_gcipl_thickness,
    find_patient_xlsx,
    read_patient_thickness,
)


def _write_bright_workbook(
    path,
    internal_id="AD057",
    whole=((338.336, 337.533, 338.407, 337.576, 337.693), (336.712, 338.144, 337.224, 337.666, 337.926)),
    rpetoolm=((68.266, 68.545, 69.705, 68.614, 69.228), (68.857, 69.295, 68.459, 69.144, 68.682)),
    rnfl=((39.137, 37.018, 36.682, 36.696, 36.015), (37.776, 35.528, 38.694, 37.216, 37.442)),
    profile_dark_fn=lambda r: [float(r)] * 5,
    profile_light_fn=lambda r: [float(r) + 0.5] * 5,
    sheet_name="BRIGHT",
    light_label_col=11,
):
    """Mimics the REAL AD057.xlsx layout confirmed directly against the
    Dryad file: sheet 'BRIGHT', row 2 = '<id>_DARK'/'<id>_LIGHT' labels
    (col A / col K), row 4/5/6 = whole/RPEtoOLM/RNFL raw 5-scan values in
    B:F (DARK) / L:P (LIGHT), rows 7-96 = the 90-point spatial profile."""
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name
    ws.cell(row=1, column=1, value="DARK 500 microns to 2750 microns")
    ws.cell(row=1, column=11, value="LIGHT 500 microns to 2750 microns")
    ws.cell(row=2, column=1, value=f"{internal_id}_DARK")
    ws.cell(row=2, column=light_label_col, value=f"{internal_id}_LIGHT")
    for i in range(5):
        ws.cell(row=2, column=2 + i, value=i + 1)
        ws.cell(row=2, column=12 + i, value=i + 1)
    ws.cell(row=3, column=1, value="angle")
    ws.cell(row=3, column=11, value="angle")

    def _write_metric_row(row, label, dark_vals, light_vals):
        ws.cell(row=row, column=1, value=label)
        for i, v in enumerate(dark_vals):
            ws.cell(row=row, column=2 + i, value=v)
        ws.cell(row=row, column=8, value=f"=AVERAGE(B{row}:F{row})")
        ws.cell(row=row, column=9, value=f"=STDEV(B{row}:F{row})/SQRT(COUNT(B{row}:F{row}))")
        ws.cell(row=row, column=11, value=label)
        for i, v in enumerate(light_vals):
            ws.cell(row=row, column=12 + i, value=v)
        ws.cell(row=row, column=18, value=f"=AVERAGE(L{row}:P{row})")
        ws.cell(row=row, column=19, value=f"=STDEV(L{row}:P{row})/SQRT(COUNT(L{row}:P{row}))")

    _write_metric_row(4, "whole", whole[0], whole[1])
    _write_metric_row(5, "RPEtoOLM", rpetoolm[0], rpetoolm[1])
    _write_metric_row(6, "RNFL", rnfl[0], rnfl[1])

    for r in range(7, 97):
        _write_metric_row(r, r, profile_dark_fn(r), profile_light_fn(r))

    wb.save(path)
    return path


def test_read_patient_thickness_matches_real_confirmed_AD057_values(tmp_path):
    """Regression test using AD057's actual real values (confirmed
    directly against the Dryad file) -- averages must match hand
    computation, not the sheet's own =AVERAGE() formulas."""
    path = tmp_path / "AD057.xlsx"
    _write_bright_workbook(path, internal_id="AD057")

    result = read_patient_thickness(path)
    assert result["internal_id"] == "AD057"
    assert result["whole_dark"] == pytest.approx(337.909, abs=1e-3)
    assert result["whole_light"] == pytest.approx(337.5344, abs=1e-3)
    assert result["rpetoolm_dark"] == pytest.approx(68.8716, abs=1e-3)
    assert result["rnfl_light"] == pytest.approx(37.3312, abs=1e-3)
    assert result["profile_dark"].shape == (90,)
    assert result["profile_light"].shape == (90,)
    assert result["profile_dark"][0] == pytest.approx(7.0)   # row 7
    assert result["profile_dark"][-1] == pytest.approx(96.0)  # row 96
    assert result["profile_light"][0] == pytest.approx(7.5)


def test_read_patient_thickness_raises_when_bright_sheet_missing(tmp_path):
    path = tmp_path / "bad.xlsx"
    _write_bright_workbook(path, sheet_name="NOT_BRIGHT")
    with pytest.raises(BissigXlsxSchemaError, match="BRIGHT"):
        read_patient_thickness(path)


def test_read_patient_thickness_raises_on_wrong_metric_row_label(tmp_path):
    path = tmp_path / "bad.xlsx"
    _write_bright_workbook(path)
    wb = openpyxl.load_workbook(path)
    wb["BRIGHT"].cell(row=4, column=1, value="TOTAL")  # should be 'whole'
    wb.save(path)
    with pytest.raises(BissigXlsxSchemaError, match="row 4"):
        read_patient_thickness(path)


def test_read_patient_thickness_raises_on_dark_light_internal_id_mismatch(tmp_path):
    path = tmp_path / "bad.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "BRIGHT"
    ws.cell(row=2, column=1, value="AD057_DARK")
    ws.cell(row=2, column=11, value="AD999_LIGHT")  # mismatched id
    wb.save(path)
    with pytest.raises(BissigXlsxSchemaError, match="DARK label implies"):
        read_patient_thickness(path)


def test_read_patient_thickness_raises_when_light_label_not_a_string_like_real_YA_patients(tmp_path):
    """Regression test for the REAL YA-patient layout difference: their
    LIGHT block isn't at column K/row 2 as a '<id>_LIGHT' string -- col K
    row 2 holds a plain number (part of their differently-shaped DARK
    block, which runs 15 repeated scans instead of 5). This must raise,
    not silently misread, so YA patients are surfaced rather than
    corrupted."""
    path = tmp_path / "YA209.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "BRIGHT"
    ws.cell(row=2, column=1, value="YA209_DARK")
    ws.cell(row=2, column=11, value=10)  # real YA layout: not a "_LIGHT" label
    wb.save(path)
    with pytest.raises(BissigXlsxSchemaError, match="LIGHT"):
        read_patient_thickness(path)


def test_read_patient_thickness_treats_na_string_as_missing_scan(tmp_path):
    """Regression test for the REAL AD443/AD508/AQ730/CO127 quirk: one of
    the 5 repeated-scan cells is the literal string 'NA' (an excluded
    scan) -- must average over the remaining 4, not crash or treat 'NA' as 0."""
    path = tmp_path / "AD443.xlsx"
    _write_bright_workbook(
        path,
        internal_id="AD433",
        whole=((10, 20, 30, 40, 50), ("NA", 200, 300, 400, 500)),
    )
    result = read_patient_thickness(path)
    assert result["whole_dark"] == pytest.approx(30.0)  # unaffected
    assert result["whole_light"] == pytest.approx((200 + 300 + 400 + 500) / 4)


def test_read_patient_thickness_treats_blank_cell_as_missing_scan(tmp_path):
    """Regression test for the REAL CO638/CO928 quirk: the same
    one-scan-excluded pattern as AD443, but encoded as a genuinely blank
    cell (None) rather than the string 'NA'."""
    path = tmp_path / "CO638.xlsx"
    _write_bright_workbook(
        path,
        internal_id="CO638",
        whole=((10, 20, 30, 40, 50), (100, None, 300, 400, 500)),
    )
    result = read_patient_thickness(path)
    assert result["whole_dark"] == pytest.approx(30.0)
    assert result["whole_light"] == pytest.approx((100 + 300 + 400 + 500) / 4)


def test_read_patient_thickness_returns_nan_when_entire_row_missing(tmp_path):
    """Regression test for the REAL AQ795 quirk: 9 spatial-profile rows
    have BOTH DARK and LIGHT entirely missing (a real acquisition gap,
    not a single bad scan) -- must produce NaN for just those rows rather
    than raising and dropping the whole patient."""
    def profile_dark_fn(r):
        return [None] * 5 if r == 20 else [float(r)] * 5

    def profile_light_fn(r):
        return ["NA"] * 5 if r == 20 else [float(r) + 0.5] * 5

    path = tmp_path / "AQ795.xlsx"
    _write_bright_workbook(path, internal_id="AQ795", profile_dark_fn=profile_dark_fn, profile_light_fn=profile_light_fn)

    result = read_patient_thickness(path)
    gap_idx = 20 - 7  # row 20 is index 13 in the 7..96 profile array
    assert math.isnan(result["profile_dark"][gap_idx])
    assert math.isnan(result["profile_light"][gap_idx])
    # neighboring rows must be unaffected
    assert not math.isnan(result["profile_dark"][gap_idx - 1])
    assert not math.isnan(result["profile_light"][gap_idx + 1])


def test_read_patient_thickness_raises_on_genuinely_unexpected_value(tmp_path):
    """A value that's neither numeric, 'NA', nor blank (e.g. a typo or a
    different placeholder) must still be a hard error -- only the two
    confirmed real missing-data encodings are tolerated."""
    path = tmp_path / "bad.xlsx"
    _write_bright_workbook(path, whole=((10, 20, 30, 40, 50), ("ERROR", 200, 300, 400, 500)))
    with pytest.raises(BissigXlsxSchemaError, match="expected a raw numeric value"):
        read_patient_thickness(path)


def test_find_patient_xlsx_locates_file_regardless_of_name_like_real_AD443(tmp_path):
    """Regression test for the REAL archive quirk: AD443's folder
    contains 'AD433_withoutDRUSEN.xlsx', not 'AD443.xlsx'."""
    folder = tmp_path / "AD443"
    folder.mkdir()
    xlsx = folder / "AD433_withoutDRUSEN.xlsx"
    _write_bright_workbook(xlsx, internal_id="AD433")

    found = find_patient_xlsx(folder)
    assert found == xlsx


def test_find_patient_xlsx_raises_when_none_present(tmp_path):
    folder = tmp_path / "AD057"
    folder.mkdir()
    with pytest.raises(BissigXlsxSchemaError, match="No .xlsx"):
        find_patient_xlsx(folder)


def test_find_patient_xlsx_raises_when_multiple_present(tmp_path):
    folder = tmp_path / "AD057"
    folder.mkdir()
    _write_bright_workbook(folder / "a.xlsx")
    _write_bright_workbook(folder / "b.xlsx")
    with pytest.raises(BissigXlsxSchemaError, match="Multiple .xlsx"):
        find_patient_xlsx(folder)


def test_build_bissig_thickness_table_builds_one_row_per_patient(tmp_path):
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    for name in ["AD057", "CO015"]:
        folder = wrapper / name
        folder.mkdir()
        _write_bright_workbook(folder / f"{name}.xlsx", internal_id=name)

    table = build_bissig_thickness_table(raw_dir=tmp_path)
    assert len(table) == 2
    assert set(table["patient_id"]) == {"AD057", "CO015"}
    assert "whole_dark" in table.columns and "profile_dark" in table.columns


def test_build_bissig_thickness_table_skips_incompatible_layout_and_reports(tmp_path, capsys):
    """A YA-style (layout-incompatible) patient must be skipped with a
    printed reason, not crash the whole table build."""
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()

    good = wrapper / "AD057"
    good.mkdir()
    _write_bright_workbook(good / "AD057.xlsx", internal_id="AD057")

    bad = wrapper / "YA209"
    bad.mkdir()
    wb = Workbook()
    ws = wb.active
    ws.title = "BRIGHT"
    ws.cell(row=2, column=1, value="YA209_DARK")
    ws.cell(row=2, column=11, value=10)  # real YA layout mismatch
    wb.save(bad / "YA209.xlsx")

    table = build_bissig_thickness_table(raw_dir=tmp_path, include_excluded_groups=True)
    assert set(table["patient_id"]) == {"AD057"}
    assert "SKIPPING YA209" in capsys.readouterr().out


def test_build_bissig_thickness_table_raises_when_all_patients_fail(tmp_path):
    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    bad = wrapper / "AD057"
    bad.mkdir()
    wb = Workbook()
    ws = wb.active
    ws.title = "NOT_BRIGHT"
    wb.save(bad / "AD057.xlsx")

    with pytest.raises(BissigXlsxSchemaError, match="Every patient failed"):
        build_bissig_thickness_table(raw_dir=tmp_path)


# --- estimate_gcipl_thickness -----------------------------------------------
# GC-IPL isn't a real column anywhere in the Bissig .xlsx files -- these
# tests build synthetic reflectivity-vs-%-depth curves (piecewise-linear
# via np.interp against the real DEPTH_POSITIONS grid) with a KNOWN peak
# and trough location, rather than real patient data, since the point
# here is to test the boundary-finding logic itself in isolation.


def _synthetic_profile(anchors: dict) -> np.ndarray:
    """Piecewise-linear reflectivity curve over the real DEPTH_POSITIONS
    grid, defined by {depth_percent: value} control points. Depths used
    as anchors should themselves sit on the 1.25%-spaced real grid so the
    resulting local extrema land exactly on a sampled point, not smeared
    across an interpolated one."""
    xs = sorted(anchors)
    ys = [anchors[x] for x in xs]
    return np.interp(DEPTH_POSITIONS, xs, ys)


def test_estimate_gcipl_thickness_finds_ipl_peak_and_following_trough():
    """whole=300, RNFL=30 -> d_rnfl_end=10%; RPEtoOLM=60 -> d_olm=80%. A
    single IPL-like bump peaking at 20% then dipping to a trough at 30%
    should be picked up as the GC-IPL outer boundary."""
    profile = _synthetic_profile({
        -3.75: 500, 10: 1000, 12.5: 950, 20: 1400, 30: 900, 35: 950,
        60: 3000, 70: 1000, 80: 900, 100: 5000, 107.5: 2000,
    })
    result = estimate_gcipl_thickness(whole=300.0, rnfl=30.0, rpetoolm=60.0, reflectivity_profile=profile)
    assert result["reason"] == "ok"
    assert result["d_rnfl_end"] == pytest.approx(10.0)
    assert result["d_olm"] == pytest.approx(80.0)
    # smoothing shifts the detected trough a couple of grid steps from the
    # exact synthetic anchor (30%) -- this is the real, observed behavior,
    # not a hand-derived expectation.
    assert 27.5 <= result["d_gcipl_end"] <= 35.0
    assert result["gcipl"] == pytest.approx((result["d_gcipl_end"] - 10.0) / 100 * 300.0)


def test_estimate_gcipl_thickness_ignores_taller_peak_beyond_search_cap():
    """Regression test for the real bug found against actual Bissig
    patients (AD387/AD647/AD727/AD807/CO100/CO787/CO839): without a
    bounded search span, a later, much taller reflectivity hump (e.g. the
    OPL) out-prominences a real but shallower IPL peak and gets picked
    instead. The profile here has exactly that shape -- a modest peak at
    20% (within the search cap) and a MUCH taller one at 60% (well beyond
    d_rnfl_end + GCIPL_SEARCH_SPAN_CAP_PCT = 35%) -- and must resolve to
    the early one."""
    profile = _synthetic_profile({
        -3.75: 500, 10: 1000, 12.5: 950, 20: 1400, 30: 900, 35: 950,
        60: 3000, 70: 1000, 80: 900, 100: 5000, 107.5: 2000,
    })
    result = estimate_gcipl_thickness(whole=300.0, rnfl=30.0, rpetoolm=60.0, reflectivity_profile=profile)
    assert result["reason"] == "ok"
    assert result["d_gcipl_end"] < 10.0 + GCIPL_SEARCH_SPAN_CAP_PCT
    # a peak-at-60%-driven answer would put d_gcipl_end near 70% (a ~180um
    # GC-IPL) -- well clear of the ~68um the early, correct peak gives.
    assert result["gcipl"] < 100.0


def test_estimate_gcipl_thickness_nan_on_missing_scalar():
    profile = _synthetic_profile({-3.75: 500, 107.5: 500})
    result = estimate_gcipl_thickness(whole=300.0, rnfl=float("nan"), rpetoolm=60.0, reflectivity_profile=profile)
    assert math.isnan(result["gcipl"])
    assert "missing" in result["reason"]


def test_estimate_gcipl_thickness_nan_on_degenerate_window():
    """RNFL + RPEtoOLM leave less than 5 percentage points of window --
    too little to contain a real GC-IPL, must not fabricate an answer."""
    profile = _synthetic_profile({-3.75: 500, 107.5: 500})
    result = estimate_gcipl_thickness(whole=300.0, rnfl=290.0, rpetoolm=5.0, reflectivity_profile=profile)
    assert math.isnan(result["gcipl"])
    assert "degenerate" in result["reason"]


def test_estimate_gcipl_thickness_nan_when_entire_window_missing():
    profile = np.full(len(DEPTH_POSITIONS), np.nan)
    result = estimate_gcipl_thickness(whole=300.0, rnfl=30.0, rpetoolm=60.0, reflectivity_profile=profile)
    assert math.isnan(result["gcipl"])
    assert "missing" in result["reason"]


def test_estimate_gcipl_thickness_interpolates_over_partial_nan_gap():
    """A real acquisition gap (like AQ795's) inside the GC-IPL window
    should be interpolated over, not silently propagate to NaN, as long
    as most of the window is intact."""
    profile = _synthetic_profile({
        -3.75: 500, 10: 1000, 12.5: 950, 20: 1400, 30: 900, 35: 950,
        60: 3000, 70: 1000, 80: 900, 100: 5000, 107.5: 2000,
    })
    gap_idx = np.where(DEPTH_POSITIONS == 15.0)[0][0]
    profile_with_gap = profile.copy()
    profile_with_gap[gap_idx] = np.nan
    result = estimate_gcipl_thickness(whole=300.0, rnfl=30.0, rpetoolm=60.0, reflectivity_profile=profile_with_gap)
    assert result["reason"] == "ok"


def test_estimate_gcipl_thickness_nan_when_no_peak_in_window():
    """A monotonically declining window (no local max at all after RNFL)
    has no candidate IPL peak -- must report why, not guess."""
    profile = _synthetic_profile({-3.75: 2000, 10: 2000, 80: 500, 107.5: 500})
    result = estimate_gcipl_thickness(whole=300.0, rnfl=30.0, rpetoolm=60.0, reflectivity_profile=profile)
    assert math.isnan(result["gcipl"])
    assert "peak" in result["reason"]


def test_read_patient_thickness_wires_gcipl_end_to_end(tmp_path):
    """Full read_patient_thickness -> estimate_gcipl_thickness wiring,
    using a realistic bump-shaped profile (not the default linear-ramp
    fixture, which has no peak and correctly fails estimation)."""
    depth_to_value = dict(zip((DEPTH_POSITIONS.tolist()), _synthetic_profile({
        -3.75: 500, 11: 1000, 13.5: 950, 21: 1400, 31: 900, 36: 950,
        61: 3000, 71: 1000, 81: 900, 100: 5000, 107.5: 2000,
    }).tolist()))
    profile_rows = list(range(7, 97))  # row r corresponds to DEPTH_POSITIONS[r - 7]

    def profile_dark_fn(r):
        return [depth_to_value[DEPTH_POSITIONS[r - 7]]] * 5

    path = tmp_path / "AD057.xlsx"
    _write_bright_workbook(
        path,
        whole=((300.0,) * 5, (300.0,) * 5),
        rpetoolm=((60.0,) * 5, (60.0,) * 5),
        rnfl=((30.0,) * 5, (30.0,) * 5),
        profile_dark_fn=profile_dark_fn,
        profile_light_fn=profile_dark_fn,
    )
    result = read_patient_thickness(path)
    assert result["gcipl_dark_reason"] == "ok"
    assert result["gcipl_light_reason"] == "ok"
    assert not math.isnan(result["gcipl_dark"])
    assert result["gcipl_dark"] == pytest.approx(result["gcipl_light"])
