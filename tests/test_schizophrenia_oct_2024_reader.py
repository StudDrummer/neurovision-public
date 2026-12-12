"""
Synthetic-data tests for data/schizophrenia_oct_2024_reader.py: eye
averaging (never one row per eye), dropping unusable eyes, the ETDRS area
weighting, diagnosis mapping and the schema checks.
"""
import numpy as np
import pandas as pd
import pytest

from neurovision.data.schizophrenia_oct_2024_reader import (
    ETDRS_AREA_WEIGHTS,
    GCL_PREFIX,
    IPL_PREFIX,
    SchemaError,
    area_weighted_mean,
    build_participant_cohort,
    region_columns,
)


def clinical():
    return pd.DataFrame({
        "id": ["a", "b", "c", "d"],
        "age": [30, 40, 50, 60],
        "sex": ["m", "f", "f", "m"],
        "diagnosis": ["healthy control", "schizophrenia", "schizoaffective disorder", "brief psychotic disorder"],
        "bmi": [22, 25, 30, 27], "smoking": [0, 1, 1, 0], "hypertension": [0, 0, 1, 0],
        "t1d": [0, 0, 0, 0], "t2d": [0, 0, 1, 0],
    })


def oct_rows(rows):
    """rows: list of (id, eye, gcl value for all regions, ipl value)."""
    out = []
    for pid, eye, g, i in rows:
        rec = {"id": pid, "eye": eye}
        rec.update({c: g for c in region_columns(GCL_PREFIX)})
        rec.update({c: i for c in region_columns(IPL_PREFIX)})
        out.append(rec)
    return pd.DataFrame(out)


def test_area_weights_sum_to_grid_area():
    assert ETDRS_AREA_WEIGHTS.sum() == pytest.approx(np.pi * 3.0**2)


def test_area_weighted_mean_favours_outer_ring():
    df = pd.DataFrame([{c: (10.0 if k == 0 else 0.0) for k, c in enumerate(region_columns(GCL_PREFIX))}])
    # Only the central 1 mm disk (area pi/4 of pi*9) is non-zero.
    assert area_weighted_mean(df, GCL_PREFIX).iloc[0] == pytest.approx(10.0 / 36)


def test_eyes_averaged_unusable_eye_dropped_and_brief_psychotic_excluded():
    o = oct_rows([("a", "OD", 40, 30), ("a", "OS", 50, 40), ("b", "OD", 30, 30), ("b", "OS", np.nan, np.nan),
                  ("c", "OD", np.nan, np.nan), ("d", "OD", 40, 40)])
    df = build_participant_cohort(clinical(), o)
    assert list(df["id"]) == ["a", "b"]  # c has no usable eye, d is brief psychotic
    a = df.set_index("id").loc["a"]
    assert a["gcl"] == pytest.approx(45) and a["ipl"] == pytest.approx(35) and a["gcipl"] == pytest.approx(80)
    assert a["n_eyes"] == 2 and df.set_index("id").loc["b", "n_eyes"] == 1
    assert list(df["group_binary"]) == [0, 1]
    assert list(df["is_female"]) == [0.0, 1.0]
    assert df["id"].is_unique


def test_orphan_oct_id_raises():
    with pytest.raises(SchemaError):
        build_participant_cohort(clinical(), oct_rows([("zzz", "OD", 40, 30)]))
