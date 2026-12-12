import pandas as pd

from neurovision.pipeline.run_explainability import aggregate_to_patient_level


def test_aggregate_to_patient_level_collapses_slices_correctly():
    """Regression test for a real bug hit on real data: 28 patients x 4
    slices each produced n=112 in a statistical test that assumes
    independent rows - pseudoreplication that silently inflates
    significance. This must collapse to exactly one row per patient,
    averaging the feature and preserving the (patient-constant) label."""
    df = pd.DataFrame({
        "patient_id": ["P1", "P1", "P1", "P1", "P2", "P2", "P2", "P2"],
        "region_mean_intensity": [0.1, 0.3, 0.2, 0.4, 0.9, 0.7, 0.8, 0.6],
        "region_std_intensity": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08],
        "label": [1, 1, 1, 1, 0, 0, 0, 0],
        "fold": [2, 2, 2, 2, 3, 3, 3, 3],
    })
    result = aggregate_to_patient_level(df)

    assert len(result) == 2  # 8 slice-rows -> 2 patient-rows
    assert set(result["patient_id"]) == {"P1", "P2"}

    p1 = result[result["patient_id"] == "P1"].iloc[0]
    assert abs(p1["region_mean_intensity"] - 0.25) < 1e-9  # mean(0.1,0.3,0.2,0.4)
    assert p1["label"] == 1
    assert p1["fold"] == 2

    p2 = result[result["patient_id"] == "P2"].iloc[0]
    assert abs(p2["region_mean_intensity"] - 0.75) < 1e-9  # mean(0.9,0.7,0.8,0.6)
    assert p2["label"] == 0


def test_aggregate_to_patient_level_is_noop_when_already_one_row_per_patient():
    """The synthetic OCTA demo path already has one row per patient (single
    2D image, not a multi-slice volume) - aggregation must not change
    anything in that case."""
    df = pd.DataFrame({
        "patient_id": ["P1", "P2", "P3"],
        "region_mean_intensity": [0.1, 0.5, 0.9],
        "label": [1, 0, 1],
    })
    result = aggregate_to_patient_level(df)
    assert len(result) == 3
    pd.testing.assert_series_equal(
        result.set_index("patient_id")["region_mean_intensity"].sort_index(),
        df.set_index("patient_id")["region_mean_intensity"].sort_index(),
    )


def test_aggregate_to_patient_level_preserves_age_when_present():
    df = pd.DataFrame({
        "patient_id": ["P1", "P1", "P2", "P2"],
        "region_mean_intensity": [0.1, 0.3, 0.5, 0.7],
        "label": [1, 1, 0, 0],
        "age": [72.0, 72.0, 68.0, 68.0],  # patient-constant, as it should be
    })
    result = aggregate_to_patient_level(df)
    assert len(result) == 2
    assert set(result["age"]) == {72.0, 68.0}
