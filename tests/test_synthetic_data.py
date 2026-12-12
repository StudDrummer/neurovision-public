import numpy as np

from neurovision.data.synthetic import (
    synthetic_clinical_cohort,
    synthetic_image_cohort,
    synthetic_linked_multimodal_cohort,
)


def test_synthetic_clinical_cohort_schema():
    df = synthetic_clinical_cohort(n_patients=50, seed=1)
    assert len(df) == 50
    assert df["patient_id"].is_unique
    assert set(["converted_to_ad", "time_to_event_years"]).issubset(df.columns)
    assert df["converted_to_ad"].isin([0, 1]).all()
    assert (df["time_to_event_years"] > 0).all()


def test_synthetic_clinical_cohort_has_recoverable_signal():
    """APOE4 carriers and older patients should convert at a higher rate —
    otherwise a "does the model learn anything" test downstream is meaningless."""
    df = synthetic_clinical_cohort(n_patients=2000, seed=1)
    high_risk = df[(df["apoe4_alleles"] >= 1) & (df["age"] > 75)]
    low_risk = df[(df["apoe4_alleles"] == 0) & (df["age"] <= 70)]
    assert high_risk["converted_to_ad"].mean() > low_risk["converted_to_ad"].mean()


def test_synthetic_image_cohort_shapes():
    images, labels, manifest = synthetic_image_cohort(n_ad=14, n_hc=14, modality="oct", image_size=32, seed=2)
    assert images.shape[0] == 28
    assert labels.sum() == 14
    assert manifest["patient_id"].is_unique

    images_octa, labels_octa, manifest_octa = synthetic_image_cohort(
        n_ad=26, n_hc=13, modality="octa", image_size=32, seed=2
    )
    assert images_octa.shape == (39, 32, 32)


def test_synthetic_linked_cohort_alignment():
    clinical_df, images = synthetic_linked_multimodal_cohort(n_patients=20, image_size=16, seed=3)
    assert len(clinical_df) == images.shape[0]
    assert images.shape[1:] == (16, 16)
    assert np.isfinite(images).all()
