import numpy as np

from neurovision.config import CLINICAL_COVARIATES
from neurovision.data.preprocessing import apply_clinical_scaler, fit_clinical_scaler
from neurovision.data.synthetic import synthetic_linked_multimodal_cohort
from neurovision.models.fusion import train_fusion_model


def test_fusion_model_trains_concat_mode():
    clinical_df, images = synthetic_linked_multimodal_cohort(n_patients=60, image_size=32, seed=1)
    scaler = fit_clinical_scaler(clinical_df, CLINICAL_COVARIATES)
    clin = apply_clinical_scaler(clinical_df, CLINICAL_COVARIATES, scaler).astype(np.float32)
    labels = clinical_df["converted_to_ad"].values.astype(np.float32)

    result = train_fusion_model(images, clin, labels, image_size=32, epochs=5, fusion_mode="concat")
    assert len(result.train_losses) == 5
    preds = result.predict_risk(images, clin)
    assert preds.shape == (60,)
    assert (preds >= 0).all() and (preds <= 1).all()


def test_fusion_model_trains_attention_mode():
    clinical_df, images = synthetic_linked_multimodal_cohort(n_patients=40, image_size=32, seed=2)
    scaler = fit_clinical_scaler(clinical_df, CLINICAL_COVARIATES)
    clin = apply_clinical_scaler(clinical_df, CLINICAL_COVARIATES, scaler).astype(np.float32)
    labels = clinical_df["converted_to_ad"].values.astype(np.float32)

    result = train_fusion_model(images, clin, labels, image_size=32, epochs=5, fusion_mode="attention")
    preds = result.predict_risk(images, clin)
    assert preds.shape == (40,)
