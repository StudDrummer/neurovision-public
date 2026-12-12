"""
Synthetic data generators.

IMPORTANT — read this before using anything in this file:
    Everything generated here is FAKE. It exists so that the rest of the
    codebase (models, training loops, stats tests, explainability) can be
    built and unit-tested TODAY, without waiting on dataset access, and so
    the exact same code path can be re-run on real data the moment it
    arrives (Bissig/ROSE-1 now, UK Biobank/AlzEye later) with zero changes
    to model or pipeline code — only the data-loading call changes.

    Never report a number produced from this module as a scientific
    result. Every function name is prefixed `synthetic_` for grep-ability,
    and every DataFrame/array returned carries a `is_synthetic=True` marker
    where practical, specifically so this cannot be silently mistaken for
    a real result later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from neurovision.config import CLINICAL_COVARIATES, CONFOUNDERS, RANDOM_SEED


def _rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed if seed is not None else RANDOM_SEED)


def synthetic_clinical_cohort(
    n_patients: int = 300,
    n_years_followup: int = 8,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Build a synthetic ADNI-like longitudinal clinical cohort.

    Schema deliberately mirrors ADNI's well-documented ADNIMERGE export so
    that swapping this for a real ADNI pull is a column-rename at most:
        patient_id, age, sex, education_years, mmse, diabetes,
        hypertension, cardiovascular_history, smoking, bmi,
        apoe4_alleles, hippocampus, ventricles, whole_brain, entorhinal,
        fusiform, mid_temp, icv, time_to_event_years,
        converted_to_ad (0/1), is_synthetic

    `converted_to_ad` / `time_to_event_years` form the survival outcome:
    right-censored at n_years_followup if no conversion occurred. Risk of
    conversion is deliberately made a real (but noisy) function of age,
    APOE4, MMSE, and vascular risk factors, so that Model 1 has genuine
    signal to recover during unit testing (a model trained on pure noise
    can't be checked for "does the pipeline actually learn anything").
    """
    rng = _rng(seed)
    age = rng.normal(72, 7, n_patients).clip(55, 95)
    sex = rng.integers(0, 2, n_patients)  # 0=female, 1=male
    education_years = rng.normal(15, 3, n_patients).clip(6, 22)
    apoe4_alleles = rng.choice([0, 1, 2], size=n_patients, p=[0.55, 0.35, 0.10])
    diabetes = rng.binomial(1, 0.18, n_patients)
    hypertension = rng.binomial(1, 0.40, n_patients)
    cardiovascular_history = rng.binomial(1, 0.20, n_patients)
    smoking = rng.binomial(1, 0.15, n_patients)
    bmi = rng.normal(27, 4, n_patients).clip(16, 45)
    mmse = (30 - 0.05 * (age - 55) - 1.2 * apoe4_alleles + rng.normal(0, 1.5, n_patients)).clip(10, 30)

    # MRI-derived volumetrics (mm^3) — clipped-normal, mean/std/range set
    # to roughly match a real ADNIMERGE UCSF FreeSurfer summary (checked
    # against a real download on 2026-08-02). Real medial-temporal/whole-
    # brain atrophy and ventricular enlargement don't happen independently
    # — they're driven by one underlying neurodegeneration process, so
    # each ROI here is generated as a loading on a single shared
    # `atrophy_factor` plus independent measurement noise, not six
    # separate unrelated Gaussians. `atrophy_factor` itself feeds `lp`
    # below with one coefficient. ICV is the deliberate exception, left
    # fully independent: it's a head-size normalizer, not itself a
    # neurodegeneration marker, same hazard-inert role as bmi/smoking/
    # education_years/sex elsewhere in this function.
    atrophy_factor = rng.normal(0, 1, n_patients)

    def _roi_z(loading: float) -> np.ndarray:
        noise = rng.normal(0, 1, n_patients)
        return loading * atrophy_factor + np.sqrt(1 - loading**2) * noise

    hippocampus_z = _roi_z(-0.65)
    entorhinal_z = _roi_z(-0.60)
    whole_brain_z = _roi_z(-0.55)
    fusiform_z = _roi_z(-0.45)
    mid_temp_z = _roi_z(-0.45)
    ventricles_z = _roi_z(0.55)
    hippocampus = (6770 + 1220 * hippocampus_z).clip(2200, 11200)
    ventricles = (41900 + 23000 * ventricles_z).clip(5600, 162700)
    entorhinal = (3560 + 850 * entorhinal_z).clip(975, 7060)
    whole_brain = (1015700 + 111000 * whole_brain_z).clip(521000, 1486000)
    fusiform = (17400 + 2800 * fusiform_z).clip(7700, 29900)
    mid_temp = (19500 + 3100 * mid_temp_z).clip(8000, 32300)
    icv = rng.normal(1521800, 170900, n_patients).clip(709000, 3500000)

    # Linear predictor for conversion hazard - realistic direction of effects.
    lp = (
        0.05 * (age - 72)
        + 0.9 * apoe4_alleles
        + 0.35 * diabetes
        + 0.25 * hypertension
        + 0.30 * cardiovascular_history
        - 0.15 * (mmse - 27)
        + 0.6 * atrophy_factor
        + rng.normal(0, 0.6, n_patients)
    )
    # Convert linear predictor into a simulated time-to-event via an
    # exponential proportional-hazards mechanism (standard simulation trick).
    baseline_hazard = 0.05
    u = rng.uniform(0, 1, n_patients)
    event_time = -np.log(u) / (baseline_hazard * np.exp(lp))
    censor_time = np.full(n_patients, float(n_years_followup))
    time_to_event_years = np.minimum(event_time, censor_time)
    converted_to_ad = (event_time <= censor_time).astype(int)

    df = pd.DataFrame(
        {
            "patient_id": [f"SYN-{i:04d}" for i in range(n_patients)],
            "age": age.round(1),
            "sex": sex,
            "education_years": education_years.round(1),
            "mmse": mmse.round(1),
            "diabetes": diabetes,
            "hypertension": hypertension,
            "cardiovascular_history": cardiovascular_history,
            "smoking": smoking,
            "bmi": bmi.round(1),
            "apoe4_alleles": apoe4_alleles,
            "hippocampus": hippocampus.round(1),
            "ventricles": ventricles.round(1),
            "whole_brain": whole_brain.round(1),
            "entorhinal": entorhinal.round(1),
            "fusiform": fusiform.round(1),
            "mid_temp": mid_temp.round(1),
            "icv": icv.round(1),
            "time_to_event_years": time_to_event_years.round(2),
            "converted_to_ad": converted_to_ad,
            "is_synthetic": True,
        }
    )
    assert set(CLINICAL_COVARIATES).issubset(df.columns)
    assert set(CONFOUNDERS).issubset(df.columns)
    return df


def synthetic_retinal_volume(
    label: int,
    image_size: int = 128,
    n_slices: int = 16,
    seed: int | None = None,
) -> np.ndarray:
    """
    Generate one synthetic 3D OCT-like volume (n_slices, H, W), float32 in
    [0, 1]. `label` in {0, 1} (0=control, 1=AD) nudges a few pixel
    statistics so a classifier has *something* learnable during unit
    tests — this is not a claim about what real AD-related OCT signal
    looks like, it is only there to make "does training reduce loss"
    testable without a real dataset.
    """
    rng = _rng(seed)
    base = rng.normal(0.45, 0.10, (n_slices, image_size, image_size))
    # simple radial "retinal layer" structure so it's not pure noise
    yy, xx = np.mgrid[0:image_size, 0:image_size]
    center = image_size / 2
    radius = np.sqrt((yy - center) ** 2 + (xx - center) ** 2)
    layered = 0.15 * np.sin(radius / 6.0)
    volume = base + layered[None, :, :]
    if label == 1:
        # AD-labeled synthetic volumes get a mild thinning + contrast drop
        volume = volume * 0.92 - 0.02
    return np.clip(volume, 0, 1).astype(np.float32)


def synthetic_octa_image(
    label: int,
    image_size: int = 128,
    seed: int | None = None,
) -> np.ndarray:
    """
    Generate a synthetic OCTA-like en-face vessel image (H, W), float32 in
    [0, 1], with a fake vessel-like skeleton so vessel-density feature
    extraction (models/retinal_features.py) has something non-trivial to
    measure during unit tests.
    """
    rng = _rng(seed)
    img = np.zeros((image_size, image_size), dtype=np.float32)
    n_vessels = 40 if label == 0 else 30  # AD-labeled: sparser vasculature
    for _ in range(n_vessels):
        y0, x0 = rng.integers(0, image_size, 2)
        angle = rng.uniform(0, 2 * np.pi)
        length = rng.integers(20, 60)
        for t in range(length):
            y = int(y0 + t * np.sin(angle))
            x = int(x0 + t * np.cos(angle))
            if 0 <= y < image_size and 0 <= x < image_size:
                img[y, x] = 1.0
    img = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)
    return img.astype(np.float32)


def synthetic_image_cohort(
    n_ad: int = 14,
    n_hc: int = 14,
    modality: str = "oct",
    image_size: int = 128,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Build a small synthetic case-control image cohort matching the shape
    of Bissig (14 AD/14 HC, OCT) or ROSE-1 (26 AD/13 HC, OCTA).

    Returns (images, labels, manifest_df). `images` is
    (N, n_slices, H, W) for OCT or (N, H, W) for OCTA.
    """
    rng = _rng(seed)
    labels = np.array([1] * n_ad + [0] * n_hc)
    patient_ids = [f"SYN-{modality.upper()}-{i:03d}" for i in range(len(labels))]

    if modality == "oct":
        images = np.stack(
            [
                synthetic_retinal_volume(int(lab), image_size=image_size, seed=int(rng.integers(0, 1_000_000)))
                for lab in labels
            ]
        )
    elif modality == "octa":
        images = np.stack(
            [
                synthetic_octa_image(int(lab), image_size=image_size, seed=int(rng.integers(0, 1_000_000)))
                for lab in labels
            ]
        )
    else:
        raise ValueError(f"Unknown modality: {modality}")

    manifest = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "group": np.where(labels == 1, "AD", "HC"),
            "label": labels,
            "is_synthetic": True,
        }
    )
    return images, labels, manifest


def synthetic_linked_multimodal_cohort(
    n_patients: int = 200,
    image_size: int = 64,
    seed: int | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Build a synthetic dataset that links clinical/survival data (as in
    `synthetic_clinical_cohort`) with a retinal image PER PATIENT, i.e. the
    schema Model 4/5 (multimodal fusion) actually needs and which no
    currently-accessible open dataset provides in full.

    This exists ONLY so the fusion architecture and training loop can be
    integration-tested end-to-end now. The moment UK Biobank / AlzEye
    access is granted, `pipeline/train_fusion_model.py` is called with a
    real loader instead of this function — no other code changes.
    """
    clinical_df = synthetic_clinical_cohort(n_patients=n_patients, seed=seed)
    rng = _rng(seed)
    images = np.stack(
        [
            synthetic_retinal_volume(
                label=int(row.converted_to_ad),
                image_size=image_size,
                n_slices=1,
                seed=int(rng.integers(0, 1_000_000)),
            )[0]
            for row in clinical_df.itertuples()
        ]
    )
    return clinical_df, images
