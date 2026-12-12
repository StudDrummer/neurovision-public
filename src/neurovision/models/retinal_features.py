"""
Model 3 — Classical retinal-feature model.

Purpose (Research Blueprint, Part I Section 8, Model 3): "Do known retinal
measurements explain prediction?" — i.e. how much of the deep CNN's signal
(Model 2) is recoverable from a handful of interpretable, hand-engineered
numbers a clinician could compute by hand. This is also the feature set
the explainability pipeline (explainability/feature_association.py) tests
for statistical association with outcome after confounder adjustment.

Two feature families:
  - OCTA vessel features: density, skeleton length, a tortuosity proxy
    (via scikit-image morphology — no deep learning, no pretrained
    weights, no network dependency).
  - OCT layer-intensity features: a lightweight reflectivity/thickness
    PROXY derived from axial intensity profiles. This is intentionally
    simple (not full retinal-layer segmentation, which needs a trained
    segmentation model this project doesn't have yet) — documented as a
    proxy, not dressed up as clinical-grade RNFL/GC-IPL segmentation.
  - MS-OCT manual layer-thickness features: for data/ms_oct_reader.py's
    real dataset only, this is NOT a proxy — real expert manual boundary
    delineations (He et al. 2019) converted to RNFL/GCIP thickness in
    microns. See extract_ms_oct_manual_layer_features below.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize


def extract_octa_vessel_features(image: np.ndarray) -> dict:
    """
    image: 2D float array in [0, 1], an OCTA en-face angiogram.
    Returns a dict of interpretable scalar features:
      - vessel_density: fraction of pixels classified as vessel
      - skeleton_length_frac: skeletonized vessel length / image area
        (a simple proxy correlated with branching complexity)
      - tortuosity_index: skeleton pixel count / (largest bounding-box
        diagonal of the vessel mask) — a coarse, well-documented-as-simple
        tortuosity proxy, not a clinical arc-chord tortuosity measure.
    """
    if image.max() <= image.min():
        return {"vessel_density": 0.0, "skeleton_length_frac": 0.0, "tortuosity_index": 0.0}

    thresh = threshold_otsu(image)
    vessel_mask = image > thresh
    vessel_density = float(vessel_mask.mean())

    skeleton = skeletonize(vessel_mask)
    skeleton_length_frac = float(skeleton.sum() / skeleton.size)

    ys, xs = np.where(vessel_mask)
    if len(xs) > 1:
        diag = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min())) + 1e-6
        tortuosity_index = float(skeleton.sum() / diag)
    else:
        tortuosity_index = 0.0

    return {
        "vessel_density": vessel_density,
        "skeleton_length_frac": skeleton_length_frac,
        "tortuosity_index": tortuosity_index,
    }


def extract_oct_layer_proxy_features(volume: np.ndarray) -> dict:
    """
    volume: (n_slices, H, W) float array in [0, 1].
    Returns a coarse axial-reflectivity-profile feature set as a stand-in
    for true segmented layer thickness (RNFL/GC-IPL), which needs a
    trained segmentation model this project doesn't have. Documented
    explicitly as a proxy so nobody downstream mistakes
    `mean_axial_profile_width` for a validated RNFL-thickness measurement.
    """
    mean_slice = volume.mean(axis=0)
    axial_profile = mean_slice.mean(axis=1)  # mean intensity per row (depth axis)

    peak = axial_profile.max()
    half_max = peak / 2.0
    above_half = np.where(axial_profile >= half_max)[0]
    proxy_width = float(above_half.max() - above_half.min()) if len(above_half) else 0.0

    return {
        "mean_reflectivity": float(mean_slice.mean()),
        "reflectivity_std": float(mean_slice.std()),
        "axial_profile_width_proxy": proxy_width,
    }


def extract_ms_oct_manual_layer_features(delineation: np.ndarray) -> dict:
    """
    delineation: (n_bscans, width, 9) from
    data.ms_oct_reader.load_patient_delineation — REAL expert manual
    boundary annotations, not a proxy (contrast
    extract_oct_layer_proxy_features above, which is a stand-in for the
    Bissig dataset because that dataset has no expert segmentation).

    Returns only RNFL and GCIP (GCL+IPL combined) thickness in microns —
    the two the real MS-OCT literature (e.g. the APOSTEL OCT consensus)
    actually reports as primary biomarkers. GCL alone isn't available:
    this dataset never delineates a GCL/IPL boundary (see
    data.ms_oct_reader's module docstring) — GCIP is genuinely the
    finest-grained real measurement this data supports, not a
    simplification made here.
    """
    from neurovision.data.ms_oct_reader import compute_layer_thicknesses_um

    thickness_by_layer = compute_layer_thicknesses_um(delineation)
    return {
        "rnfl_thickness_um": thickness_by_layer["RNFL"],
        "gcip_thickness_um": thickness_by_layer["GCIP"],
    }


def extract_ms_oct_all_layer_features(delineation: np.ndarray) -> dict:
    """
    Same real expert-derived measurement as extract_ms_oct_manual_layer_features
    above, but returns ALL 8 delineated layers (data.ms_oct_reader.LAYER_NAMES),
    not just RNFL/GCIP — for exploratory testing of the other 6 layers
    (INL, OPL, ONL, IS, OS, RPE) pipeline/run_ms_oct_all_layers_battery.py
    runs. Key names are lowercased layer names + '_thickness_um'.
    """
    from neurovision.data.ms_oct_reader import compute_layer_thicknesses_um

    thickness_by_layer = compute_layer_thicknesses_um(delineation)
    return {f"{name.lower()}_thickness_um": value for name, value in thickness_by_layer.items()}


def build_feature_table(
    images: np.ndarray,
    patient_ids: list[str],
    labels: np.ndarray,
    modality: str,
) -> pd.DataFrame:
    """Vectorized wrapper: run the right extractor over a whole cohort."""
    rows = []
    for i, pid in enumerate(patient_ids):
        if modality == "octa":
            feats = extract_octa_vessel_features(images[i])
        elif modality == "oct":
            feats = extract_oct_layer_proxy_features(images[i])
        elif modality == "ms_oct_manual":
            feats = extract_ms_oct_manual_layer_features(images[i])
        elif modality == "ms_oct_all_layers":
            feats = extract_ms_oct_all_layer_features(images[i])
        else:
            raise ValueError(f"Unknown modality: {modality}")
        feats["patient_id"] = pid
        feats["label"] = int(labels[i])
        rows.append(feats)
    return pd.DataFrame(rows)
