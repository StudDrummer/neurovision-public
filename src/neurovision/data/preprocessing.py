"""Shared preprocessing: image normalization/resizing and clinical scaling."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def normalize_volume(volume: np.ndarray) -> np.ndarray:
    """Per-volume z-score normalization, then rescale to [0, 1] for CNN input."""
    v = volume.astype(np.float32)
    mean, std = v.mean(), v.std() + 1e-8
    v = (v - mean) / std
    v = (v - v.min()) / (v.max() - v.min() + 1e-8)
    return v


def slices_to_2d_dataset(volumes: np.ndarray, labels: np.ndarray, patient_ids: list[str]):
    """
    Flatten a (N_patients, n_slices, H, W) volume stack into per-slice 2D
    training examples, carrying the *patient* id through unchanged.

    This is the single most important function for leakage prevention on
    the OCT data: every slice keeps its parent patient_id so that
    splits.py can guarantee all slices of one patient land in the same
    fold (never split by slice/eye — see the locked Statistical Analysis
    Plan, Section 15).
    """
    n_patients, n_slices = volumes.shape[0], volumes.shape[1]
    flat_images = volumes.reshape(n_patients * n_slices, *volumes.shape[2:])
    flat_labels = np.repeat(labels, n_slices)
    flat_patient_ids = np.repeat(np.array(patient_ids), n_slices)
    return flat_images, flat_labels, flat_patient_ids


def select_central_bscans(volume: np.ndarray, n_central: int) -> np.ndarray:
    """
    volume: (n_bscans, H, W). Returns the central n_central B-scans,
    symmetric around n_bscans // 2 (e.g. n_bscans=49, n_central=11 ->
    center index 24, slice [19:30), i.e. indices 19..29 inclusive).
    Raises if n_central is even (no single unambiguous symmetric center)
    or exceeds n_bscans — both real structural surprises, not something
    to silently round/truncate around.
    """
    n_bscans = volume.shape[0]
    if n_central % 2 == 0:
        raise ValueError(f"n_central must be odd for an unambiguous symmetric center, got {n_central}.")
    if n_central > n_bscans:
        raise ValueError(f"n_central={n_central} exceeds n_bscans={n_bscans}.")
    center = n_bscans // 2
    half = n_central // 2
    start, end = center - half, center + half + 1
    return volume[start:end]


def pad_to_square_and_resize(image: np.ndarray, target_size: int) -> np.ndarray:
    """
    One fixed, deterministic resize rule applied identically to every
    slice (never a per-image choice): zero-pad the SHORTER spatial
    dimension, centered, so the image becomes a square of side
    max(H, W), then resize that square to (target_size, target_size) via
    PIL bilinear. Contract: input is float32-castable in [0, 1]
    (matching ms_oct_reader.load_patient_volume's normalized output);
    output is float32 in [0, 1].

    Deliberately different from ms_oct_reader._resize_slice's direct
    stretch-to-square resize: a real MS-OCT B-scan is (496, 1024) --
    ~1:2.06 -- and stretching that straight to a square non-uniformly
    distorts anatomy along one axis. Padding first keeps the real
    content's aspect ratio intact (at the cost of some zero-valued
    margin), which matters when feeding a backbone (e.g. RETFound) that
    was pretrained on square, non-stretched images.
    """
    from PIL import Image

    image = np.asarray(image, dtype=np.float32)
    h, w = image.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.float32)
    top, left = (side - h) // 2, (side - w) // 2
    canvas[top : top + h, left : left + w] = image

    img_uint8 = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    resized = Image.fromarray(img_uint8).resize((target_size, target_size), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def fit_clinical_scaler(df: pd.DataFrame, columns: list[str]) -> StandardScaler:
    """Fit a StandardScaler on TRAIN data only — never fit on test/full data."""
    scaler = StandardScaler()
    scaler.fit(df[columns].values)
    return scaler


def apply_clinical_scaler(df: pd.DataFrame, columns: list[str], scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(df[columns].values)
