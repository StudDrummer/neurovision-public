"""
Central configuration for the NeuroVision pipeline.

Every path, seed, and shared constant lives here so that:
  1. Nothing is hardcoded twice.
  2. Swapping synthetic data for real data is a one-line change.
  3. CodeRabbit / a human reviewer has one place to check for
     leakage-relevant constants (e.g. RANDOM_SEED, SPLIT ratios).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SYNTHETIC_DIR = DATA_DIR / "synthetic"

BISSIG_RAW_DIR = RAW_DIR / "bissig_oct"
ROSE1_RAW_DIR = RAW_DIR / "rose1_octa"
ADNI_RAW_DIR = RAW_DIR / "adni"
MS_OCT_RAW_DIR = RAW_DIR / "ms_oct"
A4LEARN_RAW_DIR = RAW_DIR / "a4learn"  # real location varies by machine -- see docs/DATA_ACQUISITION.md; DUA-restricted, never pass raw CSV content through anything but local pandas/print(aggregate-only)
SCHIZOPHRENIA_OCT_RAW_DIR = RAW_DIR / "schizophrenia_oct"  # real location varies by machine -- see docs/DATA_ACQUISITION.md
MS_OCT_LARGE_RAW_DIR = RAW_DIR / "ms_oct_large"  # real location varies by machine -- see docs/DATA_ACQUISITION.md

# Pretrained model checkpoints -- same "real data/weights never committed,
# always outside the repo" convention as the RAW_DIR datasets above (see
# docs/DATA_ACQUISITION.md), just under a models/ subfolder instead of a
# dataset name. RETFound's OCT checkpoint is a gated Hugging Face model
# (YukunZhou/RETFound_mae_natureOCT) -- see
# pipeline/download_retfound_checkpoint.py.
NEUROVISION_DATA_DIR = Path.home() / "neurovision_data"
RETFOUND_MODEL_DIR = NEUROVISION_DATA_DIR / "models" / "retfound"

for _d in (RAW_DIR, PROCESSED_DIR, SYNTHETIC_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Modeling constants
# ---------------------------------------------------------------------------
# Image target size fed to CNN / fusion models. Kept modest on purpose:
# these datasets have N in the tens, not the thousands, so a huge input
# resolution just gives the network more ways to memorize noise.
IMAGE_SIZE = 128

# Confounders that MUST be available and adjusted for in every clinical
# and statistical model. Referenced directly by stats/negative_controls.py
# so the "confounder-stripped" robustness test always uses the same list.
CONFOUNDERS = ["age", "sex", "diabetes", "hypertension"]

# Clinical covariates for Model 1 (clinical baseline). APOE4 is included
# but marked optional since not every available dataset has genotype data.
CLINICAL_COVARIATES = [
    "age",
    "sex",
    "education_years",
    "mmse",
    "diabetes",
    "hypertension",
    "cardiovascular_history",
    "smoking",
    "bmi",
    # MRI-derived volumetrics (UCSF FreeSurfer summary), straight out of
    # ADNIMERGE — see adni_loader.ADNIMERGE_COLUMN_MAP. Real coverage is
    # partial (not every patient has an MRI); _complete_cases in
    # clinical_baseline.py drops patients missing these at fit time.
    "hippocampus",
    "ventricles",
    "whole_brain",
    "entorhinal",
    "fusiform",
    "mid_temp",
    "icv",
]
OPTIONAL_GENETIC_COVARIATES = ["apoe4_alleles"]

# Cross-validation folds. Deliberately small (k=3-5) because Bissig (n=28)
# and ROSE-1 (n=39) cannot support anything larger without folds of size <3.
N_CV_FOLDS = 5

N_BOOTSTRAP = 1000


def _cuda_available_with_timeout(timeout_seconds: float = 3.0) -> bool:
    """
    torch.cuda.is_available() can hang INDEFINITELY in some restricted or
    CPU-only sandboxed environments - this is not hypothetical, it was
    directly reproduced during this project's development (a plain
    `import torch; torch.cuda.is_available()` hung with no timeout in one
    such environment). Auto-detection must never be able to hang the
    whole pipeline waiting on this. Runs the check in a daemon thread so
    that even a genuine hang can't block the caller past timeout_seconds
    - if it doesn't finish in time, we fall back to "cpu" rather than
    wait forever. On a real, properly-configured CUDA machine (e.g. a
    Jetson) this check normally returns almost instantly, so the timeout
    is a safety net, not something that fires in the intended case.
    """
    import threading

    result: dict = {"available": False, "finished": False}

    def _check():
        try:
            import torch

            result["available"] = torch.cuda.is_available()
        except Exception:
            result["available"] = False
        finally:
            result["finished"] = True

    thread = threading.Thread(target=_check, daemon=True)
    thread.start()
    thread.join(timeout=timeout_seconds)
    return result["available"] if result["finished"] else False


def _mps_available() -> bool:
    """torch.backends.mps.is_available() is a cheap, synchronous attribute
    check (unlike torch.cuda.is_available(), which has a documented hang
    risk handled by _cuda_available_with_timeout above) - no thread/timeout
    wrapper needed. Only ever True on Apple Silicon with a PyTorch build
    that has MPS support compiled in."""
    try:
        import torch

        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def get_device(override: str | None = None) -> str:
    """
    Resolve which device to train on: explicit override > NEUROVISION_DEVICE
    env var > auto-detected CUDA > auto-detected MPS (Apple Silicon) > CPU
    fallback. This is what actually makes a GPU (e.g. a Jetson's CUDA
    cores, or an Apple Silicon Mac's Metal GPU) get used - just having
    CUDA/MPS-enabled torch installed does nothing on its own unless
    something calls .to("cuda")/.to("mps"), which every pipeline script
    now does via this function rather than silently defaulting to "cpu".
    """
    if override:
        return override
    env_override = os.environ.get("NEUROVISION_DEVICE")
    if env_override:
        return env_override
    if _cuda_available_with_timeout():
        return "cuda"
    if _mps_available():
        return "mps"
    return "cpu"


@dataclass
class SplitConfig:
    """Config for the patient-level train/test split — see data/splits.py."""

    test_size: float = 0.2
    n_folds: int = N_CV_FOLDS
    random_state: int = RANDOM_SEED
    group_col: str = "patient_id"


@dataclass
class RunConfig:
    """Bundles the knobs a pipeline script typically needs."""

    seed: int = RANDOM_SEED
    device: str = field(default_factory=lambda: os.environ.get("NEUROVISION_DEVICE", "cpu"))
    image_size: int = IMAGE_SIZE
