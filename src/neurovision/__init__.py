"""
NeuroVision package.

IMPORTANT - read before moving the lines below or adding imports above them:

The environment variables set here MUST run before torch (or any other
BLAS/OpenMP-using library) is imported anywhere in this package. They
work around a real, reproducible hang seen specifically on Apple Silicon
Macs: when multiple OpenMP/Accelerate thread pools try to initialize at
once (common with conda + pip both installing their own copies of the
underlying math libraries), PyTorch's first real training op can
deadlock silently - no error, no traceback, it just never returns.

Scoped to macOS only (platform.system() == "Darwin"): forcing
single-threaded BLAS/OpenMP fixes that deadlock, but it also measurably
slows down CPU-bound training. Linux and Windows do not exhibit this
deadlock, so they keep full multi-threaded performance.

CRITICAL DESIGN POINT: the `import torch` below is wrapped in a broad
`except Exception`, not just `except ImportError`. Data loading, ENVI
parsing, leakage audits, and the clinical baseline models (Model 1) do
NOT need torch at all - only the CNN/fusion models (Model 2/4/5) do. If
torch itself is broken on a given machine (a real, observed case: a
PyTorch-internal crash unrelated to this package, deep inside
`torch/_library/custom_ops.py`'s debug-mode instrumentation, raising a
bare PermissionError during `import torch`), the ENTIRE package must
still be usable for everything that doesn't need torch. Narrowing this
to `except ImportError` would re-couple those together and block
diagnostic tools like `inspect_bissig_real.py` (which is pure
numpy/pandas/PIL - no torch dependency) on a torch bug that has nothing
to do with them.
"""
import os
import platform
import sys

if platform.system() == "Darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    try:
        import torch as _torch

        _torch.set_num_threads(1)
    except Exception as _e:
        print(
            f"[neurovision] Warning: torch import/setup failed ({type(_e).__name__}: {_e}). "
            f"Data loading, ENVI parsing, leakage audits, and Model 1 (clinical baseline) "
            f"do not need torch and will still work. Model 2/4/5 (CNN/fusion) training will "
            f"fail until this is resolved - see docs/DATA_ACQUISITION.md or ask Claude.",
            file=sys.stderr,
        )
