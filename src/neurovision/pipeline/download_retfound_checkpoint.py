"""
Download the real, GATED RETFound OCT MAE-pretraining checkpoint
(YukunZhou/RETFound_mae_natureOCT on Hugging Face) into
RETFOUND_MODEL_DIR (~/neurovision_data/models/retfound/ by default) --
OUTSIDE this repo, same "real weights never committed" convention as
every real dataset (see docs/DATA_ACQUISITION.md).

CONFIRMED GATED (2026-10-05, direct HTTP check): an unauthenticated
request to this model's files gets a 401 with x-error-code: GatedRepo.
Requires an HF_TOKEN environment variable set to a Hugging Face access
token from an account that has ALREADY accepted this model's usage terms
on its model page (https://huggingface.co/YukunZhou/RETFound_mae_natureOCT)
-- generating a token alone is not enough if the account hasn't clicked
through the gate. Never hardcode a token here or in any committed file;
this script only ever reads it from the environment.

Usage:
    HF_TOKEN=hf_... python -m neurovision.pipeline.download_retfound_checkpoint
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import requests

from neurovision.config import RETFOUND_MODEL_DIR

HF_REPO = "YukunZhou/RETFound_mae_natureOCT"
CHECKPOINT_FILENAME = "RETFound_mae_natureOCT.pth"
HF_URL = f"https://huggingface.co/{HF_REPO}/resolve/main/{CHECKPOINT_FILENAME}"


class DownloadError(RuntimeError):
    pass


def download_checkpoint(dest_dir: Path = RETFOUND_MODEL_DIR, token: str | None = None) -> Path:
    """Streams the real checkpoint to dest_dir/CHECKPOINT_FILENAME, returns
    the written path. Raises DownloadError (not a bare requests exception)
    with an actionable message on missing/invalid auth, so a caller doesn't
    have to parse HTTP status codes to know what to do next."""
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise DownloadError(
            "HF_TOKEN environment variable is not set. This checkpoint is gated: accept the "
            f"terms at https://huggingface.co/{HF_REPO}, generate a token at "
            "https://huggingface.co/settings/tokens, then re-run with HF_TOKEN=<token>."
        )
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / CHECKPOINT_FILENAME

    with requests.get(HF_URL, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=60) as resp:
        if resp.status_code == 401:
            raise DownloadError(
                f"{HF_URL}: 401 Unauthorized -- the token is invalid, or this HF account hasn't "
                f"accepted {HF_REPO}'s gated-access terms yet (visit the model page and accept first)."
            )
        resp.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                f.write(chunk)
    return dest_path


def main():
    try:
        path = download_checkpoint()
    except DownloadError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        sys.exit(1)

    size_bytes = path.stat().st_size
    print(f"Downloaded: {path.name}")
    print(f"Size: {size_bytes:,} bytes ({size_bytes / 1024**3:.2f} GiB)")
    print(f"Path: {path}")


if __name__ == "__main__":
    main()
