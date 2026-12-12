"""
Run this FIRST, before anything else, once Bissig data is extracted.

Verifies the ANALYZE 7.5 header parser against one real file and prints
everything needed to sanity-check it by eye. This format was corrected
on 2026-07-14 after a real header's raw bytes were decoded and
cross-verified against the real .img file size - see oct_reader.py's
module docstring for the full story. This script re-runs that same
verification against whatever machine it's executed on, as a standing
sanity check, not a one-time fix.

Usage:
    python -m neurovision.pipeline.inspect_bissig_real
"""
from __future__ import annotations

import sys

from neurovision.data.oct_reader import (
    build_bissig_manifest,
    load_patient_volume,
    parse_analyze_header,
    read_analyze_image,
)


def main():
    try:
        manifest = build_bissig_manifest()
    except Exception as e:
        print(f"FAILED to build manifest: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Manifest built: {len(manifest)} patients")
    print(manifest["group"].value_counts())
    print()

    row = manifest.iloc[0]
    print(f"Inspecting first patient: {row['patient_id']} (group={row['group']})")
    print(f"Folder: {row['path']}")
    print()

    from pathlib import Path

    folder = Path(row["path"])
    hdr_path = folder / f"_flat-normed_{row['raw_folder_name']}_LIGHT.hdr"
    if not hdr_path.exists():
        print(f"Expected header not found at {hdr_path}.")
        print(f"Run: ls '{folder}'")
        print("and tell Claude/Claude Code the actual filenames you see.")
        sys.exit(1)

    print(f"Parsed ANALYZE 7.5 header fields from {hdr_path.name}:")
    header = parse_analyze_header(hdr_path)
    for k, v in header.items():
        print(f"  {k!r}: {v!r}")
    print()

    try:
        img = read_analyze_image(hdr_path.with_suffix(".img"), hdr_path)
        print(f"Successfully read volume. Shape: {img.shape} (n_slices, height, width), dtype: {img.dtype}")
        print(f"Pixel value range: [{img.min():.4f}, {img.max():.4f}]")
        print()
        print("SANITY CHECK: does this shape look like a plausible OCT volume")
        print("(a handful of slices, each a few dozen to a few thousand pixels")
        print("per side - NOT a single row/column or a shape in the millions)?")
        print("If yes, the ANALYZE parser is working correctly on real data.")
        print("If the shape looks wrong, paste this entire output back to Claude.")
    except Exception as e:
        print(f"FAILED to read image: {e}", file=sys.stderr)
        print()
        print(f"Paste the raw bytes of {hdr_path} back to Claude:")
        print(f"  python3 -c \"print(open('{hdr_path}', 'rb').read())\"")
        sys.exit(1)

    print()
    print("--- Full cohort load test (this will take a moment) ---")
    from neurovision.data.oct_reader import build_real_bissig_cohort

    images, labels, kept_manifest = build_real_bissig_cohort(image_size=128)
    print(f"Loaded {len(images)} patients successfully. Labels: AD={labels.sum()}, HC={(labels == 0).sum()}")
    print(f"Image array shape: {images.shape} (N_patients, n_slices, H, W)")


if __name__ == "__main__":
    main()
