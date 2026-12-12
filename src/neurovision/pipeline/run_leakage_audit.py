"""
Leakage-audit checklist (Research Blueprint Part I, Section 11), runnable
against any manifest DataFrame with at least patient_id + group/label
columns. Run this on the REAL manifest the moment you build one from
data/oct_reader.py or data/octa_reader.py, before training anything.

Usage (example, after building a real manifest in a notebook/script):
    from neurovision.data.oct_reader import build_bissig_manifest
    manifest = build_bissig_manifest()
    from neurovision.pipeline.run_leakage_audit import audit_manifest
    audit_manifest(manifest)
"""
from __future__ import annotations

import pandas as pd


def audit_manifest(manifest: pd.DataFrame, patient_col: str = "patient_id") -> dict:
    report = {}

    # 1. Duplicate patient IDs (same patient scanned twice, counted as two).
    dup_ids = manifest[patient_col][manifest[patient_col].duplicated()].unique()
    report["duplicate_patient_ids"] = list(dup_ids)

    # 2. Class balance sanity check.
    if "group" in manifest.columns:
        report["group_counts"] = manifest["group"].value_counts().to_dict()

    # 3. Any row with missing group/label (would silently become NaN in training).
    if "label" in manifest.columns:
        report["n_missing_label"] = int(manifest["label"].isna().sum())

    # 4. Any obviously suspicious near-duplicate patient_id strings, e.g.
    #    "P001" and "P001_2" or "P001-repeat" that likely refer to the same
    #    person under two IDs, which would defeat group-based splitting.
    base_ids = manifest[patient_col].str.replace(r"[-_].*$", "", regex=True)
    collapsed_counts = base_ids.value_counts()
    suspicious = collapsed_counts[collapsed_counts > 1].index.tolist()
    report["suspicious_near_duplicate_ids"] = suspicious

    report["passed"] = (
        len(report["duplicate_patient_ids"]) == 0
        and report.get("n_missing_label", 0) == 0
        and len(suspicious) == 0
    )
    return report


def print_audit_report(report: dict) -> None:
    print("=== Leakage Audit Report ===")
    for key, value in report.items():
        print(f"{key}: {value}")
    print("PASSED" if report["passed"] else "FAILED — resolve the issues above before training.")


if __name__ == "__main__":
    print(
        "This script is meant to be imported and run against a REAL manifest "
        "(see module docstring). Nothing to audit against synthetic data alone."
    )
