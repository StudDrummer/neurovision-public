"""
Loader for real ADNI clinical/cognitive/genetic data.

ADNI does not distribute retinal imaging (see the Dataset Feasibility
Report — this was a correction to the original project blueprint). What
it DOES give you is exactly what Model 1 (clinical baseline) needs: gold-
standard longitudinal diagnosis, cognitive scores, demographics, vascular
risk factors, and APOE genotype, via the ADNIMERGE.csv export that every
approved ADNI user can download from the LONI IDA.

This loader is written against ADNIMERGE's real, published column names
(https://adni.loni.usc.edu -> Data & Samples -> Data Dictionary), so once
your ADNI application is approved and you've downloaded ADNIMERGE.csv,
this should work with zero or near-zero changes. Column selection was
kept intentionally narrow to the fields the Statistical Analysis Plan
actually specifies.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# Real ADNIMERGE column names -> our internal schema.
# Verify these against your actual ADNIMERGE.csv header the first time —
# ADNI has revised column names across phases (ADNI1/GO/2/3/4); if a
# KeyError is raised below, print(df.columns.tolist()) and fix this map.
ADNIMERGE_COLUMN_MAP = {
    "RID": "patient_id",
    "AGE": "age",
    "PTGENDER": "sex_raw",
    "PTEDUCAT": "education_years",
    "MMSE": "mmse",
    "APOE4": "apoe4_alleles",
    "DX_bl": "diagnosis_baseline",
    "DX": "diagnosis_current",
    "VISCODE": "visit_code",
    "EXAMDATE": "exam_date",
    # UCSF FreeSurfer volumetric summary (mm^3, ICV in mm^3 too) — unlike
    # diabetes/cardiovascular_history/smoking/bmi, these ARE part of the
    # core ADNIMERGE export, confirmed against a real downloaded
    # ADNIMERGE.csv header on 2026-08-02, so no separate merge is needed.
    # Real coverage is partial (~85% of baseline rows have a value; not
    # every patient gets an MRI) — left as NaN for those patients rather
    # than dropped or imputed here; _complete_cases in clinical_baseline.py
    # is what actually excludes them from a model fit that uses these.
    "Hippocampus": "hippocampus",
    "Ventricles": "ventricles",
    "WholeBrain": "whole_brain",
    "Entorhinal": "entorhinal",
    "Fusiform": "fusiform",
    "MidTemp": "mid_temp",
    "ICV": "icv",
}

# Real MEDHIST.csv column names -> our internal schema.
# MEDHIST is ADNI's Initial Health & Medical History CRF export, collected
# once per subject (VISCODE 'sc', occasionally repeated verbatim at 'bl').
# Confirmed against a real downloaded MEDHIST.csv header on 2026-07-16:
# the cardiac item is MH4CARD (not MH4CVASC as an earlier, unverified guess
# in this map assumed — there is no separate MH4CVASC/vascular item in the
# real export). MH9ENDO and MH16SMOK matched the real header as-is.
# NOTE: ADNI does not have a dedicated "diabetes" flag — MH9ENDO is the
# broader Endocrine-Metabolic history item (diabetes is the predominant
# condition it captures, but it can also cover thyroid disease etc.), so
# treat `diabetes` derived from it as a proxy and check the coded free
# text (MH9ENDMC) if you need precision.
MEDHIST_COLUMN_MAP = {
    "RID": "patient_id",
    "MH4CARD": "cardiovascular_history",
    "MH9ENDO": "diabetes",
    "MH16SMOK": "smoking",
}

# Real VITALS.csv column names -> our internal schema.
# VITALS is longitudinal (one row per subject per VISCODE); we use the
# baseline ('bl') row. Weight/height are recorded with a unit code rather
# than a fixed unit: VSWTUNIT 1=pounds/2=kilograms, VSHTUNIT
# 1=inches/2=centimeters — BMI is computed after converting both to
# kg/m^2. Verify against your actual VITALS.csv header the first time.
VITALS_COLUMN_MAP = {
    "RID": "patient_id",
    "VISCODE": "visit_code",
    "VSWEIGHT": "weight_raw",
    "VSWTUNIT": "weight_unit",
    "VSHEIGHT": "height_raw",
    "VSHTUNIT": "height_unit",
}

_LBS_PER_KG = 2.20462
_INCHES_PER_M = 39.3701

# VITALS codes its baseline visit differently across ADNI phases: 'bl' for
# most phases, but 'sc' (screening) and, for ADNI4, '4_sc' for subjects
# whose only vitals record is at screening rather than a separate baseline
# visit. Confirmed against a real downloaded VITALS.csv: restricting to
# 'bl' alone left most RIDs (2684 of 4329) without a matched vitals row.
# Ordered by preference -- an actual 'bl' row wins over a screening-coded
# row when a patient has both.
BASELINE_VISIT_CODES_BY_PRIORITY = ["bl", "sc", "4_sc"]

VISIT_CODE_TO_YEARS = {
    "bl": 0.0,
    "m06": 0.5,
    "m12": 1.0,
    "m24": 2.0,
    "m36": 3.0,
    "m48": 4.0,
    "m60": 5.0,
    "m72": 6.0,
    "m84": 7.0,
    "m96": 8.0,
    "m108": 9.0,
    "m120": 10.0,
}

_VISIT_CODE_MONTHS_RE = re.compile(r"m(\d+)")


def _visit_code_to_years(code: str) -> float:
    """Look up a visit code in VISIT_CODE_TO_YEARS, falling back to parsing
    ADNI's generic m<N> (months since baseline) convention as N/12.0 years.
    Anything that matches neither returns NaN so genuinely unrecognized
    codes still raise AdniSchemaError in build_conversion_outcome rather
    than silently misparsing."""
    if code in VISIT_CODE_TO_YEARS:
        return VISIT_CODE_TO_YEARS[code]
    match = _VISIT_CODE_MONTHS_RE.fullmatch(str(code))
    if match:
        return int(match.group(1)) / 12.0
    return np.nan


class AdniSchemaError(RuntimeError):
    pass


def load_adnimerge(csv_path: Path) -> pd.DataFrame:
    """Load and rename the raw ADNIMERGE.csv into our internal column names."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Download ADNIMERGE.csv from the LONI IDA "
            f"after your data-access application is approved "
            f"(see docs/DATA_ACQUISITION.md, Step 4)."
        )
    raw = pd.read_csv(csv_path, low_memory=False)
    missing = [c for c in ADNIMERGE_COLUMN_MAP if c not in raw.columns]
    if missing:
        raise AdniSchemaError(
            f"Expected ADNIMERGE columns not found: {missing}. ADNI occasionally "
            f"renames columns across phases — run `print(raw.columns.tolist())` "
            f"and update ADNIMERGE_COLUMN_MAP in adni_loader.py accordingly."
        )
    df = raw.rename(columns=ADNIMERGE_COLUMN_MAP)
    return df[list(ADNIMERGE_COLUMN_MAP.values())]


def _load_ancillary_table(csv_path: Path, column_map: dict, table_name: str) -> pd.DataFrame:
    """Shared load+validate logic for MEDHIST/VITALS, mirroring load_adnimerge."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Download {table_name}.csv from the LONI IDA "
            f"alongside ADNIMERGE.csv (see docs/DATA_ACQUISITION.md, Step 4)."
        )
    raw = pd.read_csv(csv_path, low_memory=False)
    missing = [c for c in column_map if c not in raw.columns]
    if missing:
        raise AdniSchemaError(
            f"Expected {table_name} columns not found: {missing}. ADNI occasionally "
            f"renames columns across phases — run `print(raw.columns.tolist())` "
            f"and update {table_name}_COLUMN_MAP in adni_loader.py accordingly."
        )
    return raw.rename(columns=column_map)[list(column_map.values())]


def merge_medical_history_and_vitals(
    cohort_df: pd.DataFrame,
    medhist_csv_path: Path,
    vitals_csv_path: Path,
) -> pd.DataFrame:
    """
    Enrich an ADNIMERGE-derived cohort (one row per patient_id, as produced
    by build_conversion_outcome) with the vascular-risk covariates that
    ADNIMERGE itself does not carry: diabetes/cardiovascular_history/
    smoking from MEDHIST.csv, and bmi (computed from height+weight) from
    VITALS.csv. Both are joined on RID (renamed patient_id here, to match
    cohort_df) via a left merge, so patients absent from MEDHIST/VITALS get
    NaN in the new columns rather than being dropped.

    MEDHIST is collected once per subject, so duplicate RIDs (if any) keep
    the first row. VITALS is longitudinal; only the baseline-visit row
    (see BASELINE_VISIT_CODES_BY_PRIORITY) is used for bmi, preferring an
    actual 'bl' row over a screening-coded one when both exist.
    """
    medhist = _load_ancillary_table(medhist_csv_path, MEDHIST_COLUMN_MAP, "MEDHIST")
    medhist = medhist.drop_duplicates(subset="patient_id", keep="first")

    vitals = _load_ancillary_table(vitals_csv_path, VITALS_COLUMN_MAP, "VITALS")
    baseline_vitals = vitals[vitals["visit_code"].isin(BASELINE_VISIT_CODES_BY_PRIORITY)].copy()
    priority = {code: i for i, code in enumerate(BASELINE_VISIT_CODES_BY_PRIORITY)}
    baseline_vitals["_visit_priority"] = baseline_vitals["visit_code"].map(priority)
    baseline_vitals = (
        baseline_vitals.sort_values("_visit_priority")
        .drop_duplicates(subset="patient_id", keep="first")
        .drop(columns="_visit_priority")
    )
    weight_kg = np.where(
        baseline_vitals["weight_unit"] == 1,
        baseline_vitals["weight_raw"] / _LBS_PER_KG,
        baseline_vitals["weight_raw"],
    )
    height_m = np.where(
        baseline_vitals["height_unit"] == 1,
        baseline_vitals["height_raw"] / _INCHES_PER_M,
        baseline_vitals["height_raw"] / 100.0,
    )
    baseline_vitals["bmi"] = weight_kg / (height_m**2)

    merged = cohort_df.merge(
        medhist[["patient_id", "cardiovascular_history", "diabetes", "smoking"]],
        on="patient_id",
        how="left",
    ).merge(
        baseline_vitals[["patient_id", "bmi"]],
        on="patient_id",
        how="left",
    )
    return merged


def build_conversion_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse ADNI's multi-visit long format into one row per patient with
    a survival outcome: time_to_event_years + converted_to_ad (0/1),
    exactly matching the schema `synthetic.synthetic_clinical_cohort`
    produces, so downstream model code needs no branching between real
    and synthetic data.

    Definition used (must match the locked Statistical Analysis Plan):
      - Baseline must be CN or MCI (diagnosis_baseline). Anyone AD at
        baseline is excluded from the primary prediction analysis.
      - converted_to_ad = 1 at the first visit where diagnosis_current
        == 'Dementia' (ADNI's current coding for AD dementia).
      - time_to_event_years = years from baseline to that visit, or to
        the LAST available visit if no conversion occurred (censored).
    """
    df = df.copy()
    df["years_from_bl"] = df["visit_code"].map(_visit_code_to_years)
    if df["years_from_bl"].isna().any():
        unknown = sorted(df.loc[df["years_from_bl"].isna(), "visit_code"].unique())
        raise AdniSchemaError(
            f"Unrecognized ADNI visit codes: {unknown}. Add them to "
            f"VISIT_CODE_TO_YEARS in adni_loader.py."
        )

    baseline = df[df["visit_code"] == "bl"].set_index("patient_id")
    eligible_ids = baseline.index[baseline["diagnosis_baseline"].isin(["CN", "MCI", "EMCI", "LMCI", "SMC"])]

    rows = []
    for pid, group in df[df["patient_id"].isin(eligible_ids)].groupby("patient_id"):
        group = group.sort_values("years_from_bl")
        converted_mask = group["diagnosis_current"].astype(str).str.contains(
            "Dementia", case=False, na=False
        )
        if converted_mask.any():
            event_row = group.loc[converted_mask].iloc[0]
            converted, t = 1, float(event_row["years_from_bl"])
        else:
            converted, t = 0, float(group["years_from_bl"].max())

        b = baseline.loc[pid]
        rows.append(
            {
                "patient_id": pid,
                "age": b["age"],
                "sex": 1 if str(b["sex_raw"]).lower().startswith("m") else 0,
                "education_years": b["education_years"],
                "mmse": b["mmse"],
                "apoe4_alleles": b["apoe4_alleles"],
                "hippocampus": b["hippocampus"],
                "ventricles": b["ventricles"],
                "whole_brain": b["whole_brain"],
                "entorhinal": b["entorhinal"],
                "fusiform": b["fusiform"],
                "mid_temp": b["mid_temp"],
                "icv": b["icv"],
                "time_to_event_years": t,
                "converted_to_ad": converted,
            }
        )
    out = pd.DataFrame(rows)
    # NOTE: ADNIMERGE does not carry diabetes/cardiovascular-history/
    # smoking/BMI in the core file — those come from ADNI's separate
    # Medical History (MEDHIST) and Vitals (VITALS) tables. Call
    # merge_medical_history_and_vitals() on this output to add them; until
    # that's called those columns are left absent rather than silently
    # defaulted, so a missing merge is loud, not silently wrong. See
    # docs/DATA_ACQUISITION.md Step 4 for the additional files to request
    # alongside ADNIMERGE. (hypertension is not yet wired in — it needs a
    # blood-pressure-derived flag from VITALS, not a direct column.)
    # The brain-volume covariates above, by contrast, come straight out of
    # this same baseline row — no separate merge — but keep real NaNs for
    # patients without an MRI rather than being silently dropped/imputed.
    return out
