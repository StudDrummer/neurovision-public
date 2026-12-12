"""
Reader for the Boudriot et al. (2024, Biol Psychiatry 96:792-803) Munich
schizophrenia-spectrum release (Zenodo 7510469, CC BY 4.0). This is the
SAME Munich Clinical Deep Phenotyping study (DRKS00024177) as the 2022
release (Zenodo 5813675) used by schizophrenia_oct_reader.py, expanded to
more participants and re-segmented with the Iowa Reference Algorithms.
It is NOT an independent cohort; use it only as a robustness check.

CONFIRMED REAL FORMAT (2026-10-20, inspected directly, outcome-blind):
  - clinical.csv: one row per participant, 233 unique ids. diagnosis is
    spelled out ("healthy control" 130, "schizophrenia" 74,
    "schizoaffective disorder" 26, "brief psychotic disorder" 3). sex
    "m"/"f". smoking 0/1 with 4 NaN; hypertension, t1d, t2d 0/1 (t1d is 0
    for every participant).
  - oct.csv: one row per EYE (OD/OS), 458 rows, 233 ids (225 with both
    eyes, 8 with one). 23 eye rows (18 ids) are NaN in every thickness
    column (no usable scan). 90 thickness columns = 10 Iowa layers x 9
    ETDRS subfields, named MeanThickness_<upper>_To_<lower>_Region<k>_um.
  - Region1 is the central 1 mm subfield, Regions 2-5 the inner ring
    (1-3 mm) and Regions 6-9 the outer ring (3-6 mm). The file has no
    codebook. This layout was inferred from the anatomy of the data:
    mean GCL is 18.5 um in Region1, 52-54 um in Regions 2-5 and 25-31 um
    in Regions 6-9, and mean RNFL rises from 6 um centrally to 34-44 um
    in the outer ring. That matches the fovea and parafovea.
  - GCL = 20.RNFL.GCL -> 30.GCL.IPL; IPL = 30.GCL.IPL -> 40.IPL.INL.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ID_COLUMN = "id"
EYE_COLUMN = "eye"

GCL_PREFIX = "MeanThickness_20.RNFL.GCL_To_30.GCL.IPL"
IPL_PREFIX = "MeanThickness_30.GCL.IPL_To_40.IPL.INL"
N_REGIONS = 9

# ETDRS subfield areas (mm^2): central disk r=0.5; each inner-ring quadrant
# is a quarter of the 0.5-1.5 mm annulus; each outer-ring quadrant a quarter
# of the 1.5-3 mm annulus. Weighting by area gives the mean thickness over
# the whole 6 mm grid.
ETDRS_AREA_WEIGHTS = np.array(
    [np.pi * 0.5**2] + [np.pi * (1.5**2 - 0.5**2) / 4] * 4 + [np.pi * (3.0**2 - 1.5**2) / 4] * 4
)

DIAGNOSIS_GROUP = {
    "healthy control": "control",
    "schizophrenia": "patient",
    "schizoaffective disorder": "patient",
    "brief psychotic disorder": None,  # excluded, as in the 2022 analysis
}

CLINICAL_REQUIRED = ["id", "age", "sex", "diagnosis", "bmi", "smoking", "hypertension", "t1d", "t2d"]


class SchemaError(ValueError):
    pass


def region_columns(prefix: str) -> list[str]:
    return [f"{prefix}_Region{k}_um" for k in range(1, N_REGIONS + 1)]


def load_clinical(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in CLINICAL_REQUIRED if c not in df.columns]
    if missing:
        raise SchemaError(f"{path}: missing columns {missing}")
    if df[ID_COLUMN].duplicated().any():
        raise SchemaError(f"{path}: duplicate participant ids")
    unknown = set(df["diagnosis"].dropna()) - set(DIAGNOSIS_GROUP)
    if unknown:
        raise SchemaError(f"{path}: unknown diagnosis labels {sorted(unknown)}")
    return df


def load_oct(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = [ID_COLUMN, EYE_COLUMN] + region_columns(GCL_PREFIX) + region_columns(IPL_PREFIX)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SchemaError(f"{path}: missing columns {missing}")
    if df.duplicated([ID_COLUMN, EYE_COLUMN]).any():
        raise SchemaError(f"{path}: an id has the same eye twice")
    if not set(df[EYE_COLUMN]) <= {"OD", "OS"}:
        raise SchemaError(f"{path}: unexpected eye labels {sorted(set(df[EYE_COLUMN]))}")
    return df


def area_weighted_mean(df: pd.DataFrame, prefix: str) -> pd.Series:
    """Area-weighted mean over the 9 ETDRS subfields; NaN if any subfield is NaN."""
    values = df[region_columns(prefix)].to_numpy(dtype=float)
    out = values @ ETDRS_AREA_WEIGHTS / ETDRS_AREA_WEIGHTS.sum()
    return pd.Series(out, index=df.index)


def build_participant_cohort(clinical: pd.DataFrame, oct_df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per participant with eye-averaged GCL, IPL and GCIPL (= GCL +
    IPL), joined to clinical. Eye rows with no usable thickness are dropped
    before averaging. Participants with no usable eye, and brief psychotic
    disorder, are dropped. Adds group / group_binary / is_female.
    """
    orphan = set(oct_df[ID_COLUMN]) - set(clinical[ID_COLUMN])
    if orphan:
        raise SchemaError(f"OCT ids with no clinical row: {sorted(orphan)[:5]}")
    eyes = oct_df.copy()
    eyes["gcl"] = area_weighted_mean(eyes, GCL_PREFIX)
    eyes["ipl"] = area_weighted_mean(eyes, IPL_PREFIX)
    eyes["gcipl"] = eyes["gcl"] + eyes["ipl"]
    eyes = eyes.dropna(subset=["gcipl"])
    per_id = eyes.groupby(ID_COLUMN)[["gcl", "ipl", "gcipl"]].mean()
    per_id["n_eyes"] = eyes.groupby(ID_COLUMN).size()

    df = clinical.merge(per_id, left_on=ID_COLUMN, right_index=True, how="inner")
    df["group"] = df["diagnosis"].map(DIAGNOSIS_GROUP)
    df = df[df["group"].notna()].reset_index(drop=True)
    df["group_binary"] = df["group"].map({"control": 0, "patient": 1})
    df["is_female"] = (df["sex"] == "f").astype(float)
    return df
