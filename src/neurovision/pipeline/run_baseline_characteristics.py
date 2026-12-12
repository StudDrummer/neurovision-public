"""
Baseline characteristics table (TRIPOD+AI item 20b): descriptive only, no
tests. Same participant-level cohorts as FINDINGS_LOG sections 5, 6 and 10
(one row per person, eyes averaged, the logged exclusions). For each cohort
and group: n, age median (IQR), % female, GCIPL median (IQR), the cohort's
other covariates, and the number missing for each variable. The He 2019
row comes from FINDINGS_LOG section 3 (its demographics cannot all be
linked per patient), so it is not recomputed here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from neurovision.data.ms_oct_large_reader import AGE_COLUMN, CENTER_COLUMN, DIAGNOSIS_COLUMN, GCIPL_COLUMN, SEX_COLUMN
from neurovision.pipeline.run_normative_gcipl_zscore import (
    DEFAULT_BOUDRIOT_CSV,
    DEFAULT_KRAEMER_XLSX,
    build_boudriot_cohort,
    build_kraemer_cohort,
)
from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import DEFAULT_DATA_DIR, load_cohort

BINARY = ["t1d", "t2d", "hypertension", "smoking"]


def med_iqr(s: pd.Series) -> str:
    s = s.dropna()
    return f"{s.median():.1f} ({s.quantile(0.25):.1f}-{s.quantile(0.75):.1f})"


def pct(s: pd.Series) -> str:
    s = s.dropna()
    return f"{100 * s.mean():.0f}%"


def describe(name: str, df: pd.DataFrame, groups: dict, value_col: str, female: pd.Series,
             continuous: list[str], binary: list[str], sex_label: str = "female") -> None:
    print(f"\n=== {name} ===")
    for label, mask in groups.items():
        g = df[mask]
        f = female[mask]
        parts = [f"n={len(g)}", f"age {med_iqr(g['_age'])} (missing {int(g['_age'].isna().sum())})",
                 f"{sex_label} {pct(f)} (missing {int(f.isna().sum())})",
                 f"GCIPL {med_iqr(g[value_col])} um (missing {int(g[value_col].isna().sum())})"]
        parts += [f"{c} {med_iqr(g[c])} (missing {int(g[c].isna().sum())})" for c in continuous]
        parts += [f"{c} {pct(g[c])} (missing {int(g[c].isna().sum())})" for c in binary]
        print(f"  {label}: " + "; ".join(parts))


def main():
    parser = argparse.ArgumentParser(description="Baseline characteristics by cohort and group (descriptive).")
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    parser.add_argument("--boudriot2024-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    k, _ = build_kraemer_cohort(args.kraemer_xlsx)
    k["_age"] = k[AGE_COLUMN]
    # The source file does not document which Geschlecht code is female, so the share of code 1 is printed.
    print(f"Kraemer Geschlecht codes: {k[SEX_COLUMN].value_counts(dropna=False).to_dict()}")
    groups = {"control": k[DIAGNOSIS_COLUMN] == 0, "RRMS": k[DIAGNOSIS_COLUMN] == 1,
              "PPMS": k[DIAGNOSIS_COLUMN] == 2, "SPMS": k[DIAGNOSIS_COLUMN] == 3, "all MS": k["label"] == 1}
    describe("Kraemer 2024", k, groups, GCIPL_COLUMN, (k[SEX_COLUMN] == 1).astype(float).where(k[SEX_COLUMN].notna()),
             [], [], sex_label="Geschlecht code 1")
    print("  center x group:")
    print(pd.crosstab(k[CENTER_COLUMN], k["label"].map({0: "control", 1: "MS"})).to_string())

    b, _ = build_boudriot_cohort(args.boudriot_csv)
    b["_age"] = b["age"]
    describe("Boudriot 2022", b, {"control": b["label"] == 0, "patient": b["label"] == 1}, "mgcipl",
             b["is_female"], ["bmi", "mac_signal_strength"], BINARY)

    c = load_cohort(args.boudriot2024_dir)
    c["_age"] = c["age"]
    describe("Boudriot 2024", c, {"control": c["label"] == 0, "patient": c["label"] == 1}, "gcipl",
             c["is_female"], ["bmi"], BINARY)


if __name__ == "__main__":
    main()
