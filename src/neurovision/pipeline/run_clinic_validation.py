"""
External validation of the NeuroVision GC-IPL rules on one clinic's
de-identified OCT export. Written and committed BEFORE any clinic data exist
(2026-11-02), so every analysis below is fixed in advance. Input format:
docs/clinic_data_spec.md.

PRE-SPECIFIED ANALYSIS (do not change after data arrive; any later
addition must be labelled exploratory in the log):

  Cohort. One row per eye in the input. Eyes failing quality control
  (qc_pass == 0) are dropped. Groups: "MS" (label 1) and "control" (label 0);
  any other group is excluded and counted. One value per person: the mean
  GC-IPL of their QC-passing eyes (the section 8 convention, applied to all
  eyes because optic neuritis history may be incomplete in clinic records).

  P1  Fixed device-matched reference (the calculator's built-in norms,
      FIXED_REFERENCES, locked here). z = (GC-IPL - expected for age and
      sex) / SD. Reported: AUROC of -z (MS vs control) with a person-level
      bootstrap 95% CI; specificity and sensitivity of z < -1.645 with Wilson
      95% CIs. Success: AUROC CI lower bound > 0.5. Not applicable for a
      device without a built-in reference, or when the clinic's GC-IPL is
      measured differently (--different-definition, decided before running).
  P2  Local norms from this clinic's own controls (GC-IPL ~ age + sex),
      evaluated out-of-fold: person-grouped stratified 5-fold CV, 20
      repeats (seeds 0..19), z averaged over repeats, so no control is
      scored by a model that saw it. Reported: specificity and sensitivity
      of z < -1.645 (Wilson CIs). Success: specificity CI contains 0.95.
  P3  Inter-eye GC-IPL difference >= 4 um, among people with both eyes
      QC-passing. Reported: specificity and sensitivity (Wilson CIs).
  P4  Combined rule: P2 flag OR P3 flag, vs P2 alone, among people with
      both eyes. Reported: specificity and sensitivity of each and the exact
      McNemar p for the sensitivity gain.

  Sample-size check printed first: the pilot notes ask for >= 82 controls
  and >= 90 MS patients; with fewer, every interval is reported as is and
  labelled underpowered.

  Exploratory (labelled as such): P4 combined-rule sensitivity by optic neuritis
  history and by disease duration <= 2 years where those fields exist.

Usage:
    python -m neurovision.pipeline.run_clinic_validation --csv clinic_export.csv
    python -m neurovision.pipeline.run_clinic_validation --simulate   # dry run on fake data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint

from neurovision.evaluation.metrics import auroc
from neurovision.stats.bootstrap import bootstrap_ci
from neurovision.stats.hardening import seeded_group_splits
from neurovision.stats.normative import NORMATIVE_Z_CUTOFF, repeated_normative_zscore_cv

IED_CUTOFF_UM = 4.0
EARLY_MS_YEARS = 2.0
N_REPEATS = 20
N_BOOTSTRAP = 1000
SEED = 0
MIN_CONTROLS, MIN_PATIENTS = 82, 90
REQUIRED = ["participant_id", "eye", "group", "age", "sex", "device", "gcipl_um", "qc_pass"]
OPTIONAL = ["on_history", "disease_duration_years", "software_version", "signal_strength"]
LABELS = {"MS": 1, "control": 0}

# The prototype calculator's built-in norms (prototype/gcipl_calculator.html,
# REFS): control-only GC-IPL ~ age + female, fitted on open data.
FIXED_REFERENCES = {
    "spectralis": {"name": "Kraemer 2024", "a": 76.576, "age": -0.1064, "female": -1.541, "sd": 5.285},
    "cirrus": {"name": "Boudriot 2022", "a": 85.930, "age": -0.0127, "female": -1.577, "sd": 4.742},
}


def wilson(k: int, n: int) -> str:
    if n == 0:
        return "0/0 (no data)"
    lo, hi = proportion_confint(k, n, method="wilson")
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def load_export(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required column(s) {missing}; see docs/clinic_data_spec.md")
    return df


def validate(eyes: pd.DataFrame) -> pd.DataFrame:
    """Check the export against the spec and return the QC-passing MS/control eyes."""
    eyes = eyes.copy()
    eyes["eye"] = eyes["eye"].str.upper()
    eyes["sex"] = eyes["sex"].str.upper()
    eyes["device"] = eyes["device"].str.lower()
    bad = {
        "eye": ~eyes["eye"].isin(["OD", "OS"]),
        "sex": ~eyes["sex"].isin(["F", "M"]),
        "qc_pass": ~eyes["qc_pass"].isin([0, 1]),
        "age": ~eyes["age"].between(0, 89),
        "gcipl_um": ~eyes["gcipl_um"].between(20, 150),
    }
    for col, mask in bad.items():
        if mask.any():
            raise ValueError(f"{int(mask.sum())} row(s) with invalid {col}; see docs/clinic_data_spec.md")
    if eyes.duplicated(["participant_id", "eye"]).any():
        raise ValueError("more than one row for the same participant and eye")
    person_cols = ["group", "age", "sex", "device"] + [c for c in ("on_history", "disease_duration_years")
                                                       if c in eyes.columns]
    per_person = eyes.groupby("participant_id")[person_cols].nunique()
    if (per_person > 1).any().any():
        raise ValueError(f"one of {person_cols} differs between a person's two eyes")
    print(f"  Export: {len(eyes)} eye rows, {eyes['participant_id'].nunique()} people")
    other = ~eyes["group"].isin(list(LABELS))
    print(f"  Excluded: {int(eyes.loc[other, 'participant_id'].nunique())} people in other groups; "
          f"{int((eyes['qc_pass'] == 0).sum())} eye(s) failing QC")
    return eyes[~other & (eyes["qc_pass"] == 1)].reset_index(drop=True)


def to_people(eyes: pd.DataFrame) -> pd.DataFrame:
    agg = {"group": "first", "age": "first", "sex": "first", "device": "first", "gcipl_um": "mean"}
    for col in ("on_history", "disease_duration_years"):
        if col in eyes.columns:
            agg[col] = "max"
    people = eyes.groupby("participant_id").agg(agg).reset_index()
    people["label"] = people["group"].map(LABELS)
    people["is_female"] = (people["sex"] == "F").astype(float)
    wide = eyes.pivot(index="participant_id", columns="eye", values="gcipl_um")
    both = wide.dropna(subset=[c for c in ("OD", "OS") if c in wide.columns])
    ied = (both["OD"] - both["OS"]).abs() if {"OD", "OS"} <= set(wide.columns) else pd.Series(dtype=float)
    people["ied"] = people["participant_id"].map(ied)
    return people


def fixed_z(people: pd.DataFrame) -> np.ndarray:
    z = np.full(len(people), np.nan)
    for device, ref in FIXED_REFERENCES.items():
        m = (people["device"] == device).to_numpy()
        expected = ref["a"] + ref["age"] * people.loc[m, "age"] + ref["female"] * people.loc[m, "is_female"]
        z[m] = (people.loc[m, "gcipl_um"] - expected) / ref["sd"]
    return z


def local_z(people: pd.DataFrame) -> np.ndarray:
    labels, pids = people["label"].to_numpy(dtype=int), people["participant_id"].to_numpy()
    return repeated_normative_zscore_cv(
        people, "gcipl_um", ["age", "is_female"], "label",
        split_fn=lambda s: seeded_group_splits(labels, pids, seed=s), n_repeats=N_REPEATS, base_seed=SEED)["z_mean"]


def rates(people: pd.DataFrame, flag: str, name: str) -> None:
    con, pat = people[people["label"] == 0], people[people["label"] == 1]
    print(f"  {name}: specificity {wilson(int((~con[flag]).sum()), len(con))}; "
          f"sensitivity {wilson(int(pat[flag].sum()), len(pat))}")


def run(eyes: pd.DataFrame, same_definition: bool = True) -> dict:
    eyes = validate(eyes)
    people = to_people(eyes)
    n_con, n_pat = int((people["label"] == 0).sum()), int((people["label"] == 1).sum())
    print(f"  Analysed: {n_pat} MS, {n_con} controls")
    if n_con < MIN_CONTROLS or n_pat < MIN_PATIENTS:
        print(f"  UNDERPOWERED: below the planned {MIN_CONTROLS} controls / {MIN_PATIENTS} MS; "
              "all intervals are reported as they are")
    devices = sorted(people["device"].unique())
    if len(devices) > 1:
        raise ValueError(f"more than one device {devices}: run each device's export separately")
    out = {}

    print("\n=== P1 fixed device-matched reference ===")
    if not same_definition:
        print("  GC-IPL defined differently from the reference data (--different-definition): P1 not applicable")
    elif devices[0] in FIXED_REFERENCES:
        people["z_fixed"] = fixed_z(people)
        people["flag_fixed"] = people["z_fixed"] < NORMATIVE_Z_CUTOFF
        ci = bootstrap_ci(auroc, people["label"].to_numpy(), -people["z_fixed"].to_numpy(), n_bootstrap=N_BOOTSTRAP,
                          patient_ids=people["participant_id"].to_numpy(), seed=SEED)
        print(f"  reference {FIXED_REFERENCES[devices[0]]['name']}; AUROC {ci['point_estimate']:.3f} "
              f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] -> success: {ci['ci_low'] > 0.5}")
        rates(people, "flag_fixed", "z < -1.645")
        out["p1_auroc"] = ci
    else:
        print(f"  no built-in reference for device '{devices[0]}': P1 not applicable")

    print("\n=== P2 local norms, out-of-fold ===")
    people["z_local"] = local_z(people)
    people["flag_local"] = people["z_local"] < NORMATIVE_Z_CUTOFF
    con = people[people["label"] == 0]
    k = int((~con["flag_local"]).sum())
    lo, hi = proportion_confint(k, len(con), method="wilson")
    rates(people, "flag_local", "z < -1.645")
    print(f"  success (specificity CI contains 0.95): {lo <= 0.95 <= hi}")
    out["p2_specificity"] = (k, len(con), lo, hi)

    print("\n=== P3 inter-eye difference >= 4 um (people with both eyes) ===")
    both = people.dropna(subset=["ied"]).copy()
    both["flag_ied"] = both["ied"] >= IED_CUTOFF_UM
    rates(both, "flag_ied", "IED >= 4 um")

    print("\n=== P4 combined: local z flag OR IED flag, vs local z alone ===")
    both["flag_comb"] = both["flag_local"] | both["flag_ied"]
    rates(both, "flag_local", "local z alone")
    rates(both, "flag_comb", "combined")
    pat = both[both["label"] == 1]
    table = pd.crosstab(pat["flag_local"], pat["flag_comb"]).reindex(
        index=[False, True], columns=[False, True], fill_value=0)
    print(f"  exact McNemar p for the sensitivity gain {mcnemar(table.to_numpy(), exact=True).pvalue:.3g}")

    print("\n=== EXPLORATORY ===")
    for col, name, rule in [("on_history", "optic neuritis history", lambda s: s == 1),
                            ("disease_duration_years", f"disease duration <= {EARLY_MS_YEARS:g} y",
                             lambda s: s <= EARLY_MS_YEARS)]:
        if col in both.columns and both.loc[both["label"] == 1, col].notna().any():
            for inside, tag in [(True, "yes"), (False, "no")]:
                sub = pat[rule(pat[col]) == inside] if inside else pat[~rule(pat[col]) & pat[col].notna()]
                print(f"  {name} = {tag}: combined sensitivity {wilson(int(sub['flag_comb'].sum()), len(sub))}")
    return out


def simulate(n_con: int = 90, n_pat: int = 90, seed: int = 0, device: str = "spectralis") -> pd.DataFrame:
    """Fake export in the spec's format, for dry runs and tests only (never reported)."""
    rng = np.random.default_rng(seed)
    ref = FIXED_REFERENCES[device]
    rows = []
    for i in range(n_con + n_pat):
        ms = i >= n_con
        age, female = rng.uniform(20, 65), rng.random() < 0.6
        base = ref["a"] + ref["age"] * age + ref["female"] * female + rng.normal(0, ref["sd"]) - (5 if ms else 0)
        on_eye = "OD" if ms and rng.random() < 0.25 else None
        duration = round(rng.uniform(0, 15), 1) if ms else np.nan
        for eye in ("OD", "OS"):
            rows.append({"participant_id": f"S{i:04d}", "eye": eye, "group": "MS" if ms else "control",
                         "age": round(age), "sex": "F" if female else "M", "device": device,
                         "gcipl_um": round(base + rng.normal(0, 1) - (8 if eye == on_eye else 0), 1),
                         "qc_pass": int(rng.random() > 0.03), "on_history": int(on_eye is not None) if ms else 0,
                         "disease_duration_years": duration})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Pre-specified clinic validation of the GC-IPL rules.")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv", type=Path, help="de-identified export in the format of docs/clinic_data_spec.md")
    g.add_argument("--simulate", action="store_true", help="dry run on simulated data (never report)")
    parser.add_argument("--different-definition", action="store_true",
                        help="the clinic's GC-IPL is not measured as in the reference data (decide before running)")
    args = parser.parse_args()
    print(f"[run_clinic_validation] {N_REPEATS} repeats, {N_BOOTSTRAP} bootstrap, seed {SEED}")
    if args.simulate:
        print("  SIMULATED DATA: for checking the pipeline only, not a result")
    run(simulate() if args.simulate else load_export(args.csv), same_definition=not args.different_definition)


if __name__ == "__main__":
    main()
