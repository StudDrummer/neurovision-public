"""
Kraemer et al. 2024 large MS-OCT dataset: Cox proportional-hazards models
of pRNFL/mRNFL/GCIPL predicting time to first relapse and, separately,
time to first new MRI activity, compared against the paper's reported
findings. Same baseline/ON-exclusion/eye-averaging pipeline as
run_ms_oct_large_gcipl_analysis.py, restricted to MS patients (RRMS/PPMS/
SPMS) only -- relapse/MRI-activity prognosis is not a control-group
question.

CHECK 1 (report only, no numeric stop threshold -- see below for why):
identify the relapse (Schub*/DatumSchub*) and MRI-activity (MRTAktivität*/
DatumMRT*) columns, report their coding and per-patient structure via the
SAME classify_edss_outcome_column used for CHECK 1 of the (revised)
prognosis test. CONFIRMED REAL RESULT (2026-10-08): none of the 16 slot
columns (Schub0.1..Schub4, MRTAktivität0.1..MRTAktivität4) is "defined
once per patient" -- every one is a ROLLING, per-visit column, revised
across multiple visits, the same structural pathology as
EDSS_WorseStable_* (see run_ms_oct_large_prognosis_test.py, the ORIGINAL
script that stopped outright on exactly this kind of finding). Unlike
that EDSS column, though, each slot has a paired real calendar-date
column, and two further checks (also run and printed below) show the
DATES are not corrupted by the slot-level revision: the pooled set of
distinct dates per patient never shrinks across increasing visits, and
the (patient, date) flag-disagreement rate is 15/439 for relapses and
0/1400 for MRI activity. Because of that, this script does NOT stop here
-- it uses the dates directly (data/ms_oct_large_reader.py's
extract_relapse_dates/extract_mri_activity_dates), never the unreliable
slot flags, to build each patient's time-to-event outcome. This is a
judgment call, not a scripted pass/fail gate, and is reported as such.

CHECK 2: events (first post-baseline relapse / first post-baseline MRI
activity) by MS subtype, on the final analysis cohort.

ANALYSIS (18 Cox models): for each of pRNFL (globalpRNFL), mRNFL
(RNFL_new), GCIPL (GCIPL_new) x each of {time to first relapse, time to
first new MRI activity} x each of {All MS, RRMS, PPMS}, a Cox PH model of
the biomarker (standardized) adjusted for age, sex, and
Disease_Duration_FINAL (all also standardized, matching
explainability/feature_association.py's "HR/OR per SD" convention
elsewhere in this repo). HR per SD, 95% CI, p, n, events reported per
model. Holm-correction is applied within each of the two OUTCOME
families (9 p-values each: 3 biomarkers x 3 cohorts) -- not within each
cohort or each biomarker separately, since the task asks for correction
"within each outcome family" and there are exactly two outcomes here.

Then a plain-text comparison against Kraemer et al. 2024's reported
findings, as given by the task: pRNFL/mRNFL predicting relapses; mRNFL/
GCIPL predicting MRI activity in RRMS; GCIPL predicting MRI activity in
PPMS.

SENSITIVITY: a Cox time-to-first-unconfirmed-EDSS-worsening model (same
baseline-dependent threshold as run_ms_oct_large_prognosis_test_revised.py,
now as a true time-to-event outcome via
data/ms_oct_large_reader.build_time_to_first_edss_worsening, rather than
that script's single binary baseline-vs-one-later-visit comparison),
GCIPL_new (standardized) + age + sex + Disease_Duration_FINAL, All MS only
-- a sensitivity check against the revised prognosis test's logistic
result, not a replacement for it.

Usage:
    python -m neurovision.pipeline.run_ms_oct_large_relapse_mri_cox_test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from neurovision.config import MS_OCT_LARGE_RAW_DIR
from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    DIAGNOSIS_COLUMN,
    DISEASE_DURATION_COLUMN,
    EDSS_COLUMN,
    GCIPL_COLUMN,
    MRI_ACTIVITY_COLUMNS,
    MRI_ACTIVITY_DATE_COLUMNS,
    MRNFL_COLUMN,
    MS_DIAGNOSIS_CODES,
    PATIENT_ID_COLUMN,
    PRNFL_COLUMN,
    RELAPSE_COLUMNS,
    RELAPSE_DATE_COLUMNS,
    SEX_COLUMN,
    VISIT_COLUMN,
    VISIT_DATE_COLUMN,
    apply_on_history_eye_exclusion,
    average_eyes_to_participant,
    build_time_to_event,
    build_time_to_first_edss_worsening,
    check_edss_consistency_and_validity,
    classify_edss_outcome_column,
    compute_edss_worsening_outcome,
    extract_mri_activity_dates,
    extract_relapse_dates,
    last_known_date_by_patient,
    load_main_data,
    select_baseline_included_rows,
)
from neurovision.stats.hardening import adjust_pvalues

BIOMARKERS = {"pRNFL": PRNFL_COLUMN, "mRNFL": MRNFL_COLUMN, "GCIPL": GCIPL_COLUMN}
COHORTS = {"All MS": MS_DIAGNOSIS_CODES, "RRMS": (1,), "PPMS": (2,)}
CONFOUNDERS = [AGE_COLUMN, SEX_COLUMN, DISEASE_DURATION_COLUMN]
MAX_EDSS_DISAGREEMENT_EXCLUSIONS = 4  # same tolerance as the revised prognosis test


def run_check1_column_structure(df_ms: pd.DataFrame) -> None:
    print("=== CHECK 1: relapse/MRI-activity column coding and per-patient structure ===")
    all_cols = RELAPSE_COLUMNS + MRI_ACTIVITY_COLUMNS
    n_once = 0
    for col in all_cols:
        r = classify_edss_outcome_column(df_ms, col)
        n_once += int(r["is_defined_once_per_patient"])
        print(f"  {col:<18} coding={sorted(df_ms[col].dropna().unique().tolist())!s:<20} "
              f"n_with_data={r['n_patients_with_data']:>4} multi_visit={r['n_patients_recorded_at_multiple_visits']:>4} "
              f"inconsistent={r['n_patients_with_inconsistent_value']:>4} defined_once_per_patient={r['is_defined_once_per_patient']}")
    print(f"\n{n_once}/{len(all_cols)} of these 16 columns are defined once per patient -- i.e. they are ROLLING, "
          f"per-visit columns (revised across visits), the SAME structural pathology as EDSS_WorseStable_*.")

    relapse_shrink = _pooled_date_set_shrinks(df_ms, RELAPSE_DATE_COLUMNS)
    mri_shrink = _pooled_date_set_shrinks(df_ms, MRI_ACTIVITY_DATE_COLUMNS)
    print(f"\nPooled distinct-date set per patient (ignoring which slot a date is filed under) shrinks across "
          f"increasing visits for {len(relapse_shrink)} patient(s) [relapse dates], {len(mri_shrink)} patient(s) "
          f"[MRI dates] -- it otherwise only grows or stays the same, i.e. the dates are NOT corrupted by the "
          f"slot-level revision even though the slot flags are.")

    n_dis_r, n_tot_r = _date_flag_disagreements(df_ms, list(zip(RELAPSE_COLUMNS, RELAPSE_DATE_COLUMNS)))
    n_dis_m, n_tot_m = _date_flag_disagreements(df_ms, list(zip(MRI_ACTIVITY_COLUMNS, MRI_ACTIVITY_DATE_COLUMNS)))
    print(f"(patient, date) pairs where the flag disagrees across the slot(s) that date appears under: "
          f"{n_dis_r}/{n_tot_r} (relapse), {n_dis_m}/{n_tot_m} (MRI activity).")
    print("DECISION: not a scripted pass/fail -- the slot flags are unusable as a fixed per-patient value, but "
          "the dates themselves are consistent enough to use directly (see data/ms_oct_large_reader.py's module-"
          "level note above extract_relapse_dates). This script proceeds using the DATES, never the slot flags, "
          "to define each outcome's time-to-event.")


def _pooled_date_set_shrinks(df: pd.DataFrame, date_cols: list[str]) -> list:
    shrunk = []
    for pid, g in df.sort_values(VISIT_COLUMN).groupby(PATIENT_ID_COLUMN):
        seen, prev = set(), 0
        for _, row in g.iterrows():
            seen |= {row[c] for c in date_cols if pd.notna(row[c])}
            if len(seen) < prev:
                shrunk.append(pid)
                break
            prev = len(seen)
    return shrunk


def _date_flag_disagreements(df: pd.DataFrame, flag_date_pairs: list[tuple[str, str]]) -> tuple[int, int]:
    frames = []
    for flag_col, date_col in flag_date_pairs:
        sub = df[[PATIENT_ID_COLUMN, flag_col, date_col]].dropna(subset=[date_col]).copy()
        sub["flag_binary"] = (sub[flag_col] > 0).astype("Int64")
        frames.append(sub[[PATIENT_ID_COLUMN, date_col, "flag_binary"]].rename(columns={date_col: "date"}))
    long = pd.concat(frames, ignore_index=True).dropna(subset=["flag_binary"]).drop_duplicates()
    nunique = long.groupby([PATIENT_ID_COLUMN, "date"])["flag_binary"].nunique()
    return int((nunique > 1).sum()), int(len(nunique))


def build_cohort(df_ms: pd.DataFrame) -> pd.DataFrame:
    """Same baseline + ON-history-exclusion + eye-averaging pipeline as
    run_ms_oct_large_gcipl_analysis.py, plus baseline Disease_Duration_FINAL,
    baseline OCTDatum, and the relapse/MRI-activity time-to-event outcomes
    built from dates (see CHECK 1)."""
    baseline_rows = select_baseline_included_rows(df_ms)
    kept, excl_stats = apply_on_history_eye_exclusion(baseline_rows)
    participant = average_eyes_to_participant(kept)

    baseline_meta = baseline_rows.groupby(PATIENT_ID_COLUMN).agg(
        baseline_octdatum=(VISIT_DATE_COLUMN, "first"),
        **{DISEASE_DURATION_COLUMN: (DISEASE_DURATION_COLUMN, "first")},
        baseline_edss=(EDSS_COLUMN, "first"),
    ).reset_index()
    cohort = participant.merge(baseline_meta, on=PATIENT_ID_COLUMN, how="left")

    relapse_dates = extract_relapse_dates(df_ms)
    mri_dates = extract_mri_activity_dates(df_ms)
    last_known = last_known_date_by_patient(df_ms)

    relapse_tte = build_time_to_event(cohort[PATIENT_ID_COLUMN], cohort["baseline_octdatum"], relapse_dates, last_known)
    mri_tte = build_time_to_event(cohort[PATIENT_ID_COLUMN], cohort["baseline_octdatum"], mri_dates, last_known)
    cohort = cohort.merge(
        relapse_tte.rename(columns={"duration_years": "relapse_duration_years", "event": "relapse_event", "event_date": "relapse_event_date"}),
        on=PATIENT_ID_COLUMN, how="left",
    ).merge(
        mri_tte.rename(columns={"duration_years": "mri_duration_years", "event": "mri_event", "event_date": "mri_event_date"}),
        on=PATIENT_ID_COLUMN, how="left",
    )

    baseline_edss_by_patient = dict(zip(cohort[PATIENT_ID_COLUMN], cohort["baseline_edss"]))
    baseline_date_by_patient = dict(zip(cohort[PATIENT_ID_COLUMN], cohort["baseline_octdatum"]))
    edss_tte = build_time_to_first_edss_worsening(df_ms, baseline_edss_by_patient, baseline_date_by_patient)
    cohort = cohort.merge(
        edss_tte.rename(columns={"duration_years": "edss_worsening_duration_years", "event": "edss_worsening_event", "event_date": "edss_worsening_event_date"}),
        on=PATIENT_ID_COLUMN, how="left",
    )

    print(f"ON-history eye exclusion: {excl_stats['n_eyes_excluded']}/{excl_stats['n_eyes_total']} eyes excluded; "
          f"{excl_stats['n_patients_fully_excluded']} patient(s) fully excluded.")
    return cohort


def run_check2_events_by_subtype(cohort: pd.DataFrame) -> None:
    print("\n=== CHECK 2: events by MS subtype (on the final analysis cohort) ===")
    subtype_labels = {1: "RRMS", 2: "PPMS", 3: "SPMS"}
    for outcome, event_col, dur_col in [
        ("First relapse after baseline", "relapse_event", "relapse_duration_years"),
        ("First new MRI activity after baseline", "mri_event", "mri_duration_years"),
    ]:
        print(f"\n{outcome}:")
        for code, label in subtype_labels.items():
            sub = cohort[cohort[DIAGNOSIS_COLUMN] == code]
            n_defined = int(sub[event_col].notna().sum())
            n_events = int(sub[event_col].sum())
            print(f"  {label:<6} events={n_events} / n_with_defined_outcome={n_defined} (n_total={len(sub)})")
        n_defined_all = int(cohort[event_col].notna().sum())
        n_events_all = int(cohort[event_col].sum())
        print(f"  {'All MS':<6} events={n_events_all} / n_with_defined_outcome={n_defined_all} (n_total={len(cohort)})")


def fit_cox_hr_per_sd(
    df: pd.DataFrame,
    feature_col: str,
    duration_col: str,
    event_col: str,
    confounders: list[str],
    penalizer: float = 0.1,
) -> dict:
    """outcome ~ standardized feature + standardized confounders (same
    standardize-everything-continuous convention as
    explainability/feature_association.adjusted_association_test), fit via
    lifelines CoxPHFitter. Returns HR per SD, 95% CI, p, n, n_events."""
    cols = [feature_col] + confounders
    sub = df[cols + [duration_col, event_col]].dropna().copy()
    n, n_events = len(sub), int(sub[event_col].sum())

    if n_events == 0:
        # No events at all -> zero partial-likelihood information; lifelines'
        # penalizer would otherwise converge trivially to HR=1.000 (a
        # ridge-prior artifact, not an estimate from data) rather than erroring,
        # so this is caught explicitly instead of reporting a vacuous HR/CI/p.
        return {"feature": feature_col, "n": n, "n_events": n_events, "error": "zero events in this cohort -- cannot fit",
                "hr": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}

    dropped_constant = []
    for c in cols:
        std = sub[c].std()
        if std <= 1e-8:
            dropped_constant.append(c)
        else:
            sub[c] = (sub[c] - sub[c].mean()) / std
    if feature_col in dropped_constant:
        return {"feature": feature_col, "n": n, "n_events": n_events, "error": "zero variance in this subset", "hr": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}
    fit_cols = [c for c in cols if c not in dropped_constant]

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(sub[fit_cols + [duration_col, event_col]], duration_col=duration_col, event_col=event_col)
    row = cph.summary.loc[feature_col]
    return {
        "feature": feature_col, "n": n, "n_events": n_events, "error": None,
        "hr": float(row["exp(coef)"]), "ci_low": float(row["exp(coef) lower 95%"]), "ci_high": float(row["exp(coef) upper 95%"]),
        "p_value": float(row["p"]), "dropped_constant_confounders": dropped_constant,
    }


def print_cox_result(label: str, r: dict) -> None:
    if r.get("error"):
        print(f"  {label:<28} n={r['n']:>4} events={r['n_events']:>3}  SKIPPED ({r['error']})")
    else:
        print(f"  {label:<28} n={r['n']:>4} events={r['n_events']:>3}  "
              f"HR/SD={r['hr']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]  p={r['p_value']:.4f}")


def run_analysis(cohort: pd.DataFrame) -> dict:
    print("\n=== ANALYSIS: Cox PH models, HR per SD, adjusted for age/sex/disease duration ===")
    results = {}
    for outcome_name, dur_col, event_col in [
        ("relapse", "relapse_duration_years", "relapse_event"),
        ("mri_activity", "mri_duration_years", "mri_event"),
    ]:
        print(f"\n--- Outcome: time to first {'relapse' if outcome_name == 'relapse' else 'new MRI activity'} after baseline ---")
        for cohort_name, codes in COHORTS.items():
            sub = cohort[cohort[DIAGNOSIS_COLUMN].isin(codes)]
            print(f" [{cohort_name}]")
            for biomarker_name, col in BIOMARKERS.items():
                r = fit_cox_hr_per_sd(sub, col, dur_col, event_col, CONFOUNDERS)
                results[(outcome_name, cohort_name, biomarker_name)] = r
                print_cox_result(biomarker_name, r)

    for outcome_name in ["relapse", "mri_activity"]:
        keys = [(outcome_name, c, b) for c in COHORTS for b in BIOMARKERS]
        fittable = [k for k in keys if not np.isnan(results[k]["p_value"])]
        holm = adjust_pvalues([results[k]["p_value"] for k in fittable], "holm") if fittable else []
        holm_by_key = dict(zip(fittable, holm))
        print(f"\nHolm correction within the '{outcome_name}' outcome family (n={len(fittable)} fittable of {len(keys)}):")
        for k in keys:
            p_holm = holm_by_key.get(k, float("nan"))
            results[k]["p_holm"] = float(p_holm)
            if k in holm_by_key:
                print(f"  {k[1]:<8} {k[2]:<6} raw p={results[k]['p_value']:.4f} -> Holm p={p_holm:.4f}")
            else:
                print(f"  {k[1]:<8} {k[2]:<6} SKIPPED from Holm family ({results[k]['error']})")
    return results


def compare_to_kraemer(results: dict) -> None:
    print("\n=== Comparison to Kraemer et al. 2024's reported findings ===")
    claims = [
        ("pRNFL predicts relapses", "relapse", "All MS", "pRNFL"),
        ("mRNFL predicts relapses", "relapse", "All MS", "mRNFL"),
        ("mRNFL predicts MRI activity in RRMS", "mri_activity", "RRMS", "mRNFL"),
        ("GCIPL predicts MRI activity in RRMS", "mri_activity", "RRMS", "GCIPL"),
        ("GCIPL predicts MRI activity in PPMS", "mri_activity", "PPMS", "GCIPL"),
    ]
    for claim, outcome, cohort_name, biomarker in claims:
        r = results.get((outcome, cohort_name, biomarker))
        if r is None or r.get("error"):
            print(f"  {claim:<42} -> could not be fit here ({r.get('error') if r else 'no result'}).")
            continue
        direction = "lower biomarker -> higher hazard" if r["hr"] < 1 else "higher biomarker -> higher hazard"
        sig_raw = "significant" if r["p_value"] < 0.05 else "not significant"
        sig_holm = "significant" if r.get("p_holm", 1.0) < 0.05 else "not significant"
        print(f"  {claim:<42} -> this run: HR/SD={r['hr']:.3f} [{r['ci_low']:.3f},{r['ci_high']:.3f}], "
              f"raw p={r['p_value']:.4f} ({sig_raw}), Holm p={r.get('p_holm', float('nan')):.4f} ({sig_holm}), {direction}.")


def run_edss_sensitivity(cohort: pd.DataFrame) -> dict:
    print("\n=== SENSITIVITY: Cox time-to-first-unconfirmed-EDSS-worsening (All MS), GCIPL_new ===")
    n_undefined_bin = int((cohort["baseline_edss"] == 0.5).sum())
    print(f"Patients excluded for the undefined threshold bin (baseline EDSS==0.5): {n_undefined_bin}")
    r = fit_cox_hr_per_sd(cohort, GCIPL_COLUMN, "edss_worsening_duration_years", "edss_worsening_event", CONFOUNDERS)
    print_cox_result("GCIPL_new", r)
    return r


def main():
    parser = argparse.ArgumentParser(description="Kraemer MS-OCT: Cox models of pRNFL/mRNFL/GCIPL predicting relapse/MRI activity.")
    parser.add_argument("--reference-xlsx", type=Path,
                         default=MS_OCT_LARGE_RAW_DIR / "source_data" / "NCOMMS-22-06020F_SourceData.xlsx")
    parser.add_argument("--penalizer", type=float, default=0.1)
    args = parser.parse_args()

    df = load_main_data(args.reference_xlsx)
    df_ms = df[df[DIAGNOSIS_COLUMN].isin(MS_DIAGNOSIS_CODES)].reset_index(drop=True)
    print(f"[run_ms_oct_large_relapse_mri_cox_test] MS patients only: {df_ms[PATIENT_ID_COLUMN].nunique()} patients, {len(df_ms)} rows.")

    run_check1_column_structure(df_ms)

    print("\nBuilding the analysis cohort (baseline/ON-exclusion/eye-averaging + date-derived outcomes)...")
    cohort = build_cohort(df_ms)
    print(f"Analysis cohort: n={len(cohort)} MS patients.")

    run_check2_events_by_subtype(cohort)

    results = run_analysis(cohort)
    compare_to_kraemer(results)

    print("\n=== EDSS eye-consistency check (for the sensitivity model, same tolerance as the revised prognosis test) ===")
    edss_check = check_edss_consistency_and_validity(df_ms)
    excluded_ids = sorted({v["patient_id"] for v in edss_check["inconsistent_visits"]})
    print(f"Invalid (non-half-point) EDSS values: {edss_check['n_invalid_values']}")
    print(f"Patients with an EDSS eye disagreement: {len(excluded_ids)} -> {excluded_ids}")
    if edss_check["n_invalid_values"] > 0 or len(excluded_ids) > MAX_EDSS_DISAGREEMENT_EXCLUSIONS:
        print(f"STOPPING sensitivity analysis: EDSS consistency check failed.", file=sys.stderr)
        sys.exit(1)
    cohort_edss = cohort[~cohort[PATIENT_ID_COLUMN].isin(excluded_ids)]
    run_edss_sensitivity(cohort_edss)


if __name__ == "__main__":
    main()
