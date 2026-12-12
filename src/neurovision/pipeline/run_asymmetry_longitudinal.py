"""
Pre-specified analyses of inter-eye asymmetry, GC-IPL change over time,
and pilot sample sizes. FINDINGS_LOG section 17 showed that the normative
GC-IPL z-score misses early, mild MS (missed patients had 3.0 vs 10.8
years of disease, EDSS 2.0 vs 3.5): one cross-sectional value tracks
accumulated damage. A research review (2026-10-28) asked whether two
things clinicians already look at do better: the difference between a
person's two eyes, which the 2024 McDonald criteria now accept as
evidence of optic nerve involvement (inter-eye GC-IPL difference >= 4 um,
Saidha et al. and Montalban et al., Lancet Neurol 2025), and the change
in GC-IPL across repeated scans.

METHOD (fixed before looking at any result, 2026-10-28):
  Inter-eye difference (IED) = |GC-IPL right - GC-IPL left| in people
  with both eyes measured at the same visit. Flag: IED >= 4 um. Wilson
  95% CIs for proportions throughout.

  (A) PRIMARY 1, McDonald IED in Kraemer (Spectralis). Baseline visit as
      select_baseline_included_rows (OCT_included == 1, lowest Sequenz).
      All eyes are used, including eyes with optic neuritis history:
      the criterion is meant to detect optic nerve involvement, clinical
      or not. Fisher exact test of the flag rate, MS vs controls;
      specificity in controls, sensitivity overall and by subtype; AUROC
      of IED as a raw score (bootstrap CI, 1000, seed 0). Secondary:
      (A2) sensitivity in early MS (disease duration <= 2 years at
      baseline); (A3) the combined rule "normative z < -1.645 OR IED >=
      4" vs z alone, on people with both values, z as FINDINGS_LOG
      section 17B (age + sex + center, held out, 20 repeats, seeds 0-19,
      eye-averaged optic-neuritis-free eyes): sensitivity and
      specificity of each, exact McNemar on patients and on controls,
      and the IED flag rate among patients the z-score misses; (A4) the
      IED flag rate MS vs controls restricted to people whose two eyes
      are both free of optic neuritis history. Disease duration is taken
      from the first baseline eye row; a patient whose eye rows disagree
      is set missing and counted.
  (B) SECONDARY, is asymmetry MS-specific? Same IED >= 4 flag, patients
      vs controls (Fisher), in Boudriot 2022 (Cirrus mgcipl, eye rows)
      and Boudriot 2024 (GCL + IPL, ETDRS-area-weighted per eye).
      Section 13 found mean thinning in both MS and schizophrenia; this
      asks whether asymmetry separates them. The 4 um threshold was set
      on Spectralis, so the Cirrus result is read with that caveat.
  (C) PRIMARY 2, GC-IPL change over time in Kraemer. All OCT_included ==
      1 visits. An eye is used only if it is free of optic neuritis
      history at every included visit (apply_on_history_eye_exclusion
      applied per row; an eye excluded at any visit is dropped from all
      visits, so an eye never enters a series part-way). Per eye: OLS
      slope of GC-IPL on years since that eye's first included visit,
      if the eye has >= 2 visits spanning >= 1 year. Per person: the
      mean of their eye slopes (um/year). Primary: Mann-Whitney, MS vs
      controls. Secondary:
      (C2) each subtype vs controls (Mann-Whitney, Holm over 3);
      (C3) individual monitoring flag: slope below the 5th percentile of
           control slopes (a control is scored against the other
           controls, leave-one-out); flag rate in controls and patients,
           and among patients the baseline z-score misses (section 17B z,
           as in A3);
      (C4) slope in MS patients with vs without EDSS worsening
           (compute_baseline_and_final_edss and
           compute_edss_worsening_outcome, as the prognosis tests):
           Mann-Whitney, and the OR per SD of slope adjusted for age,
           sex, baseline EDSS and follow-up years. Both measured over
           the same years, so this is concurrent tracking, not
           prediction.
      Holm over the 2 primaries (A Fisher p, C Mann-Whitney p).
  (D) PILOT SAMPLE SIZES, computed, not tested: (D1) controls needed for
      a Wilson 95% CI half-width <= 0.05 around a specificity of 0.95
      and of the observed combined-rule specificity; (D2) patients
      needed for half-width <= 0.10 around the observed IED and combined
      sensitivities; (D3) per-group n for 80% power, two-sided alpha
      0.05, to detect the observed IED flag-rate difference MS vs
      controls (Cohen's h, normal approximation).
  Nothing else is computed.

Usage:
    python -m neurovision.pipeline.run_asymmetry_longitudinal --kraemer-xlsx K \\
        --boudriot-csv B22 --boudriot2024-dir B24
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint

from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    DIAGNOSIS_COLUMN,
    DISEASE_DURATION_COLUMN,
    EYE_SIDE_COLUMN,
    GCIPL_COLUMN,
    OCT_INCLUDED_COLUMN,
    PATIENT_ID_COLUMN,
    SEX_COLUMN,
    VISIT_COLUMN,
    VISIT_DATE_COLUMN,
    apply_on_history_eye_exclusion,
    compute_baseline_and_final_edss,
    compute_edss_worsening_outcome,
    load_main_data,
    select_baseline_included_rows,
)
from neurovision.data.schizophrenia_oct_2024_reader import (
    DIAGNOSIS_GROUP,
    GCL_PREFIX,
    IPL_PREFIX,
    area_weighted_mean,
    load_clinical,
    load_oct,
)
from neurovision.data.schizophrenia_oct_reader import assign_combined_group, load_raw
from neurovision.evaluation.metrics import auroc
from neurovision.pipeline.run_normative_gcipl_zscore import (
    DEFAULT_BOUDRIOT_CSV,
    DEFAULT_KRAEMER_XLSX,
    build_kraemer_cohort,
    complete_cases,
)
from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import DEFAULT_DATA_DIR
from neurovision.stats.bootstrap import bootstrap_ci
from neurovision.stats.hardening import adjust_pvalues, seeded_group_splits
from neurovision.stats.normative import NORMATIVE_Z_CUTOFF, repeated_normative_zscore_cv

IED_CUTOFF_UM = 4.0
EARLY_MS_YEARS = 2.0
MIN_SPAN_YEARS = 1.0
N_REPEATS = 20
N_BOOTSTRAP = 1000
SEED = 0
SUBTYPES = {1: "RRMS", 2: "PPMS", 3: "SPMS"}


def wilson(k: int, n: int) -> str:
    lo, hi = proportion_confint(k, n, method="wilson")
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def fisher(flag: pd.Series, label: pd.Series) -> float:
    table = pd.crosstab(label, flag).reindex(index=[0, 1], columns=[False, True], fill_value=0)
    return float(stats.fisher_exact(table.to_numpy())[1])


def inter_eye(eyes: pd.DataFrame, pid: str, eye: str, value: str) -> pd.DataFrame:
    """One row per person with both eyes measured: IED and its flag."""
    wide = eyes.dropna(subset=[value]).pivot_table(index=pid, columns=eye, values=value, aggfunc="first")
    if wide.shape[1] != 2:
        raise RuntimeError(f"expected 2 eye codes, found {list(wide.columns)}")
    wide = wide.dropna()
    return pd.DataFrame({"ied": (wide.iloc[:, 0] - wide.iloc[:, 1]).abs()}).assign(
        flag=lambda d: d["ied"] >= IED_CUTOFF_UM).reset_index()


def heldout_z(xlsx: Path) -> pd.DataFrame:
    """Section 17B normative z per Kraemer participant."""
    k, covs = build_kraemer_cohort(xlsx)
    k = complete_cases(k, GCIPL_COLUMN, covs)
    labels, pids = k["label"].to_numpy(dtype=int), k[PATIENT_ID_COLUMN].to_numpy()
    z = repeated_normative_zscore_cv(
        k, GCIPL_COLUMN, covs, "label",
        split_fn=lambda s: seeded_group_splits(labels, pids, seed=s), n_repeats=N_REPEATS, base_seed=SEED)["z_mean"]
    return pd.DataFrame({PATIENT_ID_COLUMN: k[PATIENT_ID_COLUMN].to_numpy(), "z": z, "z_flag": z < NORMATIVE_Z_CUTOFF})


def first_per_patient(rows: pd.DataFrame, col: str) -> pd.Series:
    per = rows.groupby(PATIENT_ID_COLUMN)[col]
    conflict = per.nunique(dropna=True) > 1
    if conflict.any():
        print(f"  {col}: eye rows disagree for {int(conflict.sum())} patient(s); set missing")
    return per.first().mask(conflict)


# ---------------------------------------------------------------- (A)
def kraemer_asymmetry(raw: pd.DataFrame, zdf: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    print("\n=== (A) PRIMARY 1: McDonald inter-eye GC-IPL difference >= 4 um (Kraemer, baseline, all eyes) ===")
    base = select_baseline_included_rows(raw)
    ied = inter_eye(base, PATIENT_ID_COLUMN, EYE_SIDE_COLUMN, GCIPL_COLUMN)
    person = pd.DataFrame({DIAGNOSIS_COLUMN: base.groupby(PATIENT_ID_COLUMN)[DIAGNOSIS_COLUMN].first(),
                           "duration": first_per_patient(base, DISEASE_DURATION_COLUMN)}).reset_index()
    df = ied.merge(person, on=PATIENT_ID_COLUMN)
    df["label"] = (df[DIAGNOSIS_COLUMN] > 0).astype(int)
    con, pat = df[df["label"] == 0], df[df["label"] == 1]
    p = fisher(df["flag"], df["label"])
    print(f"  {len(df)} people with both eyes ({len(pat)} MS, {len(con)} controls)")
    print(f"  median IED: MS {pat['ied'].median():.2f} um, controls {con['ied'].median():.2f} um")
    print(f"  specificity {wilson(int((~con['flag']).sum()), len(con))}")
    print(f"  sensitivity {wilson(int(pat['flag'].sum()), len(pat))}")
    for code, name in SUBTYPES.items():
        s = pat[pat[DIAGNOSIS_COLUMN] == code]
        print(f"    {name}: {wilson(int(s['flag'].sum()), len(s))}")
    print(f"  Fisher exact p {p:.3g}")
    ci = bootstrap_ci(auroc, df["label"].to_numpy(), df["ied"].to_numpy(), n_bootstrap=N_BOOTSTRAP,
                      patient_ids=df[PATIENT_ID_COLUMN].to_numpy(), seed=SEED)
    print(f"  AUROC of IED as a raw score {ci['point_estimate']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")

    print(f"\n--- (A2) early MS, disease duration <= {EARLY_MS_YEARS:g} years ---")
    early = pat[pat["duration"] <= EARLY_MS_YEARS]
    print(f"  IED sensitivity {wilson(int(early['flag'].sum()), len(early))}")

    print("\n--- (A3) combined rule: z < -1.645 OR IED >= 4, vs z alone ---")
    both = df.merge(zdf, on=PATIENT_ID_COLUMN, how="inner")
    both["combined"] = both["z_flag"] | both["flag"]
    print(f"  {len(both)} people with both values ({int(both['label'].sum())} MS)")
    for label, name in [(1, "sensitivity"), (0, "specificity")]:
        g = both[both["label"] == label]
        hit = (lambda c: g[c]) if label == 1 else (lambda c: ~g[c])
        print(f"  {name}: z alone {wilson(int(hit('z_flag').sum()), len(g))}; "
              f"combined {wilson(int(hit('combined').sum()), len(g))}")
        table = pd.crosstab(g["z_flag"], g["combined"]).reindex(index=[False, True], columns=[False, True], fill_value=0)
        print(f"    exact McNemar p {mcnemar(table.to_numpy(), exact=True).pvalue:.3g}")
    missed = both[(both["label"] == 1) & ~both["z_flag"]]
    print(f"  IED flag among patients the z-score misses: {wilson(int(missed['flag'].sum()), len(missed))}")
    early_both = both[(both["label"] == 1) & (both["duration"] <= EARLY_MS_YEARS)]
    print(f"  early MS: z alone {wilson(int(early_both['z_flag'].sum()), len(early_both))}; "
          f"combined {wilson(int(early_both['combined'].sum()), len(early_both))}")

    print("\n--- (A4) people whose two eyes are both free of optic neuritis history ---")
    kept, _ = apply_on_history_eye_exclusion(base)
    clean = inter_eye(kept, PATIENT_ID_COLUMN, EYE_SIDE_COLUMN, GCIPL_COLUMN).merge(
        df[[PATIENT_ID_COLUMN, "label"]], on=PATIENT_ID_COLUMN)
    c0, c1 = clean[clean["label"] == 0], clean[clean["label"] == 1]
    print(f"  specificity {wilson(int((~c0['flag']).sum()), len(c0))}; sensitivity {wilson(int(c1['flag'].sum()), len(c1))}; "
          f"Fisher p {fisher(clean['flag'], clean['label']):.3g}")
    return p, both


# ---------------------------------------------------------------- (B)
def schizophrenia_asymmetry(b22_csv: Path, b24_dir: Path) -> None:
    print("\n=== (B) SECONDARY: is asymmetry MS-specific? (schizophrenia cohorts) ===")
    raw = load_raw(b22_csv)
    ied = inter_eye(raw, "id", "eye", "mgcipl")
    group = raw.groupby("id")["diagnosis"].first().pipe(assign_combined_group)
    sets = [("Boudriot 2022 (Cirrus)", ied.merge(group.rename("group").reset_index(), on="id"))]
    oct_df = load_oct(b24_dir / "oct.csv")
    oct_df["gcipl"] = area_weighted_mean(oct_df, GCL_PREFIX) + area_weighted_mean(oct_df, IPL_PREFIX)
    clinical = load_clinical(b24_dir / "clinical.csv")
    g24 = clinical.set_index("id")["diagnosis"].map(DIAGNOSIS_GROUP).rename("group").reset_index()
    sets.append(("Boudriot 2024 (Iowa)", inter_eye(oct_df, "id", "eye", "gcipl").merge(g24, on="id")))
    for name, df in sets:
        df = df[df["group"].notna()]
        df = df.assign(label=(df["group"] == "patient").astype(int))
        con, pat = df[df["label"] == 0], df[df["label"] == 1]
        print(f"  {name}: median IED patients {pat['ied'].median():.2f} vs controls {con['ied'].median():.2f} um; "
              f"flag rate patients {wilson(int(pat['flag'].sum()), len(pat))}, "
              f"controls {wilson(int(con['flag'].sum()), len(con))}; Fisher p {fisher(df['flag'], df['label']):.3g}")


# ---------------------------------------------------------------- (C)
def eye_slopes(raw: pd.DataFrame) -> pd.DataFrame:
    inc = raw[raw[OCT_INCLUDED_COLUMN] == 1]
    kept, _ = apply_on_history_eye_exclusion(inc)
    key = [PATIENT_ID_COLUMN, EYE_SIDE_COLUMN]
    all_rows = inc.groupby(key).size()
    kept_rows = kept.groupby(key).size().reindex(all_rows.index, fill_value=0)
    clean_eyes = all_rows.index[kept_rows == all_rows]
    rows = kept.set_index(key).loc[clean_eyes].reset_index().dropna(subset=[GCIPL_COLUMN, VISIT_DATE_COLUMN])
    out = []
    for (pid, eye), g in rows.groupby(key):
        t = (g[VISIT_DATE_COLUMN] - g[VISIT_DATE_COLUMN].min()).dt.days.to_numpy() / 365.25
        if len(g) < 2 or t.max() < MIN_SPAN_YEARS:
            continue
        out.append({PATIENT_ID_COLUMN: pid, "slope": float(np.polyfit(t, g[GCIPL_COLUMN].to_numpy(dtype=float), 1)[0]),
                    "span": float(t.max())})
    eyes = pd.DataFrame(out)
    print(f"  eyes free of optic neuritis at every visit: {len(clean_eyes)}; with >= 2 visits over >= "
          f"{MIN_SPAN_YEARS:g} year: {len(eyes)}")
    person = eyes.groupby(PATIENT_ID_COLUMN).agg(slope=("slope", "mean"), span=("span", "max")).reset_index()
    info = select_baseline_included_rows(raw).groupby(PATIENT_ID_COLUMN)[[DIAGNOSIS_COLUMN, AGE_COLUMN, SEX_COLUMN]].first()
    return person.merge(info.reset_index(), on=PATIENT_ID_COLUMN)


def longitudinal(raw: pd.DataFrame, zdf: pd.DataFrame) -> float:
    print("\n=== (C) PRIMARY 2: GC-IPL change per year (Kraemer, optic-neuritis-free eyes) ===")
    df = eye_slopes(raw)
    df["label"] = (df[DIAGNOSIS_COLUMN] > 0).astype(int)
    con, pat = df[df["label"] == 0], df[df["label"] == 1]
    p = float(stats.mannwhitneyu(pat["slope"], con["slope"]).pvalue)
    print(f"  {len(pat)} MS, {len(con)} controls; median follow-up {df['span'].median():.2f} years")
    print(f"  slope median [IQR] um/year: MS {pat['slope'].median():+.3f} "
          f"[{pat['slope'].quantile(.25):+.3f}, {pat['slope'].quantile(.75):+.3f}], controls {con['slope'].median():+.3f} "
          f"[{con['slope'].quantile(.25):+.3f}, {con['slope'].quantile(.75):+.3f}]; Mann-Whitney p {p:.3g}")

    print("\n--- (C2) by subtype vs controls (Holm over 3) ---")
    ps = [float(stats.mannwhitneyu(pat.loc[pat[DIAGNOSIS_COLUMN] == c, "slope"], con["slope"]).pvalue) for c in SUBTYPES]
    for (code, name), pv, h in zip(SUBTYPES.items(), ps, adjust_pvalues(ps, "holm")):
        s = pat.loc[pat[DIAGNOSIS_COLUMN] == code, "slope"]
        print(f"  {name}: n={len(s)}, median {s.median():+.3f} um/year, p {pv:.3g}, Holm p {h:.3g}")

    print("\n--- (C3) monitoring flag: slope below the control 5th percentile ---")
    cs = con["slope"].to_numpy()
    cut = float(np.percentile(cs, 5))
    loo = np.array([v < np.percentile(np.delete(cs, i), 5) for i, v in enumerate(cs)])
    pat_flag = pat["slope"] < cut
    print(f"  control 5th percentile {cut:+.3f} um/year")
    print(f"  controls flagged (leave-one-out) {wilson(int(loo.sum()), len(cs))}")
    print(f"  MS flagged {wilson(int(pat_flag.sum()), len(pat))}")
    m = pat.assign(flag=pat_flag).merge(zdf, on=PATIENT_ID_COLUMN, how="inner")
    missed = m[~m["z_flag"]]
    print(f"  among MS the baseline z-score misses: {wilson(int(missed['flag'].sum()), len(missed))}")

    print("\n--- (C4) slope vs EDSS worsening over the same years (concurrent, not predictive) ---")
    edss = compute_baseline_and_final_edss(raw[raw[DIAGNOSIS_COLUMN] > 0])
    edss["worse"] = compute_edss_worsening_outcome(edss["baseline_edss"], edss["final_edss"])
    w = pat.merge(edss, on=PATIENT_ID_COLUMN).dropna(subset=["worse", "baseline_edss", "follow_up_years"])
    a, b = w.loc[w["worse"] == 1, "slope"], w.loc[w["worse"] == 0, "slope"]
    print(f"  worsened n={len(a)}, median {a.median():+.3f}; stable n={len(b)}, median {b.median():+.3f} um/year; "
          f"Mann-Whitney p {stats.mannwhitneyu(a, b).pvalue:.3g}")
    x = pd.DataFrame({"slope_z": (w["slope"] - w["slope"].mean()) / w["slope"].std(), "age": w[AGE_COLUMN],
                      "female": (w[SEX_COLUMN] == 0).astype(float), "edss0": w["baseline_edss"],
                      "fu": w["follow_up_years"]})
    fit = sm.GLM(w["worse"].to_numpy(dtype=float), sm.add_constant(x), family=sm.families.Binomial()).fit()
    lo, hi = np.exp(fit.conf_int().loc["slope_z"])
    print(f"  adjusted OR per SD of slope {np.exp(fit.params['slope_z']):.3f} [{lo:.3f}, {hi:.3f}], "
          f"p {fit.pvalues['slope_z']:.3g}")
    return p


# ---------------------------------------------------------------- (D)
def n_for_halfwidth(p: float, half: float, stable: int = 10) -> int:
    """Smallest n whose Wilson 95% half-width, (upper - lower) / 2, is at most `half`.

    Corrected 2026-10-28 after review: the count is rounded toward 0.5 (the
    wider interval) and the target must also hold for the next `stable`
    sample sizes, so a lucky rounding at one n is not reported.
    """
    def ok(n):
        k = int(np.floor(p * n)) if p > 0.5 else int(np.ceil(p * n))
        lo, hi = proportion_confint(k, n, method="wilson")
        return (hi - lo) / 2 <= half
    for n in range(5, 20000):
        if all(ok(m) for m in range(n, n + stable + 1)):
            return n
    raise RuntimeError("no n found")


def fisher_power(n: int, p1: float, p0: float, alpha: float = 0.05) -> float:
    """Exact power of a two-sided Fisher test with n per group (added 2026-10-28)."""
    x = np.arange(n + 1)
    w1, w0 = stats.binom.pmf(x, n, p1), stats.binom.pmf(x, n, p0)
    power = 0.0
    for a in x[w1 > 1e-12]:
        for b in x[w0 > 1e-12]:
            if stats.fisher_exact([[a, n - a], [b, n - b]])[1] < alpha:
                power += w1[a] * w0[b]
    return float(power)


def n_for_fisher_power(p1: float, p0: float, target: float = 0.80) -> int:
    for n in range(5, 1000):
        if fisher_power(n, p1, p0) >= target:
            return n
    raise RuntimeError("no n found")


def pilot_sizes(both: pd.DataFrame) -> None:
    print("\n=== (D) PILOT SAMPLE SIZES (computed, not tested) ===")
    con, pat = both[both["label"] == 0], both[both["label"] == 1]
    spec_c = float((~con["combined"]).mean())
    print(f"  D1 controls for +/-0.05 around specificity 0.95: {n_for_halfwidth(0.95, 0.05)}; "
          f"around observed combined {spec_c:.3f}: {n_for_halfwidth(spec_c, 0.05)}")
    for name, col in [("IED", "flag"), ("combined", "combined")]:
        s = float(pat[col].mean())
        print(f"  D2 patients for +/-0.10 around {name} sensitivity {s:.3f}: {n_for_halfwidth(s, 0.10)}")
    p1, p0 = float(pat["flag"].mean()), float(con["flag"].mean())
    for c in sorted({p0, 0.01, 0.03}):
        print(f"  D3 IED flag rate {p1:.3f} vs control rate {c:.3f}: "
              f"{n_for_fisher_power(p1, c)} per group for 80% power (exact two-sided Fisher, alpha 0.05)")


def main():
    parser = argparse.ArgumentParser(description="Inter-eye asymmetry, GC-IPL change and pilot sizes.")
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    parser.add_argument("--boudriot2024-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    print(f"[run_asymmetry_longitudinal] IED cut-off {IED_CUTOFF_UM:g} um, {N_REPEATS} repeats, "
          f"{N_BOOTSTRAP} bootstrap, seed {SEED}")
    raw = load_main_data(args.kraemer_xlsx)
    zdf = heldout_z(args.kraemer_xlsx)
    p_a, both = kraemer_asymmetry(raw, zdf)
    schizophrenia_asymmetry(args.boudriot_csv, args.boudriot2024_dir)
    p_c = longitudinal(raw, zdf)
    pilot_sizes(both)
    print("\n=== Holm over the 2 primaries ===")
    for name, pv, h in zip(["(A) IED flag, MS vs controls", "(C) GC-IPL slope, MS vs controls"], [p_a, p_c],
                           adjust_pvalues([p_a, p_c], "holm")):
        print(f"  {name}: p {pv:.3g}, Holm p {h:.3g} -> {'SHOWN' if h < 0.05 else 'not shown'}")


if __name__ == "__main__":
    main()
