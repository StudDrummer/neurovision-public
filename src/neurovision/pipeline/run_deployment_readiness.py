"""
Pre-specified deployment-readiness analyses. A faculty review (2026-10-28)
asked what it would take to use GC-IPL where patients already are: how a
new site gets valid norms, who the score misses and why, whether image
quality matters, which part of the macula carries the signal, and whether
the other retinal layers add to GC-IPL. FINDINGS_LOG section 16 showed
that absolute GC-IPL does not transport between devices (control offsets
of 6-13 um), so the first question here is the one a clinic would ask:
how many local controls does it take to rebuild a valid norm?

METHOD (fixed before looking at any result, 2026-10-28):
  Cohorts as FINDINGS_LOG sections 13 and 16 (one row per participant):
  Kraemer (GCIPL_new, MS vs control), He 2019 (GCIP, manual), Boudriot
  2022 (mgcipl), Boudriot 2024 (gcipl = GCL + IPL, ETDRS-area-weighted).
  Cut-off throughout: z < -1.645 (95% specificity if the norm is valid).

  (A) PRIMARY, local norms.
    A1. He 2019, the cohort where the Kraemer cut-off failed (specificity
        9/14): z from He's own controls, unadjusted (age is missing for 9
        of 14 controls). A control's z uses the other 13 controls
        (leave-one-out); a patient's z uses all 14. Specificity and
        sensitivity with Wilson 95% CIs, beside the frozen Kraemer cut-off
        result of section 16 (0.64 / 0.76).
    A2. Local-sample-size curve in Kraemer (98 controls) and Boudriot 2024
        (128 controls). For k in 10, 20, 30, 50 and 2000 draws (seed 0):
        draw k controls as the site's reference sample, fit GC-IPL ~ age
        by OLS on them, z = (GC-IPL - predicted) / residual SD (ddof 2),
        and score the remaining controls (specificity) and all patients
        (sensitivity). Report the median and 5th percentile of specificity
        and the median sensitivity. Criterion: the smallest k whose
        5th-percentile specificity is >= 0.90 (a site unlucky enough to
        sit in the worst 5% of reference samples still keeps 90%
        specificity); if none, "more than 50".
  (B) SECONDARY, failure analysis (Kraemer MS patients). Held-out
      normative z as run_normative_gcipl_zscore (age + sex + center, 20
      repeats, seeds 0-19). Patients with z >= -1.645 are "missed".
      Missed vs flagged: subtype (chi-square, 3 x 2), disease duration
      and baseline EDSS (Mann-Whitney); Holm over these 3. Controls with
      z < -1.645 ("false alarms"): count and median age, descriptive.
  (C) SECONDARY, image quality (Boudriot 2022, mac_signal_strength,
      eye-averaged). Spearman rho of mgcipl with signal strength in
      controls. GC-IPL-only held-out AUROC (mean OOF probability, 20
      repeats) for signal <= cohort median vs > median, bootstrap CIs; and
      the Wald p of z(mgcipl) x high-signal in
        label ~ z(mgcipl) + age + female + high_signal + z x high_signal.
  (D) SECONDARY, where in the macula.
    D1. Boudriot 2024: GC-IPL (GCL + IPL) in the central subfield (Region
        1), inner ring (mean of Regions 2-5) and outer ring (mean of 6-9),
        per eye then averaged over eyes. Adjusted OR per SD with the
        section-10 covariates (age, sex, t1d, t2d, hypertension, smoking,
        BMI); Holm over 3. Quadrants are not used: the file does not say
        which region number is which quadrant.
    D2. He 2019, descriptive: each person's GCIP thickness map (49 B-scans
        x 1024 A-scans) averaged into a 7 x 8 grid of B-scan bands x
        A-scan bands; Hedges g (controls minus patients) per cell.
        Orientation along the A-scan axis is checked from the data, not
        assumed: the half with the thicker control RNFL is the nasal half
        (macular RNFL thickens toward the optic disc).
  (E) SECONDARY, multi-layer retinal model. Kraemer GCIPL vs GCIPL +
      mRNFL + pRNFL (complete cases); Boudriot 2022 mgcipl vs mgcipl +
      mrnfl + prnfl_mean. Mean OOF probability over 20 repeats on shared
      folds; AUROC of each with bootstrap CIs; paired bootstrap difference
      (1000, seed 0). A gain counts as shown if its CI excludes 0.
  (F) REFERENCE NORMS for a clinician-facing prototype: control-only OLS
      GC-IPL ~ age + female on all controls of Kraemer, Boudriot 2022 and
      Boudriot 2024: coefficients, residual SD, n and age range. Not a
      test.
  Nothing else is computed.

Usage:
    python -m neurovision.pipeline.run_deployment_readiness --kraemer-xlsx K --he-raw-dir H \\
        --boudriot-csv B22 --boudriot2024-dir B24
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from neurovision.config import MS_OCT_RAW_DIR
from neurovision.data.ms_oct_large_reader import (
    AGE_COLUMN,
    DIAGNOSIS_COLUMN,
    DISEASE_DURATION_COLUMN,
    EDSS_COLUMN,
    GCIPL_COLUMN,
    MRNFL_COLUMN,
    PATIENT_ID_COLUMN,
    PRNFL_COLUMN,
    SEX_COLUMN,
    apply_on_history_eye_exclusion,
    load_main_data,
    select_baseline_included_rows,
)
from neurovision.data.ms_oct_reader import B_SCAN_WIDTH, AXIAL_RESOLUTION_UM, build_ms_oct_manifest, load_patient_delineation
from neurovision.data.schizophrenia_oct_2024_reader import GCL_PREFIX, IPL_PREFIX, region_columns
from neurovision.evaluation.metrics import auroc
from neurovision.explainability.feature_association import adjusted_association_test
from neurovision.pipeline.run_audit_corrections import he_cohort
from neurovision.pipeline.run_normative_gcipl_zscore import (
    DEFAULT_BOUDRIOT_CSV,
    DEFAULT_KRAEMER_XLSX,
    build_boudriot_cohort,
    build_kraemer_cohort,
    complete_cases,
)
from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import CONFOUNDERS, DEFAULT_DATA_DIR, load_cohort
from neurovision.stats.bootstrap import bootstrap_ci, bootstrap_metric_difference
from neurovision.stats.effect_size import hedges_g
from neurovision.stats.hardening import adjust_pvalues, seeded_group_splits
from neurovision.stats.incremental import repeated_oof_probabilities
from neurovision.stats.normative import NORMATIVE_Z_CUTOFF, repeated_normative_zscore_cv

N_REPEATS = 20
N_BOOTSTRAP = 1000
N_DRAWS = 2000
SEED = 0
K_VALUES = [10, 20, 30, 50]


def wilson(k: int, n: int) -> str:
    lo, hi = proportion_confint(k, n, method="wilson")
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


# ---------------------------------------------------------------- (A)
def he_local_norm(he: pd.DataFrame, col: str) -> None:
    print("\n=== (A1) PRIMARY: He 2019 scored against its own controls (leave-one-out) ===")
    values, labels = he[col].to_numpy(dtype=float), he["label"].to_numpy(dtype=int)
    controls = values[labels == 0]
    z = np.empty(len(values))
    for i, (v, lab) in enumerate(zip(values, labels)):
        ref = controls[controls != v] if lab == 0 else controls
        if lab == 0 and len(ref) != len(controls) - 1:
            raise RuntimeError("duplicate control GCIP value; leave-one-out by value is ambiguous")
        z[i] = (v - ref.mean()) / ref.std(ddof=1)
    flagged = z < NORMATIVE_Z_CUTOFF
    print(f"  local norm: mean {controls.mean():.2f} um, SD {controls.std(ddof=1):.2f} um (n={len(controls)})")
    print(f"  specificity {wilson(int((~flagged & (labels == 0)).sum()), int((labels == 0).sum()))}")
    print(f"  sensitivity {wilson(int((flagged & (labels == 1)).sum()), int((labels == 1).sum()))}")
    print("  (frozen Kraemer cut-off, section 16: specificity 9/14 = 0.643, sensitivity 16/21 = 0.762)")


def local_sample_curve(name: str, df: pd.DataFrame, value_col: str, age_col: str) -> None:
    print(f"\n=== (A2) PRIMARY: local-sample-size curve, {name} ===")
    df = df.dropna(subset=[value_col, age_col]).reset_index(drop=True)
    con = df[df["label"] == 0]
    pat = df[df["label"] == 1]
    print(f"  {len(con)} controls, {len(pat)} patients; reference model GC-IPL ~ age on k sampled controls")
    rng = np.random.default_rng(SEED)
    first_ok = None
    for k in K_VALUES:
        spec, sens = [], []
        for _ in range(N_DRAWS):
            idx = rng.choice(len(con), size=k, replace=False)
            ref, test_con = con.iloc[idx], con.drop(con.index[idx])
            fit = sm.OLS(ref[value_col].to_numpy(dtype=float), sm.add_constant(ref[age_col].to_numpy(dtype=float))).fit()
            sd = np.sqrt(fit.ssr / (k - 2))

            def z(d: pd.DataFrame) -> np.ndarray:
                pred = fit.params[0] + fit.params[1] * d[age_col].to_numpy(dtype=float)
                return (d[value_col].to_numpy(dtype=float) - pred) / sd

            spec.append(float((z(test_con) >= NORMATIVE_Z_CUTOFF).mean()))
            sens.append(float((z(pat) < NORMATIVE_Z_CUTOFF).mean()))
        spec, sens = np.array(spec), np.array(sens)
        p5 = float(np.percentile(spec, 5))
        if first_ok is None and p5 >= 0.90:
            first_ok = k
        print(f"  k={k:>2}: specificity median {np.median(spec):.3f}, 5th percentile {p5:.3f}; "
              f"sensitivity median {np.median(sens):.3f} [IQR {np.percentile(sens, 25):.3f}-{np.percentile(sens, 75):.3f}]")
    print(f"  -> smallest k with 5th-percentile specificity >= 0.90: {first_ok if first_ok else 'more than 50'}")


# ---------------------------------------------------------------- (B)
def kraemer_clinical(xlsx: Path) -> pd.DataFrame:
    kept, _ = apply_on_history_eye_exclusion(select_baseline_included_rows(load_main_data(xlsx)))
    out = {}
    for col in (DISEASE_DURATION_COLUMN, EDSS_COLUMN):
        per = kept.groupby(PATIENT_ID_COLUMN)[col]
        conflict = per.nunique(dropna=True) > 1
        # Deviation logged in FINDINGS_LOG section 17, decided before any (B)
        # result was seen: one patient's two eye rows disagree on disease
        # duration by 10.2 years, so that value is set missing rather than
        # picked. More than one conflict means something else is wrong.
        if conflict.sum() > 1:
            raise RuntimeError(f"{col} differs between the eye rows of {int(conflict.sum())} baseline visits")
        out[col] = per.first().mask(conflict)
        if conflict.any():
            print(f"  {col}: eye rows disagree for {int(conflict.sum())} patient(s); set missing")
    return pd.DataFrame(out).reset_index()


def failure_analysis(k: pd.DataFrame, covariates: list[str], clinical: pd.DataFrame) -> None:
    print("\n=== (B) SECONDARY: who does the GC-IPL z-score miss? (Kraemer) ===")
    k = complete_cases(k, GCIPL_COLUMN, covariates)
    labels, pids = k["label"].to_numpy(dtype=int), k[PATIENT_ID_COLUMN].to_numpy()
    z = repeated_normative_zscore_cv(
        k, GCIPL_COLUMN, covariates, "label",
        split_fn=lambda s: seeded_group_splits(labels, pids, seed=s), n_repeats=N_REPEATS, base_seed=SEED)["z_mean"]
    k = k.assign(z=z, flagged=z < NORMATIVE_Z_CUTOFF).merge(clinical, on=PATIENT_ID_COLUMN, how="left")
    pats, cons = k[k["label"] == 1], k[k["label"] == 0]
    print(f"  patients flagged {int(pats['flagged'].sum())}/{len(pats)}; "
          f"controls flagged (false alarms) {int(cons['flagged'].sum())}/{len(cons)}, "
          f"median age {cons.loc[cons['flagged'], AGE_COLUMN].median():.1f} vs {cons[AGE_COLUMN].median():.1f} all controls")
    table = pd.crosstab(pats[DIAGNOSIS_COLUMN].map({1: "RRMS", 2: "PPMS", 3: "SPMS"}), pats["flagged"])
    print("  subtype x flagged:\n" + "\n".join("    " + line for line in table.to_string().splitlines()))
    ps = [stats.chi2_contingency(table.to_numpy())[1]]
    for col, label in [(DISEASE_DURATION_COLUMN, "disease duration"), (EDSS_COLUMN, "baseline EDSS")]:
        a = pats.loc[~pats["flagged"], col].dropna()
        b = pats.loc[pats["flagged"], col].dropna()
        ps.append(stats.mannwhitneyu(a, b).pvalue)
        print(f"  {label}: missed median {a.median():.2f} (n={len(a)}) vs flagged {b.median():.2f} (n={len(b)})")
    for (label, p), h in zip(zip(["subtype", "disease duration", "baseline EDSS"], ps), adjust_pvalues(ps, "holm")):
        print(f"  {label}: p {p:.4f}, Holm p {h:.4f} -> {'DIFFERS' if h < 0.05 else 'no difference shown'}")


# ---------------------------------------------------------------- (C)
def image_quality(b22: pd.DataFrame) -> None:
    print("\n=== (C) SECONDARY: image quality (Boudriot 2022, macular signal strength) ===")
    df = complete_cases(b22, "mgcipl", ["age", "is_female", "mac_signal_strength"])
    con = df[df["label"] == 0]
    r = stats.spearmanr(con["mgcipl"], con["mac_signal_strength"])
    print(f"  controls: rho(mgcipl, signal) {r.statistic:+.3f}, p {r.pvalue:.4f}, n={len(con)}")
    labels, pids = df["label"].to_numpy(dtype=int), df["id"].to_numpy()
    prob = repeated_oof_probabilities(df, labels, pids, {"C": ["mgcipl"]}, n_repeats=N_REPEATS, base_seed=SEED)["C"]
    median = df["mac_signal_strength"].median()
    high = (df["mac_signal_strength"] > median).to_numpy()
    for label, mask in [(f"signal <= {median:.1f}", ~high), (f"signal > {median:.1f}", high)]:
        ci = bootstrap_ci(auroc, labels[mask], prob[mask], n_bootstrap=N_BOOTSTRAP, patient_ids=pids[mask], seed=SEED)
        print(f"  {label}: {int(labels[mask].sum())} patients / {int((labels[mask] == 0).sum())} controls; "
              f"AUROC {ci['point_estimate']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")
    zg = (df["mgcipl"] - df["mgcipl"].mean()) / df["mgcipl"].std()
    x = pd.DataFrame({"z": zg, "age": df["age"], "female": df["is_female"], "high": high.astype(float),
                      "inter": zg * high})
    fit = sm.GLM(labels.astype(float), sm.add_constant(x), family=sm.families.Binomial()).fit()
    print(f"  interaction z(mgcipl) x high signal: ratio of ORs {np.exp(fit.params['inter']):.3f}, "
          f"p {fit.pvalues['inter']:.4f}")


# ---------------------------------------------------------------- (D)
def ring_cohort(data_dir: Path) -> pd.DataFrame:
    oct_df = pd.read_csv(data_dir / "oct.csv")
    gcipl = oct_df[region_columns(GCL_PREFIX)].to_numpy(dtype=float) + oct_df[region_columns(IPL_PREFIX)].to_numpy(dtype=float)
    rings = pd.DataFrame({"id": oct_df["id"], "central": gcipl[:, 0], "inner": gcipl[:, 1:5].mean(axis=1),
                          "outer": gcipl[:, 5:9].mean(axis=1)}).dropna()
    rings = rings.groupby("id")[["central", "inner", "outer"]].mean().reset_index()
    return load_cohort(data_dir).merge(rings, on="id", how="left")


def macular_rings(data_dir: Path) -> None:
    print("\n=== (D1) SECONDARY: GC-IPL by ETDRS ring (Boudriot 2024; Holm over 3) ===")
    df = ring_cohort(data_dir)
    res = [adjusted_association_test(df, feature_col=c, outcome_col="group_binary", confounders=CONFOUNDERS,
                                     standardize=True) for c in ("central", "inner", "outer")]
    for ring, r, h in zip(("central 1 mm", "inner ring 1-3 mm", "outer ring 3-6 mm"), res,
                          adjust_pvalues([r["p_value"] for r in res], "holm")):
        con, pat = df.loc[df["label"] == 0, r["feature"]], df.loc[df["label"] == 1, r["feature"]]
        print(f"  {ring}: control mean {con.mean():.2f} vs patient {pat.mean():.2f} um; n={r['n']}, "
              f"OR/SD {r['odds_ratio']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}], p {r['p_value']:.4f}, Holm p {h:.4f}")


def he_spatial_map(raw_dir: Path, rows: int = 7, cols: int = 8) -> None:
    print(f"\n=== (D2) SECONDARY: He 2019 GCIP map, {rows} x {cols} grid (descriptive) ===")
    manifest = build_ms_oct_manifest(raw_dir)
    maps, rnfl_halves, labels = [], [], []
    for _, row in manifest.iterrows():
        d = load_patient_delineation(row["mat_path"])
        thick = np.diff(d, axis=2) * AXIAL_RESOLUTION_UM  # (n_bscans, width, 8 layers)
        gcip, rnfl = thick[:, :, 1], thick[:, :, 0]
        b_edges = np.linspace(0, gcip.shape[0], rows + 1).astype(int)
        a_edges = np.linspace(0, B_SCAN_WIDTH, cols + 1).astype(int)
        maps.append(np.array([[np.nanmean(gcip[b_edges[i]:b_edges[i + 1], a_edges[j]:a_edges[j + 1]])
                               for j in range(cols)] for i in range(rows)]))
        half = B_SCAN_WIDTH // 2
        rnfl_halves.append((np.nanmean(rnfl[:, :half]), np.nanmean(rnfl[:, half:])))
        labels.append(int(row["label"]))
    maps, labels, halves = np.stack(maps), np.array(labels), np.array(rnfl_halves)
    left, right = halves[labels == 0].mean(axis=0)
    nasal = "high A-scan index" if right > left else "low A-scan index"
    print(f"  control RNFL: low-index half {left:.1f} um, high-index half {right:.1f} um -> nasal side = {nasal}")
    g = np.array([[hedges_g(maps[labels == 0, i, j], maps[labels == 1, i, j]) for j in range(cols)]
                  for i in range(rows)])
    print("  Hedges g per cell (rows = B-scan bands in file order; columns = A-scan bands, low to high index):")
    for i in range(rows):
        print("    " + " ".join(f"{v:+.2f}" for v in g[i]))
    print(f"  control GCIP per cell (um):")
    for i in range(rows):
        print("    " + " ".join(f"{v:5.1f}" for v in maps[labels == 0, i].mean(axis=0)))
    i, j = np.unravel_index(np.argmax(g), g.shape)
    print(f"  largest g {g[i, j]:+.2f} at row {i + 1}, column {j + 1}; median g {np.median(g):+.2f}; "
          f"cells with g > 0: {int((g > 0).sum())}/{g.size}")


# ---------------------------------------------------------------- (E)
def multilayer(name: str, df: pd.DataFrame, gc: str, layers: list[str], pid: str) -> None:
    print(f"\n=== (E) SECONDARY: multi-layer model, {name} ===")
    df = complete_cases(df, gc, layers)
    labels, pids = df["label"].to_numpy(dtype=int), df[pid].to_numpy()
    probs = repeated_oof_probabilities(df, labels, pids, {"gc": [gc], "all": [gc] + layers},
                                       n_repeats=N_REPEATS, base_seed=SEED)
    print(f"  n={len(df)} ({int(labels.sum())} patients)")
    for key, label in [("gc", gc), ("all", " + ".join([gc] + layers))]:
        ci = bootstrap_ci(auroc, labels, probs[key], n_bootstrap=N_BOOTSTRAP, patient_ids=pids, seed=SEED)
        print(f"  {label}: AUROC {ci['point_estimate']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")
    d = bootstrap_metric_difference(auroc, labels, probs["all"], probs["gc"], n_bootstrap=N_BOOTSTRAP,
                                    patient_ids=pids, seed=SEED)
    print(f"  gain from other layers: {d['point_diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] -> "
          f"{'SHOWN' if d['excludes_zero'] else 'not shown'}")


# ---------------------------------------------------------------- (F)
def reference_norm(name: str, df: pd.DataFrame, value_col: str, age_col: str, female: pd.Series) -> None:
    con = pd.DataFrame({"v": df[value_col], "age": df[age_col], "female": female})[df["label"] == 0].dropna()
    fit = sm.OLS(con["v"], sm.add_constant(con[["age", "female"]])).fit()
    sd = np.sqrt(fit.ssr / fit.df_resid)
    print(f"  {name}: GC-IPL = {fit.params['const']:.3f} {fit.params['age']:+.4f} x age "
          f"{fit.params['female']:+.3f} x female; residual SD {sd:.3f} um; n={len(con)}, "
          f"age {con['age'].min():.0f}-{con['age'].max():.0f}")


def main():
    parser = argparse.ArgumentParser(description="Deployment-readiness analyses for GC-IPL.")
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    parser.add_argument("--he-raw-dir", type=Path, default=MS_OCT_RAW_DIR)
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    parser.add_argument("--boudriot2024-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    print(f"[run_deployment_readiness] {N_REPEATS} repeats, {N_BOOTSTRAP} bootstrap, {N_DRAWS} draws, seed {SEED}")

    k_df, k_covs = build_kraemer_cohort(args.kraemer_xlsx)
    he_df, he_col = he_cohort(args.he_raw_dir)
    b22, _ = build_boudriot_cohort(args.boudriot_csv)
    b24 = load_cohort(args.boudriot2024_dir)

    he_local_norm(he_df, he_col)
    local_sample_curve("Kraemer", k_df, GCIPL_COLUMN, AGE_COLUMN)
    local_sample_curve("Boudriot 2024", b24, "gcipl", "age")
    failure_analysis(k_df, k_covs, kraemer_clinical(args.kraemer_xlsx))
    image_quality(b22)
    macular_rings(args.boudriot2024_dir)
    he_spatial_map(args.he_raw_dir)
    multilayer("Kraemer", k_df, GCIPL_COLUMN, [MRNFL_COLUMN, PRNFL_COLUMN], PATIENT_ID_COLUMN)
    multilayer("Boudriot 2022", b22, "mgcipl", ["mrnfl", "prnfl_mean"], "id")

    print("\n=== (F) Reference norms for the prototype (control-only OLS) ===")
    reference_norm("Kraemer (Spectralis, device segmentation)", k_df, GCIPL_COLUMN, AGE_COLUMN,
                   (k_df[SEX_COLUMN] == 0).astype(float))
    reference_norm("Boudriot 2022 (Cirrus, device segmentation)", b22, "mgcipl", "age", b22["is_female"])
    reference_norm("Boudriot 2024 (Iowa Reference Algorithms)", b24, "gcipl", "age", b24["is_female"])


if __name__ == "__main__":
    main()
