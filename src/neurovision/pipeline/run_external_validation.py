"""
Pre-specified external validation: freeze a GC-IPL model in one cohort and
test it, untouched, in another. Every earlier AUROC in this project came
from cross-validation inside one cohort. This asks what survives a move to
an independent cohort with its own scanner protocol and segmentation, and
why it fails where it fails.

METHOD (fixed before looking at any result, 2026-10-28):
  Cohorts as FINDINGS_LOG sections 11-13: Kraemer (GCIPL, device
  segmentation, n = 470), He 2019 (GCIP from manual delineations, n = 35),
  Boudriot 2022 (mgcipl, n = 135), Boudriot 2024 (gcipl, Iowa segmentation,
  n = 223). One row per participant. Covariates are not used: He has age
  for only 26 of 35 and no reliable sex link, so every frozen model is
  GC-IPL alone.

  (1) PRIMARY, independent MS cohorts. Development Kraemer, validation He.
      a. Frozen model: scaler + logistic regression (as cv_pass, default
         L2, C = 1) fit once on all of Kraemer, applied unchanged to He.
         Reported in He: AUROC, calibration slope, calibration-in-the-large
         (as run_model_reporting), Brier score; patient-level bootstrap 95%
         CIs over He (1000, seed 0), predictions held fixed.
         Discrimination counts as transported if the lower CI bound of the
         He AUROC is above 0.5.
      b. Frozen cut-off: the 5th percentile of GC-IPL in Kraemer controls
         (95% specificity there). Sensitivity and specificity in He with
         Wilson 95% CIs.
      c. Measurement shift: He control mean minus Kraemer control mean
         GC-IPL (Welch 95% CI), and the same for patients.
  (2) SECONDARY, reverse direction: development He, validation Kraemer,
      same a-c (cut-off = 5th percentile of He controls).
  (3) SECONDARY, technical transport in schizophrenia: development
      Boudriot 2022, validation Boudriot 2024, same a-c. The releases share
      participants and differ in segmentation, so this tests transport
      across segmentation software, not to a new population.
  (4) SECONDARY, consistency of the standardized effect (Hedges g,
      controls minus patients, so positive = thinner in patients), each
      with a patient-level bootstrap 95% CI (1000, seed 0):
      a. Kraemer vs He (same disease, independent cohorts): difference in
         g with a bootstrap CI from independent resamples, and Cochran's Q
         p (bootstrap SEs).
      b. Kraemer (MS) vs Boudriot 2022 (schizophrenia): same statistics.
         A difference whose CI excludes 0 would mean the size of the
         thinning differs by disease; a CI including 0 means no difference
         was shown, not that the effects are equal.
  Nothing else is computed.

Usage:
    python -m neurovision.pipeline.run_external_validation --kraemer-xlsx K --he-raw-dir H \\
        --boudriot-csv B22 --boudriot2024-dir B24
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.proportion import proportion_confint

from neurovision.config import MS_OCT_RAW_DIR, RANDOM_SEED
from neurovision.data.ms_oct_large_reader import GCIPL_COLUMN, PATIENT_ID_COLUMN
from neurovision.data.preprocessing import apply_clinical_scaler, fit_clinical_scaler
from neurovision.evaluation.metrics import auroc
from neurovision.pipeline.run_audit_corrections import he_cohort
from neurovision.pipeline.run_model_reporting import calibration_in_the_large, calibration_slope
from neurovision.pipeline.run_normative_gcipl_zscore import (
    DEFAULT_BOUDRIOT_CSV,
    DEFAULT_KRAEMER_XLSX,
    build_boudriot_cohort,
    build_kraemer_cohort,
)
from neurovision.pipeline.run_schizophrenia_oct_2024_robustness import DEFAULT_DATA_DIR, load_cohort
from neurovision.stats.bootstrap import bootstrap_ci
from neurovision.stats.effect_size import hedges_g
from neurovision.stats.incremental import brier_score

N_BOOTSTRAP = 1000
SEED = 0


def standard(df: pd.DataFrame, value_col: str, pid_col: str) -> pd.DataFrame:
    out = pd.DataFrame({"pid": df[pid_col].to_numpy(), "label": df["label"].to_numpy(),
                        "gcipl": df[value_col].to_numpy(dtype=float)})
    return out.dropna().reset_index(drop=True)


def frozen_model(dev: pd.DataFrame, val: pd.DataFrame) -> None:
    scaler = fit_clinical_scaler(dev, ["gcipl"])
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED).fit(
        apply_clinical_scaler(dev, ["gcipl"], scaler), dev["label"].to_numpy(dtype=int))
    probs = model.predict_proba(apply_clinical_scaler(val, ["gcipl"], scaler))[:, 1]
    labels, pids = val["label"].to_numpy(dtype=int), val["pid"].to_numpy()
    print(f"  a. frozen model (intercept {model.intercept_[0]:+.3f}, {model.coef_[0][0]:+.3f} per SD; "
          f"development mean {scaler.mean_[0]:.2f}, SD {scaler.scale_[0]:.2f} um)")
    for name, fn in [("AUROC", auroc), ("calibration slope", calibration_slope),
                     ("calibration-in-the-large", calibration_in_the_large), ("Brier score", brier_score)]:
        ci = bootstrap_ci(fn, labels, probs, n_bootstrap=N_BOOTSTRAP, patient_ids=pids, seed=SEED)
        extra = ""
        if name == "AUROC":
            extra = f" -> discrimination {'TRANSPORTED' if ci['ci_low'] > 0.5 else 'not shown to transport'}"
        print(f"     {name}: {ci['point_estimate']:+.3f} [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}]{extra}")
    print(f"     mean predicted risk {probs.mean():.3f} vs observed prevalence {labels.mean():.3f} "
          f"(development prevalence {dev['label'].mean():.3f})")


def frozen_cutoff(dev: pd.DataFrame, val: pd.DataFrame) -> None:
    cut = float(np.percentile(dev.loc[dev["label"] == 0, "gcipl"], 5))
    pos = val["gcipl"] < cut
    pats, cons = val["label"] == 1, val["label"] == 0
    tp, tn = int((pos & pats).sum()), int((~pos & cons).sum())
    sens_ci = proportion_confint(tp, int(pats.sum()), method="wilson")
    spec_ci = proportion_confint(tn, int(cons.sum()), method="wilson")
    print(f"  b. frozen cut-off {cut:.2f} um (5th percentile of development controls): "
          f"sensitivity {tp}/{int(pats.sum())} = {tp / pats.sum():.3f} [{sens_ci[0]:.3f}, {sens_ci[1]:.3f}]; "
          f"specificity {tn}/{int(cons.sum())} = {tn / cons.sum():.3f} [{spec_ci[0]:.3f}, {spec_ci[1]:.3f}]")


def shift(dev: pd.DataFrame, val: pd.DataFrame) -> None:
    for label, name in [(0, "controls"), (1, "patients")]:
        a, b = val.loc[val["label"] == label, "gcipl"], dev.loc[dev["label"] == label, "gcipl"]
        t = stats.ttest_ind(a, b, equal_var=False)
        ci = t.confidence_interval()
        print(f"  c. {name}: validation mean {a.mean():.2f} (n={len(a)}) minus development mean {b.mean():.2f} "
              f"(n={len(b)}) = {a.mean() - b.mean():+.2f} um [{ci.low:+.2f}, {ci.high:+.2f}]")


def transport(title: str, dev: pd.DataFrame, val: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    print(f"  development n={len(dev)} ({int(dev['label'].sum())} patients); "
          f"validation n={len(val)} ({int(val['label'].sum())} patients)")
    frozen_model(dev, val)
    frozen_cutoff(dev, val)
    shift(dev, val)


def g_controls_minus_patients(labels: np.ndarray, values: np.ndarray) -> float:
    return hedges_g(values[labels == 0], values[labels == 1])


def boot_g(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    labels, values = df["label"].to_numpy(dtype=int), df["gcipl"].to_numpy()
    out = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(df), len(df))
        if len(np.unique(labels[idx])) < 2:
            continue
        out.append(g_controls_minus_patients(labels[idx], values[idx]))
    return np.array(out)


def compare_g(title: str, a_name: str, a: pd.DataFrame, b_name: str, b: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    rng = np.random.default_rng(SEED)
    ga, gb = (g_controls_minus_patients(d["label"].to_numpy(dtype=int), d["gcipl"].to_numpy()) for d in (a, b))
    ba, bb = boot_g(a, rng), boot_g(b, rng)
    for name, g, bs in [(a_name, ga, ba), (b_name, gb, bb)]:
        print(f"  {name}: Hedges g {g:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    m = min(len(ba), len(bb))
    diff = ba[:m] - bb[:m]
    se_a, se_b = ba.std(ddof=1), bb.std(ddof=1)
    w = np.array([1 / se_a ** 2, 1 / se_b ** 2])
    pooled = float((w * np.array([ga, gb])).sum() / w.sum())
    q = float((w * (np.array([ga, gb]) - pooled) ** 2).sum())
    print(f"  difference {a_name} minus {b_name}: {ga - gb:+.3f} "
          f"[{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]; "
          f"Cochran Q {q:.3f}, p {stats.chi2.sf(q, 1):.4f}")


def main():
    parser = argparse.ArgumentParser(description="Frozen-model external validation of GC-IPL.")
    parser.add_argument("--kraemer-xlsx", type=Path, default=DEFAULT_KRAEMER_XLSX)
    parser.add_argument("--he-raw-dir", type=Path, default=MS_OCT_RAW_DIR)
    parser.add_argument("--boudriot-csv", type=Path, default=DEFAULT_BOUDRIOT_CSV)
    parser.add_argument("--boudriot2024-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    print(f"[run_external_validation] {N_BOOTSTRAP} bootstrap, seed {SEED}")

    k_df, _ = build_kraemer_cohort(args.kraemer_xlsx)
    kraemer = standard(k_df, GCIPL_COLUMN, PATIENT_ID_COLUMN)
    he_df, he_col = he_cohort(args.he_raw_dir)
    he = standard(he_df, he_col, "pid")
    b22_df, _ = build_boudriot_cohort(args.boudriot_csv)
    b22 = standard(b22_df, "mgcipl", "id")
    b24 = standard(load_cohort(args.boudriot2024_dir), "gcipl", "id")

    transport("(1) PRIMARY: develop in Kraemer, validate in He 2019", kraemer, he)
    transport("(2) SECONDARY: develop in He 2019, validate in Kraemer", he, kraemer)
    transport("(3) SECONDARY: develop in Boudriot 2022, validate in Boudriot 2024 (same cohort, new segmentation)",
              b22, b24)
    compare_g("(4a) SECONDARY: effect size, MS Kraemer vs MS He 2019", "Kraemer", kraemer, "He 2019", he)
    compare_g("(4b) SECONDARY: effect size, MS Kraemer vs schizophrenia Boudriot 2022", "Kraemer", kraemer,
              "Boudriot 2022", b22)


if __name__ == "__main__":
    main()
