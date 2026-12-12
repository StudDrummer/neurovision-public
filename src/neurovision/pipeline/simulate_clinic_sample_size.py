"""
Design simulation for the pre-specified clinic test (FINDINGS_LOG §21), written for
manuscript v4.2 (2026-11-27). It computes operating characteristics of candidate designs.
It produces NO result about GC-IPL and changes no analysis. Whether any criterion is
adopted is the authors' decision.

P2 (local norms): how often does the specificity criterion pass, when
  - the local normative equation (GC-IPL ~ age + sex) has to be FITTED on clinic controls,
  - the controls' age and sex follow the Kraemer control distribution,
  - a fraction of enrolled controls give no usable scan,
  - and the reference-development controls are either the same people scored out of fold
    (design D1, internal 5-fold CV) or different people (design D2, split: N_ref build the
    equation, N_val independent validation controls are scored once)?
  Truth scenarios for the control residuals:
    residuals resampled from the Kraemer control fit (within-centre); a fraction pi of controls
    is shifted down by 40 um (a gross unmodelled thinning, e.g. a segmentation failure or unrecognised optic neuropathy), and
    pi is calibrated so that the TRUE specificity -- that of the rule fitted on a very large
    reference sample from the same population -- is 0.95 (S95), 0.90 (S90) or 0.85 (S85).
    (Kraemer residuals alone give a true specificity of about 0.97, lighter-tailed than normal.)
  Criteria: two-sided 95% Clopper-Pearson lower bound >= 0.85, and >= 0.90.

P3 (inter-eye flag, IED >= 4 um): Wilson half-width of sensitivity at 0.20 and power of a
  two-sided Fisher exact test of flag rate MS vs controls, controls' rate 0, 1 or 3%.

P4 (combined rule vs P2 alone, paired in the same patients): the combined rule flags a
  superset of P2, so discordant pairs are one-directional (b10 = 0) and the exact McNemar
  p = 2 * 0.5^b01; power = P(b01 >= 6). Also the Wilson half-width of the gain, and the
  number of controls needed to bound the extra false-positive rate.

Usage: python -m neurovision.pipeline.simulate_clinic_sample_size --kraemer-xlsx K [--n-sim 2000]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom, fisher_exact

from neurovision.data.ms_oct_large_reader import AGE_COLUMN, GCIPL_COLUMN, SEX_COLUMN
from neurovision.pipeline.run_normative_gcipl_zscore import build_kraemer_cohort, complete_cases

Z = -1.645
SHIFT = 40.0


def cp_lower(k, n, a=0.05):
    return np.where(k > 0, beta.ppf(a / 2, np.maximum(k, 1e-9), n - k + 1), 0.0)


def ols(X, y):
    Xd = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    r = y - Xd @ b
    return b, np.sqrt(r @ r / (len(y) - Xd.shape[1]))


def pred(b, X):
    return np.column_stack([np.ones(len(X)), X]) @ b


class World:
    def __init__(self, k):
        c = k[k["label"] == 0]
        covs = [AGE_COLUMN, SEX_COLUMN] + [x for x in c.columns if x.startswith("center_")]
        X = c[covs].astype(float).to_numpy()
        y = c[GCIPL_COLUMN].to_numpy(float)
        b, s = ols(X, y)
        self.resid = y - pred(b, X)
        self.agesex = c[[AGE_COLUMN, SEX_COLUMN]].astype(float).to_numpy()
        # a single-clinic "true" equation: Kraemer age and sex slopes, centre effects removed
        self.b = np.array([b[0], b[1], b[2]])
        self.sd = s
        print(f"  Kraemer controls n={len(c)}: age slope {b[1]:+.3f} um/y, sex {b[2]:+.2f} um, "
              f"within-centre residual SD {s:.2f} um")

    def draw(self, rng, n, pi):
        i = rng.integers(0, len(self.agesex), n)
        X = self.agesex[i]
        e = self.resid[rng.integers(0, len(self.resid), n)]
        e = e - SHIFT * (rng.random(n) < pi)
        return X, pred(self.b, X) + e

    def true_spec(self, pi, rng, n=400_000):
        # specificity of the FITTED rule when the equation and SD are estimated from a very
        # large reference sample drawn from the same (possibly contaminated) population
        X, y = self.draw(rng, n, pi)
        b, s = ols(X, y)
        X2, y2 = self.draw(rng, n, pi)
        return float(np.mean((y2 - pred(b, X2)) / s >= Z))


def calibrate_pi(w, target, rng):
    lo, hi = 0.03, 0.20  # true specificity decreases monotonically in this range
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if w.true_spec(mid, rng) > target else (lo, mid)
    return (lo + hi) / 2


def d1_spec(w, rng, n, pi):
    X, y = w.draw(rng, n, pi)
    fold = rng.permutation(np.arange(n) % 5)
    ok = 0
    for f in range(5):
        tr, te = fold != f, fold == f
        b, s = ols(X[tr], y[tr])
        ok += int(np.sum((y[te] - pred(b, X[te])) / s >= Z))
    return ok


def d2_spec(w, rng, n_ref, n_val, pi):
    Xr, yr = w.draw(rng, n_ref, pi)
    b, s = ols(Xr, yr)
    Xv, yv = w.draw(rng, n_val, pi)
    return int(np.sum((yv - pred(b, Xv)) / s >= Z))


def usable(rng, n, miss):
    return int(rng.binomial(n, 1 - miss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kraemer-xlsx", type=Path, required=True)
    ap.add_argument("--n-sim", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(20261127)
    k, covs = build_kraemer_cohort(a.kraemer_xlsx)
    k = complete_cases(k, GCIPL_COLUMN, covs)
    w = World(k)
    pis = {"S95": calibrate_pi(w, 0.95, rng), "S90": calibrate_pi(w, 0.90, rng), "S85": calibrate_pi(w, 0.85, rng)}
    for s, pi in pis.items():
        print(f"  scenario {s}: contamination pi={pi:.3f}, true specificity of the fitted rule "
              f"{w.true_spec(pi, rng):.3f}")

    print("\n=== P2: probability the criterion passes (rows: design, enrolled controls, missing-scan rate) ===")
    print("design | enrolled | missing | median usable | " + " | ".join(
        f"{s} LB>={c}" for s in pis for c in (0.85, 0.90)) + " | mean est. spec S95")
    designs = []
    for n in (100, 130, 160, 200, 250, 300):
        designs.append(("D1 internal CV", n, None))
        for frac in (0.5,):
            designs.append((f"D2 split {int(frac * 100)}/{int(100 - frac * 100)}", n, frac))
    for n_ref in (60, 100):
        for n_val in (100, 150, 200):
            designs.append((f"D2 ref {n_ref} + val", n_ref + n_val, n_ref))
    for name, n, frac in designs:
        for miss in (0.10, 0.20):
            out, med, est = [], [], []
            for s, pi in pis.items():
                p85 = p90 = 0
                for _ in range(a.n_sim):
                    if frac is None:
                        nu = usable(rng, n, miss)
                        ok, nv = d1_spec(w, rng, nu, pi), nu
                    else:
                        nr = int(round(n * frac)) if frac < 1 else frac
                        nr_u, nv = usable(rng, nr, miss), usable(rng, n - nr, miss)
                        ok = d2_spec(w, rng, nr_u, nv, pi)
                    lb = float(cp_lower(ok, nv))
                    p85 += lb >= 0.85
                    p90 += lb >= 0.90
                    if s == "S95":
                        med.append(nv)
                        est.append(ok / nv)
                out += [p85 / a.n_sim, p90 / a.n_sim]
            print(f"{name} | {n} | {miss:.0%} | {int(np.median(med))} | " + " | ".join(f"{x:.2f}" for x in out)
                  + f" | {np.mean(est):.3f}")

    print("\n=== P3: inter-eye flag (IED >= 4 um) ===")
    for n in (60, 90, 120, 150):
        p = 0.20
        hw = 1.96 * np.sqrt(p * (1 - p) / n)
        print(f"  {n} MS with both eyes: sensitivity 0.20 +/- {hw:.3f} (normal approx.)")
    for pc in (0.0, 0.01, 0.03):
        for n in (40, 50, 60, 80, 100):
            hits = 0
            for _ in range(a.n_sim):
                x1, x0 = rng.binomial(n, 0.20), rng.binomial(n, pc)
                hits += fisher_exact([[x1, n - x1], [x0, n - x0]])[1] < 0.05
            print(f"  Fisher power, {n} per group, MS 0.20 vs controls {pc:.2f}: {hits / a.n_sim:.2f}")
    for n in (60, 90, 120, 150, 200):
        print(f"  {n} controls, 0 flagged: one-sided 97.5% upper bound of false-flag rate {1 - 0.025 ** (1 / n):.3f}")

    print("\n=== P4: combined rule vs P2 alone (paired, patients) ===")
    for g in (0.06, 0.08, 0.10):
        for n in (60, 90, 120, 150, 200):
            power = 1 - binom.cdf(5, n, g)
            hw = 1.96 * np.sqrt(g * (1 - g) / n)
            print(f"  gain {g:.2f}, {n} patients: P(exact McNemar p<0.05) = P(b01>=6) {power:.2f}; "
                  f"gain 95% half-width about {hw:.3f}; lower bound > 0.05 at expected b01 needs "
                  f"half-width < {g - 0.05:.2f}")
    print("  extra false positives in controls (P4 specificity cost): same bound as P3's control row above")


if __name__ == "__main__":
    main()
