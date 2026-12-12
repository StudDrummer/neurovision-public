"""Partial rank (Spearman) correlation adjusted for covariates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _residuals(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(y)), z]) if z.size else np.ones((len(y), 1))
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def partial_spearman(df: pd.DataFrame, x: str, y: str, covariates: list[str]) -> dict:
    """
    Rank-transform x, y and every covariate, regress the covariate ranks out
    of the x and y ranks, and correlate the residuals (Pearson). The p-value
    uses a t distribution with n - 2 - k degrees of freedom, k = number of
    covariates. Complete cases only. Returns {rho, p, n}.
    """
    d = df[[x, y] + covariates].dropna()
    n, k = len(d), len(covariates)
    if n - 2 - k < 1:
        return {"rho": float("nan"), "p": float("nan"), "n": n}
    ranks = d.rank()
    z = ranks[covariates].to_numpy(dtype=float)
    rx = _residuals(ranks[x].to_numpy(dtype=float), z)
    ry = _residuals(ranks[y].to_numpy(dtype=float), z)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    dof = n - 2 - k
    t = rho * np.sqrt(dof / max(1e-12, 1 - rho ** 2))
    return {"rho": rho, "p": float(2 * stats.t.sf(abs(t), dof)), "n": n}
