"""Honest policy evaluation using AIPW pseudo-outcomes on the test split."""

import numpy as np
import pandas as pd

from .estimation import mean_interval


def top_fraction_probabilities(tau: np.ndarray, fraction: float) -> np.ndarray:
    """Select the top fraction, randomizing uniformly at the cutoff tie.

    Uses predicted CATE only, never observed outcomes.
    """
    tau = np.asarray(tau, dtype=float)
    if len(tau) == 0 or not np.isfinite(tau).all() or not 0 <= fraction <= 1:
        raise ValueError("Invalid predicted effects or targeting fraction")
    n = len(tau)
    if fraction == 0:
        return np.zeros(n)
    if fraction == 1:
        return np.ones(n)
    k = fraction * n
    threshold = np.sort(tau)[::-1][int(np.floor(k))]
    above = tau > threshold
    tied = tau == threshold
    p = (k - above.sum()) / tied.sum()
    return above.astype(float) + tied.astype(float) * p


def evaluate_policy(tau: np.ndarray, aipw: np.ndarray, fractions=None) -> pd.DataFrame:
    """Expected extra visits per customer relative to random assignment at q.

    CI is a pointwise normal approximation conditional on the trained policy.
    """
    if fractions is None:
        fractions = np.linspace(0.05, 0.95, 19)
    if len(tau) != len(aipw):
        raise ValueError("tau and influence scores must have equal lengths")
    rows = []
    for q in fractions:
        pi = top_fraction_probabilities(tau, float(q))
        score = (pi - q) * aipw
        est = mean_interval(score)
        rows.append({"fraction": float(q), "gain": est.mean, "se": est.se,
                     "ci_low": est.lower, "ci_high": est.upper})
    return pd.DataFrame(rows)
