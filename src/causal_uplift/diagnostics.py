"""Training-only diagnostics for nuisance models and exploratory heterogeneity."""

from math import erfc, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .data import FEATURES
from .estimation import mean_interval
from .policy import evaluate_policy, top_fraction_probabilities


def oof_model_diagnostics(train: pd.DataFrame, mu: np.ndarray,
                          folds: int = 5, seed: int = 42, bins: int = 8):
    """Evaluate observed-arm OOF predictions against OOF constant-rate baselines.

    This function never fits models or accesses the test split.  The baseline
    probability for each row is estimated from its *other* training folds.
    """
    n = len(train)
    if mu.shape != (n, 2) or not np.isfinite(mu).all():
        raise ValueError("mu must contain two finite predictions per training row")
    treatment = train["treatment"].to_numpy(dtype=int)
    outcome = train["visit"].to_numpy(dtype=int)
    if not np.isin(treatment, [0, 1]).all() or not np.isin(outcome, [0, 1]).all():
        raise ValueError("Expected binary treatment and outcome")

    # Reconstruct the very same stratified folds used by crossfit().
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    baseline = np.full(n, np.nan)
    for tr, val in cv.split(train[FEATURES], treatment):
        for arm in (0, 1):
            arm_rate = outcome[tr][treatment[tr] == arm].mean()
            selected = val[treatment[val] == arm]
            baseline[selected] = arm_rate
    if not np.isfinite(baseline).all():
        raise RuntimeError("The cross-fitted baseline has missing predictions")

    observed_prob = np.clip(mu[np.arange(n), treatment], 1e-5, 1 - 1e-5)
    performance, calibration = [], []
    for arm in (0, 1):
        mask = treatment == arm
        y, pred, base = outcome[mask], observed_prob[mask], baseline[mask]
        performance.append({
            "arm": "Control" if arm == 0 else "Men's email",
            "n": int(mask.sum()),
            "observed_rate": float(y.mean()),
            "brier_model": float(brier_score_loss(y, pred)),
            "brier_constant": float(brier_score_loss(y, base)),
            "logloss_model": float(log_loss(y, pred, labels=[0, 1])),
            "logloss_constant": float(log_loss(y, base, labels=[0, 1])),
            "auc_model": float(roc_auc_score(y, pred)),
        })
        # Equal-count bins rather than equal-width bins: no empty extremes.
        ranks = pd.Series(pred).rank(method="first")
        bin_id = pd.qcut(ranks, q=min(bins, len(pred)), labels=False)
        cal = pd.DataFrame({"bin": np.asarray(bin_id, dtype=int),
                            "prediction": pred, "visit": y})
        for b, group in cal.groupby("bin", sort=True):
            calibration.append({
                "arm": "Control" if arm == 0 else "Men's email",
                "bin": int(b) + 1,
                "n": len(group),
                "predicted": float(group["prediction"].mean()),
                "observed": float(group["visit"].mean()),
            })
    return pd.DataFrame(performance), pd.DataFrame(calibration)


def _holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm family-wise adjustment for the listed exploratory contrasts."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    m = len(p_values)
    ordered = np.maximum.accumulate((m - np.arange(m)) * p_values[order])
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = np.minimum(1, ordered)
    return adjusted


def subgroup_contrasts(train: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Predefined disjoint-group differences using cross-fitted AIPW scores.

    These are exploratory, normal-approximation intervals. They are not a
    simultaneous inference procedure across every possible customer segment.
    """
    scores = np.asarray(scores, dtype=float)
    if len(scores) != len(train) or not np.isfinite(scores).all():
        raise ValueError("A finite cross-fitted AIPW score is required per row")
    high_history = (train["history"] >= train["history"].quantile(0.75))
    comparisons = [
        ("High vs other purchase history", high_history, ~high_history),
        ("Multichannel vs phone", train["channel"].eq("Multichannel"),
         train["channel"].eq("Phone")),
        ("New vs existing customers", train["newbie"].eq(1),
         train["newbie"].eq(0)),
    ]
    rows = []
    for label, positive, negative in comparisons:
        mask_a = positive.to_numpy(dtype=bool)
        mask_b = negative.to_numpy(dtype=bool)
        if (mask_a & mask_b).any() or mask_a.sum() < 2 or mask_b.sum() < 2:
            raise ValueError(f"Contrast groups must be disjoint and nonempty: {label}")
        a, b = scores[mask_a], scores[mask_b]
        diff = float(a.mean() - b.mean())
        se = float(sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
        p = erfc(abs(diff / se) / sqrt(2)) if se > 0 else float(diff == 0)
        rows.append({
            "contrast": label,
            "n_a": len(a), "n_b": len(b),
            "difference": diff,
            "se": se,
            "ci_low": diff - 1.96 * se,
            "ci_high": diff + 1.96 * se,
            "p_unadjusted": p,
        })
    result = pd.DataFrame(rows)
    result["p_holm"] = _holm_adjust(result["p_unadjusted"].to_numpy())

    # Holm-adjusted p-values accompany simultaneous family-wise coverage.
    # Bonferroni intervals remain valid even when contrasts are dependent.
    z = NormalDist().inv_cdf(1 - 0.05 / (2 * len(result)))
    result["ci_low_familywise"] = result["difference"] - z * result["se"]
    result["ci_high_familywise"] = result["difference"] + z * result["se"]
    return result


def oof_policy_comparison(train: pd.DataFrame, mu: np.ndarray,
                          scores: np.ndarray) -> tuple[pd.DataFrame, object]:
    """Exploratory training-OOF model/rule comparison; never a test estimate."""
    tau = np.asarray(mu[:, 1] - mu[:, 0])
    recent = -train["recency"].to_numpy(dtype=float)
    curve = evaluate_policy(tau, scores)
    simple = evaluate_policy(recent, scores)
    curve["recent_customer_gain"] = simple["gain"].to_numpy()
    paired = (top_fraction_probabilities(tau, 0.5)
              - top_fraction_probabilities(recent, 0.5)) * scores
    return curve, mean_interval(paired)
