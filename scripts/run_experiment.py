"""Run the randomized-trial uplift analysis and save reproducible outputs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from causal_uplift.data import load_hillstrom, summarize_trial
from causal_uplift.estimation import (aipw_score, crossfit, fit_outcome_models,
                                      mean_interval, predict_potential_outcomes)
from causal_uplift.plots import save_diagnostics, subgroup_table
from causal_uplift.policy import evaluate_policy, top_fraction_probabilities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/hillstrom.csv")
    parser.add_argument("--output", default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=70)
    args = parser.parse_args()

    data = load_hillstrom(args.data)
    train, test = train_test_split(
        data, test_size=0.2, random_state=args.seed, stratify=data["treatment"]
    )
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)

    # Cross-fitting is confined to the training split.
    _, train_scores = crossfit(train, folds=5, seed=args.seed, max_iter=args.max_iter)
    ate = mean_interval(train_scores)

    # The test outcomes are not used to fit either outcome model or choose a policy.
    models = fit_outcome_models(train, seed=args.seed, max_iter=args.max_iter)
    mu_test = predict_potential_outcomes(models, test)
    test_scores = aipw_score(test["visit"].to_numpy(),
                             test["treatment"].to_numpy(), mu_test)
    tau_test = mu_test[:, 1] - mu_test[:, 0]
    curve = evaluate_policy(tau_test, test_scores)
    # A non-ML baseline: prioritize customers who purchased most recently.
    recent = -test["recency"].to_numpy(dtype=float)
    heuristic_curve = evaluate_policy(recent, test_scores)
    curve["recent_customer_gain"] = heuristic_curve["gain"].to_numpy()
    half = curve.loc[np.isclose(curve["fraction"], 0.5)].iloc[0]
    difference = mean_interval(
        (top_fraction_probabilities(tau_test, 0.5)
         - top_fraction_probabilities(recent, 0.5)) * test_scores
    )
    subgroups = subgroup_table(train, train_scores)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / "policy_curve.csv", index=False)
    subgroups.to_csv(out / "subgroups.csv", index=False)
    save_diagnostics(subgroups, curve, ate, out / "causal_diagnostics.png")

    baseline = summarize_trial(train)
    metrics = {
        "seed": args.seed,
        "max_iter": args.max_iter,
        "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scikit_learn": sklearn.__version__},
        "train_n": len(train),
        "holdout_n": len(test),
        "train_arm_counts": {"control": baseline["control"], "treated": baseline["treated"]},
        "train_rct_ate": baseline["unadjusted_ate"],
        "train_crossfit_aipw": {"ate": ate.mean, "ci_low": ate.lower,
                                "ci_high": ate.upper},
        "holdout_aipw_ate": float(test_scores.mean()),
        "holdout_half_budget_recent_customer_gain": float(half["recent_customer_gain"]),
        "holdout_half_budget_model_minus_recent": {
            "gain": difference.mean, "ci_low": difference.lower, "ci_high": difference.upper,
        },
        "holdout_half_budget_policy_gain": {
            "gain": float(half["gain"]),
            "ci_low": float(half["ci_low"]),
            "ci_high": float(half["ci_high"]),
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"Train n={len(train):,} | holdout n={len(test):,}")
    print(f"RCT ATE (train): {100 * baseline['unadjusted_ate']:+.2f} pp")
    print(f"Cross-fitted AIPW (train): {100 * ate.mean:+.2f} pp "
          f"[95% CI: {100 * ate.lower:+.2f}, {100 * ate.upper:+.2f}]")
    print(f"Policy gain vs random (holdout, 50% budget): {100 * half['gain']:+.2f} pp "
          f"[95% CI: {100 * half['ci_low']:+.2f}, {100 * half['ci_high']:+.2f}]")
    print(f"Model minus recent-customer baseline: {100 * difference.mean:+.2f} pp "
          f"[95% CI: {100 * difference.lower:+.2f}, {100 * difference.upper:+.2f}]")
    print(f"Saved outputs to {out.resolve()}")


if __name__ == "__main__":
    main()
