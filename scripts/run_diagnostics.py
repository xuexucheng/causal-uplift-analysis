"""Inspect model quality on training rows only; leave the holdout untouched."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from causal_uplift.data import load_hillstrom
from causal_uplift.diagnostics import (
    oof_model_diagnostics, subgroup_contrasts, oof_policy_comparison,
)
from causal_uplift.estimation import crossfit, mean_interval


def save_figure(calibration, contrasts, path):
    fig, (ax_cal, ax_effect) = plt.subplots(
        1, 2, figsize=(10.6, 4.0), layout="constrained"
    )
    ax_cal.plot([0, 0.5], [0, 0.5], "--", color="0.55", lw=1,
                label="Ideal calibration")
    for label, group in calibration.groupby("arm", sort=False):
        ax_cal.plot(group["predicted"], group["observed"], "o-",
                    lw=1.4, ms=4, label=label)
    ax_cal.set(xlabel="OOF predicted visit probability",
               ylabel="Observed visit frequency",
               title="Out-of-fold calibration", xlim=(0, 0.5), ylim=(0, 0.5))
    ax_cal.legend(frameon=False, fontsize=8)

    ypos = np.arange(len(contrasts))
    effects = contrasts["difference"].to_numpy() * 100
    left = (contrasts["difference"] - contrasts["ci_low_familywise"]).to_numpy() * 100
    right = (contrasts["ci_high_familywise"] - contrasts["difference"]).to_numpy() * 100
    ax_effect.errorbar(effects, ypos, xerr=[left, right], fmt="o",
                       capsize=3, lw=1.3)
    ax_effect.axvline(0, ls="--", color="0.55", lw=1)
    ax_effect.set(yticks=ypos, yticklabels=contrasts["contrast"],
                  xlabel="Difference in treatment effect (pp)",
                  title="Subgroup contrasts (95% family-wise CI)")
    ax_effect.invert_yaxis()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/hillstrom.csv")
    parser.add_argument("--output", default="results/diagnostics")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=70)
    args = parser.parse_args()

    full = load_hillstrom(args.data)
    train, _ = train_test_split(
        full, test_size=0.2, stratify=full["treatment"], random_state=args.seed
    )
    train = train.reset_index(drop=True)
    # The split and folds match the original run; no test outcome is inspected.
    mu, scores = crossfit(train, folds=5, seed=args.seed, max_iter=args.max_iter)
    performance, calibration = oof_model_diagnostics(train, mu,
                                                       folds=5, seed=args.seed)
    contrasts = subgroup_contrasts(train, scores)
    curve, comparison = oof_policy_comparison(train, mu, scores)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    performance.to_csv(output / "oof_model_performance.csv", index=False)
    calibration.to_csv(output / "oof_calibration.csv", index=False)
    contrasts.to_csv(output / "subgroup_contrasts.csv", index=False)
    curve.to_csv(output / "oof_policy_curve.csv", index=False)
    save_figure(calibration, contrasts, output / "training_diagnostics.png")

    ate = mean_interval(scores)
    print(f"TRAINING-ONLY diagnostics: n={len(train):,}, AIPW ATE={100*ate.mean:+.2f} pp")
    print("\nOut-of-fold nuisance-model performance (smaller Brier/log loss is better):")
    print(performance.round(4).to_string(index=False))
    print("\nExploratory subgroup differences (pp; Bonferroni 95% family-wise CI; Holm p):")
    view = contrasts.copy()
    for key in ["difference", "ci_low_familywise", "ci_high_familywise"]:
        view[key] = (100 * view[key]).round(3)
    print(view[["contrast", "difference", "ci_low_familywise", "ci_high_familywise", "p_holm"]]
          .round(4).to_string(index=False))
    print("\nTRAINING OOF model minus recent-customer rule (50% budget): "
          f"{100*comparison.mean:+.2f} pp "
          f"[95% CI {100*comparison.lower:+.2f}, "
          f"{100*comparison.upper:+.2f}]")
    print("Exploratory only. Keep the already-inspected holdout result unchanged.")
    print(f"Saved training-only diagnostics to {output.resolve()}")


if __name__ == "__main__":
    main()
