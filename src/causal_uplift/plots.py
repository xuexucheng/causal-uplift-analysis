"""Plots for treatment-effect heterogeneity and policy validation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .estimation import mean_interval


def subgroup_table(data: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    # Descriptive subgroups: overlapping groups are not independent tests.
    high_spend = data["history"] >= data["history"].quantile(0.75)
    masks = {
        "Phone": data["channel"].eq("Phone"),
        "Web": data["channel"].eq("Web"),
        "Multichannel": data["channel"].eq("Multichannel"),
        "New customers": data["newbie"].eq(1),
        "Existing customers": data["newbie"].eq(0),
        "Top quartile history": high_spend,
        "Other history": ~high_spend,
    }
    rows = []
    for label, mask in masks.items():
        estimate = mean_interval(scores[mask.to_numpy(dtype=bool)])
        rows.append({"subgroup": label, "n": estimate.n, "ate": estimate.mean,
                     "ci_low": estimate.lower, "ci_high": estimate.upper})
    return pd.DataFrame(rows)


def save_diagnostics(subgroups, policy, ate, path: str | Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained")
    y = np.arange(len(subgroups))
    ax1.errorbar(100 * subgroups["ate"], y,
                 xerr=np.array([100*(subgroups["ate"] - subgroups["ci_low"]),
                                100*(subgroups["ci_high"] - subgroups["ate"])]),
                 fmt="o", capsize=3, linewidth=1)
    ax1.axvline(100 * ate.mean, linestyle="--", linewidth=1, color="gray",
                label="Overall ATE")
    ax1.set(yticks=y, yticklabels=subgroups["subgroup"],
            xlabel="Estimated effect on visit rate (pp)",
            title="Subgroup treatment effects (exploratory)")
    ax1.invert_yaxis()
    ax1.legend(frameon=False, fontsize=8)

    x = policy["fraction"].to_numpy() * 100
    ax2.plot(x, policy["gain"].to_numpy() * 100, lw=1.9,
             label="Model targeting - random targeting")
    if "recent_customer_gain" in policy.columns:
        ax2.plot(x, policy["recent_customer_gain"].to_numpy() * 100,
                 lw=1.3, linestyle="-.", label="Recent-customer rule - random")
    ax2.fill_between(x, policy["ci_low"].to_numpy() * 100,
                     policy["ci_high"].to_numpy() * 100, alpha=0.17,
                     label="Pointwise 95% CI")
    ax2.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax2.set(xlabel="Contact budget (%)", ylabel="Incremental visits (pp)",
            title="Holdout targeting gain")
    ax2.legend(frameon=False, fontsize=8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
