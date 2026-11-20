"""Hillstrom experiment: keep pre-campaign covariates only."""

from pathlib import Path

import pandas as pd

NUMERIC = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL = ["history_segment", "zip_code", "channel"]
FEATURES = NUMERIC + CATEGORICAL
ARMS = {"No E-Mail": 0, "Mens E-Mail": 1}


def load_hillstrom(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Download the original Hillstrom CSV first; see README.md."
        )
    df = pd.read_csv(path)
    required = set(FEATURES) | {"segment", "visit"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}. Use the original 12-column CSV.")

    # The women's-email arm is a separate intervention, not another control.
    df = df.loc[df["segment"].isin(ARMS)].copy()
    df["treatment"] = df["segment"].map(ARMS).astype("int8")
    for name in NUMERIC + ["visit"]:
        df[name] = pd.to_numeric(df[name], errors="raise")
    if not df["visit"].isin([0, 1]).all():
        raise ValueError("visit must be a binary outcome")
    if df["treatment"].nunique() != 2:
        raise ValueError("Both treatment and control must be present")
    for name in CATEGORICAL:
        df[name] = df[name].astype("string").str.strip()
    all_missing = [col for col in FEATURES if df[col].notna().sum() == 0]
    if all_missing:
        raise ValueError(f"Features entirely missing: {all_missing}")
    return df.reset_index(drop=True)


def summarize_trial(df: pd.DataFrame) -> dict:
    """Report arm sizes, response rates, and the unadjusted effect."""
    counts = df.groupby("treatment")["visit"].agg(["size", "mean"])
    return {
        "n": int(len(df)),
        "treated": int(counts.loc[1, "size"]),
        "control": int(counts.loc[0, "size"]),
        "treated_visit_rate": float(counts.loc[1, "mean"]),
        "control_visit_rate": float(counts.loc[0, "mean"]),
        "unadjusted_ate": float(counts.loc[1, "mean"] - counts.loc[0, "mean"]),
    }
