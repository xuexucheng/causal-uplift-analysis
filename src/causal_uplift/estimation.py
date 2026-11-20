"""Cross-fitted nuisance models and efficient scores for randomized trials."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import CATEGORICAL, FEATURES, NUMERIC


@dataclass(frozen=True)
class Estimate:
    mean: float
    se: float
    lower: float
    upper: float
    n: int


def mean_interval(scores: np.ndarray) -> Estimate:
    values = np.asarray(scores, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Expected at least two finite scores")
    point = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    return Estimate(point, se, point - 1.96 * se, point + 1.96 * se, len(values))


def aipw_score(y: np.ndarray, t: np.ndarray, mu: np.ndarray,
               p: float = 0.5) -> np.ndarray:
    """AIPW influence scores for E[Y(1)-Y(0)].

    p is the known treatment probability under the two-arm randomized trial.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=int)
    mu = np.asarray(mu, dtype=float)
    if not 0 < p < 1 or mu.shape != (len(y), 2) or t.shape != y.shape:
        raise ValueError("Invalid propensity, treatment, or prediction shapes")
    return (mu[:, 1] - mu[:, 0]
            + t * (y - mu[:, 1]) / p
            - (1 - t) * (y - mu[:, 0]) / (1 - p))


def _outcome_model(seed: int, max_iter: int):
    preprocess = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), NUMERIC),
            ("cat", make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ), CATEGORICAL),
        ],
        remainder="drop",
    )
    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        max_leaf_nodes=15,
        min_samples_leaf=120,
        learning_rate=0.06,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=seed,
    )
    return make_pipeline(preprocess, model)


def fit_outcome_models(train: pd.DataFrame, seed=42, max_iter=70):
    """Two outcome models, each with preprocessing fit on its own training arm."""
    models = []
    for arm in (0, 1):
        subset = train.loc[train["treatment"] == arm]
        if subset["visit"].nunique() != 2:
            raise ValueError("Both outcome classes are needed in each arm")
        model = _outcome_model(seed + arm, max_iter)
        model.fit(subset[FEATURES], subset["visit"].astype(int))
        models.append(model)
    return models


def predict_potential_outcomes(models, data: pd.DataFrame) -> np.ndarray:
    pred = np.column_stack([
        model.predict_proba(data[FEATURES])[:, 1] for model in models
    ])
    return np.clip(pred, 1e-5, 1 - 1e-5)


def crossfit(train: pd.DataFrame, folds=5, seed=42, max_iter=70):
    """Every predicted potential outcome is generated out of fold."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    mu = np.zeros((len(train), 2))
    t = train["treatment"].to_numpy()
    for fold, (tr, val) in enumerate(splitter.split(train[FEATURES], t)):
        models = fit_outcome_models(train.iloc[tr], seed + fold, max_iter)
        mu[val] = predict_potential_outcomes(models, train.iloc[val])
    if (mu <= 0).any():
        raise RuntimeError("Missing out-of-fold predictions")
    scores = aipw_score(train["visit"].to_numpy(), t, mu)
    return mu, scores
