import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from causal_uplift.estimation import (aipw_score, crossfit, fit_outcome_models,
                                      mean_interval, predict_potential_outcomes)
from causal_uplift.policy import evaluate_policy, top_fraction_probabilities


class EstimatorTests(unittest.TestCase):
    def test_aipw_matches_formula(self):
        y = np.array([1, 0, 1, 0])
        t = np.array([1, 1, 0, 0])
        mu = np.array([[0.2, 0.7]] * 4)
        expected = np.array([1.1, -0.9, -1.1, 0.9])
        np.testing.assert_allclose(aipw_score(y, t, mu), expected)

    def test_random_policy_has_zero_incremental_gain(self):
        tau = np.ones(100)
        influence = np.linspace(-0.5, 0.5, 100)
        pi = top_fraction_probabilities(tau, 0.3)
        np.testing.assert_allclose(pi, 0.3)
        curve = evaluate_policy(tau, influence, fractions=[0.3])
        self.assertAlmostEqual(curve.loc[0, "gain"], 0.0)

    def test_exact_contact_budget_with_cutoff_ties(self):
        tau = np.array([0.8, 0.6, 0.6, -0.2])
        p = top_fraction_probabilities(tau, 0.5)
        np.testing.assert_allclose(p, [1.0, 0.5, 0.5, 0.0])
        self.assertAlmostEqual(p.mean(), 0.5)

    def test_approximate_mean_ci(self):
        estimate = mean_interval([0.2, 0.4, 0.6])
        self.assertAlmostEqual(estimate.mean, 0.4)
        self.assertLess(estimate.lower, estimate.mean)
        self.assertGreater(estimate.upper, estimate.mean)

    def test_small_end_to_end_smoke(self):
        rng = np.random.default_rng(42)
        n = 1200
        recency = rng.integers(1, 13, n)
        history = rng.gamma(2, 120, n)
        t = rng.binomial(1, 0.5, n)
        base = 0.10 + 0.04 * (history > 200)
        lift = 0.07 + 0.04 * (recency <= 3)
        y = rng.binomial(1, np.clip(base + t * lift, 0.01, 0.99))
        df = pd.DataFrame({
            "recency": recency, "history": history,
            "mens": rng.integers(0, 2, n), "womens": rng.integers(0, 2, n),
            "newbie": rng.integers(0, 2, n),
            "history_segment": np.where(history > 250, "high", "low"),
            "zip_code": rng.choice(["Rural", "Urban", "Surburban"], n),
            "channel": rng.choice(["Phone", "Web", "Multichannel"], n),
            "treatment": t, "visit": y,
        })
        mu, phi = crossfit(df, folds=3, seed=7, max_iter=8)
        self.assertEqual(mu.shape, (n, 2))
        self.assertTrue(np.isfinite(phi).all())
        self.assertLess(abs(phi.mean() - lift.mean()), 0.07)
        model = fit_outcome_models(df, seed=7, max_iter=8)
        pred = predict_potential_outcomes(model, df.iloc[:100])
        self.assertTrue(((pred >= 0) & (pred <= 1)).all())


if __name__ == "__main__":
    unittest.main()
