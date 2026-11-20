import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from causal_uplift.diagnostics import (
    _holm_adjust, oof_model_diagnostics, subgroup_contrasts,
    oof_policy_comparison,
)


class DiagnosticTests(unittest.TestCase):
    def example(self, n=240):
        rng = np.random.default_rng(5)
        data = pd.DataFrame({
            "recency": rng.integers(1, 13, n),
            "history": rng.uniform(0, 1000, n),
            "mens": rng.integers(0, 2, n),
            "womens": rng.integers(0, 2, n),
            "newbie": rng.integers(0, 2, n),
            "history_segment": rng.choice(["low", "high"], n),
            "zip_code": rng.choice(["Rural", "Urban"], n),
            "channel": rng.choice(["Phone", "Web", "Multichannel"], n),
            "treatment": np.tile([0, 1], n // 2),
            "visit": rng.binomial(1, 0.2, n),
        })
        mu = np.column_stack([np.full(n, 0.18), np.full(n, 0.25)])
        scores = np.linspace(-0.3, 0.4, n)
        return data, mu, scores

    def test_oof_model_performance_and_calibration(self):
        data, mu, _ = self.example()
        table, bins = oof_model_diagnostics(data, mu, folds=3, seed=42)
        self.assertEqual(len(table), 2)
        self.assertEqual(bins["n"].sum(), len(data))
        self.assertTrue(np.isfinite(table["brier_model"]).all())

    def test_holm_adjustment_is_bounded_and_monotone(self):
        p = np.array([0.04, 0.001, 0.02])
        adj = _holm_adjust(p)
        self.assertTrue((adj >= p).all())
        self.assertTrue((adj <= 1).all())
        self.assertTrue(np.all(np.diff(adj[np.argsort(p)]) >= 0))

    def test_contrasts_have_disjoint_groups(self):
        data, _, scores = self.example()
        table = subgroup_contrasts(data, scores)
        self.assertEqual(len(table), 3)
        self.assertTrue((table["ci_low"] <= table["difference"]).all())
        self.assertTrue((table["difference"] <= table["ci_high"]).all())
        # Simultaneous intervals must be at least as wide as unadjusted 95% CIs.
        self.assertTrue((table["ci_low_familywise"] <= table["ci_low"]).all())
        self.assertTrue((table["ci_high_familywise"] >= table["ci_high"]).all())
        # A known new-vs-existing effect must have the expected contrast sign.
        synthetic_effect = np.where(data["newbie"].eq(1), 0.20, 0.05)
        expected = subgroup_contrasts(data, synthetic_effect)
        row = expected.loc[expected["contrast"] == "New vs existing customers"].iloc[0]
        self.assertAlmostEqual(row["difference"], 0.15)

    def test_oof_rule_comparison_exact_budget(self):
        data, mu, scores = self.example()
        # Constant pseudo-outcomes imply identical expected value for all
        # policies selecting exactly half the population.
        curve, estimate = oof_policy_comparison(data, mu, np.ones(len(data)))
        self.assertEqual(len(curve), 19)
        self.assertAlmostEqual(estimate.mean, 0.0, places=12)
        self.assertAlmostEqual(curve.loc[9, "gain"], 0.0, places=12)
        self.assertTrue(np.isfinite(estimate.se))


if __name__ == "__main__":
    unittest.main()
