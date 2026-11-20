import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from causal_uplift.data import FEATURES, load_hillstrom


class DataTests(unittest.TestCase):
    def test_post_treatment_columns_are_excluded(self):
        self.assertNotIn("visit", FEATURES)
        self.assertNotIn("conversion", FEATURES)
        self.assertNotIn("spend", FEATURES)
        self.assertNotIn("segment", FEATURES)

    def test_keep_only_mens_email_and_no_email(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trial.csv"
            df = pd.DataFrame({
                "recency": [1, 2, 3], "history": [120, 140, 160],
                "mens": [1, 0, 1], "womens": [0, 1, 0], "newbie": [0, 0, 1],
                "history_segment": ["2) $100 - $200"] * 3,
                "zip_code": ["Urban", "Rural", "Surburban"],
                "channel": ["Web", "Phone", "Web"],
                "segment": ["Mens E-Mail", "No E-Mail", "Womens E-Mail"],
                "visit": [1, 0, 1], "conversion": [0, 0, 1], "spend": [0, 0, 50],
            })
            df.to_csv(path, index=False)
            result = load_hillstrom(path)
            self.assertEqual(len(result), 2)
            self.assertEqual(result["treatment"].to_list(), [1, 0])


if __name__ == "__main__":
    unittest.main()
