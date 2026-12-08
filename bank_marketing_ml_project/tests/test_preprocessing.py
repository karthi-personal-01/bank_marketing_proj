import unittest

import pandas as pd

from src.config import EXPECTED_COLUMNS
from src.preprocessing import clean_dataset
from src.utils.exceptions import DataCleaningError


class CleanDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.row = {
            "age": 42,
            "job": " admin. ",
            "marital": "single",
            "education": "university.degree",
            "default": "unknown",
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "month": "may",
            "day_of_week": "mon",
            "duration": 120,
            "campaign": 1,
            "pdays": 999,
            "previous": 0,
            "poutcome": "nonexistent",
            "emp.var.rate": 1.1,
            "cons.price.idx": 93.994,
            "cons.conf.idx": -36.4,
            "euribor3m": 4.857,
            "nr.employed": 5191,
            "y": "no",
        }

    def test_keeps_target_together_and_removes_leakage_column(self) -> None:
        cleaned = clean_dataset(pd.DataFrame([self.row], columns=EXPECTED_COLUMNS))

        self.assertIn("y", cleaned.columns)
        self.assertNotIn("duration", cleaned.columns)
        self.assertEqual(cleaned.loc[0, "y"], "no")
        self.assertEqual(cleaned.loc[0, "job"], "admin.")

    def test_rejects_invalid_target(self) -> None:
        self.row["y"] = "maybe"

        with self.assertRaises(DataCleaningError):
            clean_dataset(pd.DataFrame([self.row], columns=EXPECTED_COLUMNS))


if __name__ == "__main__":
    unittest.main()
