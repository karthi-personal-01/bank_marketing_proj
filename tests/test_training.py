import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE

from src.config import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS
from src.pipelines.eda_pipeline import run_eda_pipeline
from src.pipelines.training_pipeline import split_training_data
from src.train import _json_safe, split_features_target
from src.utils.exceptions import DataValidationError


class SplitFeaturesTargetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.row = {column: 0 for column in NUMERIC_COLUMNS}
        self.row.update({column: "unknown" for column in CATEGORICAL_COLUMNS})
        self.row["y"] = "yes"

    def test_splits_target_and_keeps_only_allowed_features(self) -> None:
        features, target = split_features_target(pd.DataFrame([self.row]))

        self.assertNotIn("y", features.columns)
        self.assertNotIn("duration", features.columns)
        self.assertEqual(target.tolist(), [1])

    def test_rejects_duration_if_cleaning_did_not_remove_it(self) -> None:
        leaked_row = {**self.row, "duration": 120}

        with self.assertRaises(DataValidationError):
            split_features_target(pd.DataFrame([leaked_row]))

    def test_best_parameters_with_smote_are_json_serializable(self) -> None:
        parameters = _json_safe({"sampler": SMOTE(k_neighbors=3, random_state=42)})

        self.assertIn("SMOTE", json.dumps(parameters))

    def test_eda_pipeline_writes_reports_from_training_rows(self) -> None:
        features = pd.DataFrame(
            [
                {**self.row, **{column: index for index, column in enumerate(NUMERIC_COLUMNS)}},
                {
                    **self.row,
                    **{column: index + 1 for index, column in enumerate(NUMERIC_COLUMNS)},
                },
            ]
        ).drop(columns="y")
        target = pd.Series([0, 1])

        with tempfile.TemporaryDirectory() as temporary_directory:
            outputs = run_eda_pipeline(features, target, Path(temporary_directory))
            summary = json.loads(outputs["summary"].read_text(encoding="utf-8"))
            self.assertEqual(summary["rows"], 2)
            self.assertEqual(summary["target_distribution"], {"no": 1, "yes": 1})
            self.assertNotIn("duration", features.columns)
            self.assertTrue((Path(temporary_directory) / "numeric_correlation.png").is_file())

    def test_eda_pipeline_rejects_leakage_feature(self) -> None:
        features = pd.DataFrame(
            [{**self.row, "duration": 120, **{column: 0 for column in NUMERIC_COLUMNS}}]
        ).drop(columns="y")

        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaises(DataValidationError):
                run_eda_pipeline(features, pd.Series([1]), Path(temporary_directory))

    def test_training_split_is_stratified_and_leakage_free(self) -> None:
        rows = []
        for index in range(20):
            row = {column: index for column in NUMERIC_COLUMNS}
            row.update({column: "unknown" for column in CATEGORICAL_COLUMNS})
            row["y"] = "yes" if index % 2 else "no"
            rows.append(row)

        x_train, x_test, y_train, y_test = split_training_data(pd.DataFrame(rows))

        self.assertNotIn("y", x_train.columns)
        self.assertNotIn("duration", x_train.columns)
        self.assertEqual(len(x_train) + len(x_test), len(rows))
        self.assertEqual(y_train.mean(), y_test.mean())


if __name__ == "__main__":
    unittest.main()
