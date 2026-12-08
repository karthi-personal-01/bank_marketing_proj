import unittest

from src.models import build_model_specs


class ModelSpecsTests(unittest.TestCase):
    def test_catboost_is_not_a_training_candidate(self) -> None:
        specs = build_model_specs()

        self.assertNotIn("CatBoost", {spec.name for spec in specs})
        self.assertNotIn(
            "catboost",
            {spec.optional_module for spec in specs if spec.optional_module},
        )


if __name__ == "__main__":
    unittest.main()
