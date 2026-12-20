import unittest
import pandas as pd
from pathlib import Path


class TestAIImpactProject(unittest.TestCase):

    def setUp(self):
        self.dataset_path = Path("Cleaned_AI_Jobs.csv")

    # Test 1: Check dataset file and required columns
    def test_dataset_exists_and_columns(self):
        self.assertTrue(
            self.dataset_path.exists(),
            "Cleaned dataset file is missing."
        )

        data = pd.read_csv(self.dataset_path)

        required_columns = [
            "Job titles",
            "AI Impact",
            "Tasks",
            "AI models",
            "Domain"
        ]

        for column in required_columns:
            self.assertIn(column, data.columns)

    # Test 2: Check dataset values
    def test_dataset_values(self):
        data = pd.read_csv(self.dataset_path)

        self.assertGreater(len(data), 0)
        self.assertTrue(data["AI Impact"].notna().all())
        self.assertTrue(
            data["AI Impact"].between(0, 100).all()
        )

    # Test 3: Check trained model files
    def test_model_files_exist(self):
        self.assertTrue(
            Path("ai_impact_model.pkl").exists(),
            "Trained model file is missing."
        )

        self.assertTrue(
            Path("model_features.pkl").exists(),
            "Model features file is missing."
        )


if __name__ == "__main__":
    unittest.main()
