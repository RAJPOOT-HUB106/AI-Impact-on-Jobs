```python
import pandas as pd
import logging
from pathlib import Path

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


# Class 1: Base class
class BaseProcessor:

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def validate_dataframe(self, data):
        if data is None:
            raise ValueError("Dataset is missing.")

        if data.empty:
            raise ValueError("Dataset is empty.")

        self.logger.info("Dataset validation successful.")
        return True


# Class 2: Inheritance
class DatasetProcessor(BaseProcessor):

    REQUIRED_COLUMNS = [
        "Job titles",
        "AI Impact",
        "Tasks",
        "AI models",
        "Domain"
    ]

    def validate_columns(self, data):
        self.validate_dataframe(data)

        missing_columns = [
            column for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        return True

    def clean_data(self, data):
        self.validate_columns(data)

        data = data.copy()

        data = data.drop_duplicates()

        data["AI Impact"] = pd.to_numeric(
            data["AI Impact"].astype(str).str.replace("%", "", regex=False),
            errors="coerce"
        )

        data["Tasks"] = pd.to_numeric(
            data["Tasks"], errors="coerce"
        )

        data["AI models"] = pd.to_numeric(
            data["AI models"], errors="coerce"
        )

        data = data.dropna(subset=self.REQUIRED_COLUMNS)

        self.logger.info("Dataset cleaning completed.")
        return data


# Class 3: Composition
class AIImpactProject:

    def __init__(self):
        self.processor = DatasetProcessor()

    def load_dataset(self, file_path):
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        if path.suffix.lower() != ".csv":
            raise ValueError("Only CSV files are supported.")

        data = pd.read_csv(path)

        cleaned_data = self.processor.clean_data(data)

        self.processor.logger.info(
            "Project dataset loaded successfully."
        )

        return cleaned_data
```
