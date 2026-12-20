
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

        self.logger.setLevel(logging.INFO)
    def validate_dataframe(self, data):
        if data is None:
            raise ValueError("Dataset is missing.")

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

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

        # Remove duplicate rows
        data = data.drop_duplicates()

        # Convert required numerical columns
        data["AI Impact"] = pd.to_numeric(
            data["AI Impact"]
            .astype(str)
            .str.replace("%", "", regex=False),
            errors="coerce"
        )

        data["Tasks"] = pd.to_numeric(
            data["Tasks"],
            errors="coerce"
        )

        data["AI models"] = pd.to_numeric(
            data["AI models"],
            errors="coerce"
        )

        # Convert workload ratio if available
        if "AI_Workload_Ratio" in data.columns:
            data["AI_Workload_Ratio"] = pd.to_numeric(
                data["AI_Workload_Ratio"],
                errors="coerce"
            )

            data["AI_Workload_Ratio"] = (
                data["AI_Workload_Ratio"]
                .replace([float("inf"), float("-inf")], float("nan"))
            )

            if data["AI_Workload_Ratio"].notna().any():
                median_value = data["AI_Workload_Ratio"].median()

                data["AI_Workload_Ratio"] = (
                    data["AI_Workload_Ratio"].fillna(median_value)
                )

        # Remove rows with missing required values
        data = data.dropna(subset=self.REQUIRED_COLUMNS)

        self.logger.info("Dataset cleaning completed.")
        return data

    # Step 8.1: Descriptive Statistics
    def descriptive_statistics(self, data):
        self.validate_dataframe(data)

        numeric_data = data.select_dtypes(include="number")

        if numeric_data.empty:
            raise ValueError(
                "No numerical columns available for analysis."
            )

        statistics = numeric_data.describe()

        self.logger.info(
            "Descriptive statistics generated successfully."
        )

        return statistics

    # Step 8.2: Outlier Detection using IQR
    def detect_outliers(self, data):
        self.validate_dataframe(data)

        numeric_data = data.select_dtypes(include="number")

        if numeric_data.empty:
            raise ValueError(
                "No numerical columns available for outlier detection."
            )

        outlier_counts = {}

        for column in numeric_data.columns:

            values = numeric_data[column].dropna()

            if values.empty:
                outlier_counts[column] = 0
                continue

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)

            iqr = q3 - q1

            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outliers = (
                (values < lower_bound)
                | (values > upper_bound)
            )

            outlier_counts[column] = int(outliers.sum())

        self.logger.info(
            "Outlier detection completed successfully."
        )

        return outlier_counts


# Class 3: Composition
class AIImpactProject:

    def __init__(self):
        self.processor = DatasetProcessor()

    def load_dataset(self, file_path):
        path = Path(file_path)

        # Validate file existence
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        # Validate file type
        if path.suffix.lower() != ".csv":
            raise ValueError(
                "Only CSV files are supported."
            )

        # Validate empty files and handle reading errors
        if path.stat().st_size == 0:
            raise ValueError(
                "The CSV file is empty."
            )

        try:
            data = pd.read_csv(path)

        except pd.errors.EmptyDataError as error:
            raise ValueError(
                "The CSV file contains no readable data."
            ) from error

        except pd.errors.ParserError as error:
            raise ValueError(
                "The CSV file format is invalid."
            ) from error

        # Clean and validate the dataset
        cleaned_data = self.processor.clean_data(data)

        self.processor.logger.info(
            "Project dataset loaded successfully."
        )

        return cleaned_data
