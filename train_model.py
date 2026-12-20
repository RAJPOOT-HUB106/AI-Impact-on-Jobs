from pathlib import Path
import json
import logging

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "Cleaned_AI_Jobs.csv"

PIPELINE_PATH = PROJECT_DIR / "ai_impact_pipeline_trained.pkl"
METRICS_PATH = PROJECT_DIR / "training_metrics.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)


def load_and_prepare_data(file_path):
    """Load, validate and prepare the dataset."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    if file_path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")

    data = pd.read_csv(file_path)

    if data.empty:
        raise ValueError("Dataset is empty.")

    required_columns = [
        "AI Impact",
        "Tasks",
        "AI models",
        "Domain"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns are missing: {missing}"
        )

    data = data.drop_duplicates().copy()

    data["AI Impact"] = pd.to_numeric(
        data["AI Impact"].astype(str).str.replace(
            "%", "", regex=False
        ),
        errors="coerce"
    )

    for col in ["Tasks", "AI models"]:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data["Domain"] = data["Domain"].astype("string")

    # Create workload ratio if it is not already available.
    if "AI_Workload_Ratio" not in data.columns:
        data["AI_Workload_Ratio"] = (
            data["Tasks"] /
            data["AI models"].replace(0, np.nan)
        )
    else:
        data["AI_Workload_Ratio"] = pd.to_numeric(
            data["AI_Workload_Ratio"],
            errors="coerce"
        )

    data["AI_Workload_Ratio"] = data[
        "AI_Workload_Ratio"
    ].replace([np.inf, -np.inf], np.nan)

    data = data.dropna(
        subset=required_columns + ["AI_Workload_Ratio"]
    )

    if data.empty:
        raise ValueError(
            "No valid rows remain after data cleaning."
        )

    # The prediction target is expressed as a percentage.
    data = data[
        data["AI Impact"].between(0, 100)
    ].copy()

    if len(data) < 5:
        raise ValueError(
            "Not enough valid rows for model training."
        )

    logger.info("Prepared %s valid rows.", len(data))
    return data


def train_and_evaluate():
    """Train a reusable pipeline and evaluate it on held-out data."""

    data = load_and_prepare_data(DATA_PATH)

    feature_columns = [
        "Tasks",
        "AI models",
        "AI_Workload_Ratio",
        "Domain"
    ]

    X = data[feature_columns].copy()
    y = data["AI Impact"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    numeric_features = [
        "Tasks",
        "AI models",
        "AI_Workload_Ratio"
    ]

    categorical_features = ["Domain"]

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numeric_features
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )

    logger.info("Starting model training.")

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, predictions)

    metrics = {
        "dataset": DATA_PATH.name,
        "total_valid_rows": int(len(data)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "test_size": 0.2,
        "random_state": 42,
        "features": feature_columns,
        "target": "AI Impact",
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": rmse,
        "R2": float(r2)
    }

    # Save new artifacts without overwriting the current app files.
    joblib.dump(pipeline, PIPELINE_PATH)

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    logger.info("Training and evaluation completed.")

    print("\n===== MODEL TRAINING RESULTS =====")
    print("Valid rows:", len(data))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("MAE:", round(mae, 4))
    print("MSE:", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    print("\nSaved pipeline:", PIPELINE_PATH.name)
    print("Saved metrics:", METRICS_PATH.name)

    # Verify the saved pipeline can make predictions.
    loaded_pipeline = joblib.load(PIPELINE_PATH)
    sample_prediction = loaded_pipeline.predict(X_test.iloc[:1])

    print(
        "Saved pipeline prediction test: PASS",
        "| Prediction:",
        round(float(sample_prediction[0]), 2)
    )

    return metrics


if __name__ == "__main__":
    try:
        train_and_evaluate()
    except Exception:
        logger.exception("Model training failed.")
        raise
