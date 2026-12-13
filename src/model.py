from pathlib import Path
import math

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "videos_features.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

MODEL_DIR = OUTPUT_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

METRICS_PATH = OUTPUT_DIR / "model_metrics.csv"

PREDICTIONS_PATH = OUTPUT_DIR / "model_test_predictions.csv"

IMPORTANCE_PATH = OUTPUT_DIR / "permutation_importance.csv"


# --------------------------------------------------
# Model configuration
# --------------------------------------------------

TARGET = "log_outperformance"

NUMERIC_FEATURES = [
    "duration_minutes",
    "video_age_days",
    "title_characters",
    "title_words",
    "title_has_question",
    "title_has_exclamation",
    "title_has_number",
    "title_uppercase_ratio",
    "upload_hour",
    "upload_month",
    "description_length",
    "tag_count",
]

CATEGORICAL_FEATURES = ["channel_id", "upload_weekday"]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
TEST_FRACTION = 0.20


# --------------------------------------------------
# Data loading
# --------------------------------------------------


def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} does not exist. " "Run src/features.py first."
        )

    df = pd.read_csv(DATA_PATH)

    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")

    df = df.dropna(subset=["published_at", TARGET, "channel_id"]).copy()

    print(f"Loaded {len(df)} modeling rows.")

    return df


# --------------------------------------------------
# Chronological train/test split
# --------------------------------------------------


def chronological_channel_split(df):

    train_indices = []
    test_indices = []

    for channel_id, group in df.groupby("channel_id"):

        group = group.sort_values("published_at")

        n_rows = len(group)

        n_test = max(1, math.ceil(n_rows * TEST_FRACTION))

        split_position = n_rows - n_test

        train_part = group.iloc[:split_position]

        test_part = group.iloc[split_position:]

        train_indices.extend(train_part.index.tolist())

        test_indices.extend(test_part.index.tolist())

    train_df = df.loc[train_indices].copy()

    test_df = df.loc[test_indices].copy()

    return train_df, test_df


# --------------------------------------------------
# Preprocessing
# --------------------------------------------------


def create_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    return preprocessor


# --------------------------------------------------
# Evaluation
# --------------------------------------------------


def evaluate_predictions(name, y_true, predictions):

    mae = mean_absolute_error(y_true, predictions)

    rmse = np.sqrt(mean_squared_error(y_true, predictions))

    r2 = r2_score(y_true, predictions)

    return {"model": name, "mae": mae, "rmse": rmse, "r2": r2}


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print("Training YouTube outperformance models.")
    print()

    df = load_data()

    train_df, test_df = chronological_channel_split(df)

    print(f"Training rows: {len(train_df)}")

    print(f"Testing rows: {len(test_df)}")

    print()

    X_train = train_df[MODEL_FEATURES]

    y_train = train_df[TARGET]

    X_test = test_df[MODEL_FEATURES]

    y_test = test_df[TARGET]

    results = []

    # --------------------------------------------------
    # Baseline
    # --------------------------------------------------

    baseline_predictions = np.zeros(len(y_test))

    results.append(evaluate_predictions("Baseline", y_test, baseline_predictions))

    # --------------------------------------------------
    # Ridge regression
    # --------------------------------------------------

    ridge_model = Pipeline(
        steps=[("preprocessor", create_preprocessor()), ("model", Ridge(alpha=1.0))]
    )

    ridge_model.fit(X_train, y_train)

    ridge_predictions = ridge_model.predict(X_test)

    results.append(evaluate_predictions("Ridge Regression", y_test, ridge_predictions))

    joblib.dump(ridge_model, MODEL_DIR / "ridge_model.joblib")

    # --------------------------------------------------
    # Random forest
    # --------------------------------------------------

    random_forest_model = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    random_forest_model.fit(X_train, y_train)

    random_forest_predictions = random_forest_model.predict(X_test)

    results.append(
        evaluate_predictions("Random Forest", y_test, random_forest_predictions)
    )

    joblib.dump(random_forest_model, MODEL_DIR / "random_forest_model.joblib")

    # --------------------------------------------------
    # Compare models
    # --------------------------------------------------

    metrics = pd.DataFrame(results)

    metrics = metrics.sort_values("mae").reset_index(drop=True)

    metrics.to_csv(METRICS_PATH, index=False)

    print("Model results:")
    print(metrics)
    print()

    # Pick best actual ML model
    ml_results = metrics[metrics["model"] != "Baseline"]

    best_model_name = ml_results.sort_values("mae").iloc[0]["model"]

    if best_model_name == "Ridge Regression":

        best_model = ridge_model
        best_predictions = ridge_predictions

    else:

        best_model = random_forest_model
        best_predictions = random_forest_predictions

    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")

    print(f"Best ML model: " f"{best_model_name}")

    # --------------------------------------------------
    # Save test predictions
    # --------------------------------------------------

    predictions_output = test_df[
        [
            "video_id",
            "configured_channel_name",
            "title",
            "published_at",
            "view_count",
            "channel_median_views",
            "outperformance_ratio",
            "log_outperformance",
        ]
    ].copy()

    predictions_output["predicted_log_outperformance"] = best_predictions

    predictions_output["predicted_outperformance_ratio"] = np.power(2, best_predictions)

    predictions_output.to_csv(PREDICTIONS_PATH, index=False)

    # --------------------------------------------------
    # Permutation importance
    # --------------------------------------------------

    importance = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": MODEL_FEATURES,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    )

    importance_df = importance_df.sort_values(
        "importance_mean", ascending=False
    ).reset_index(drop=True)

    importance_df.to_csv(IMPORTANCE_PATH, index=False)

    print()
    print("Permutation importance:")
    print(importance_df)

    print()
    print("Saved model outputs to:")
    print(OUTPUT_DIR)

    print()
    print("Modeling complete.")
