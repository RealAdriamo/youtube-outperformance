from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from model import (
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    chronological_channel_split,
    load_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"

CLASSIFIER_METRICS_PATH = OUTPUT_DIR / "classifier_metrics.csv"

CLASSIFIER_PATH = MODEL_DIR / "breakout_classifier.joblib"

RANDOM_STATE = 42


def create_preprocessor():

    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_classifier(name, y_true, predictions, probabilities):

    return {
        "model": name,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
    }


if __name__ == "__main__":

    print("Training breakout classifiers.")
    print()

    df = load_data()

    train_df, test_df = chronological_channel_split(df)

    X_train = train_df[MODEL_FEATURES]

    X_test = test_df[MODEL_FEATURES]

    y_train = train_df["breakout"]

    y_test = test_df["breakout"]

    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results = []
    trained_models = {}

    for name, estimator in classifiers.items():

        pipeline = Pipeline(
            [("preprocessor", create_preprocessor()), ("model", estimator)]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        probabilities = pipeline.predict_proba(X_test)[:, 1]

        results.append(evaluate_classifier(name, y_test, predictions, probabilities))

        trained_models[name] = pipeline

    metrics = pd.DataFrame(results)

    metrics = metrics.sort_values("f1", ascending=False).reset_index(drop=True)

    metrics.to_csv(CLASSIFIER_METRICS_PATH, index=False)

    best_name = metrics.iloc[0]["model"]

    best_classifier = trained_models[best_name]

    joblib.dump(best_classifier, CLASSIFIER_PATH)

    print(metrics)

    print()
    print(f"Best classifier: {best_name}")

    print()
    print(f"Saved classifier to " f"{CLASSIFIER_PATH}")
