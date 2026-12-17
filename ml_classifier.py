"""Semiconductor wafer defect binary classifier.

This script compares Logistic Regression, Random Forest, and XGBoost.
If XGBoost is unavailable, it automatically uses GradientBoostingClassifier.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    from imblearn.over_sampling import SMOTE
except ImportError as exc:
    raise ImportError(
        "Missing imbalanced-learn; please run: pip install imbalanced-learn"
    ) from exc

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_CSV = "semiconductor_wafer_defect_dataset.csv"
DEFAULT_MODEL_PATH = "best_model.pkl"
TARGET_COLUMN = "defect_label"
REQUIRED_COLUMNS = {
    "wafer_id",
    "temperature_c",
    "pressure_torr",
    "gas_flow_sccm",
    "etch_rate_nm_min",
    "process_step",
    "defect_label",
}
CORE_NUMERIC_COLUMNS = [
    "temperature_c",
    "pressure_torr",
    "gas_flow_sccm",
    "etch_rate_nm_min",
]
OPTIONAL_NUMERIC_COLUMNS = ["voltage_v", "current_ma"]


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate the wafer dataset."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}")

    try:
        dataframe = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV: {exc}") from exc

    missing = REQUIRED_COLUMNS - set(dataframe.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    if dataframe.empty:
        raise ValueError("CSV file is empty")

    for column in CORE_NUMERIC_COLUMNS:
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")
    dataframe[TARGET_COLUMN] = pd.to_numeric(
        dataframe[TARGET_COLUMN], errors="coerce"
    )
    dataframe = dataframe.dropna(
        subset=CORE_NUMERIC_COLUMNS + ["process_step", TARGET_COLUMN]
    ).copy()

    invalid_labels = ~dataframe[TARGET_COLUMN].isin([0, 1])
    if invalid_labels.any():
        raise ValueError("defect_label can only contain 0 or 1")
    if dataframe[TARGET_COLUMN].nunique() < 2:
        raise ValueError("The label must contain both 0 and 1 to perform binary training")

    return dataframe


def build_preprocessor(dataframe: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Create the required scaler and one-hot encoder."""
    numeric_columns = CORE_NUMERIC_COLUMNS + [
        column for column in OPTIONAL_NUMERIC_COLUMNS if column in dataframe.columns
    ]
    categorical_columns = ["process_step"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_columns,
            ),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_columns, categorical_columns


def make_models() -> tuple[dict[str, Any], str]:
    """Create all classifiers and select XGBoost or its fallback."""
    models: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        tree_model_name = "XGBoost"
    except ImportError:
        print("Note: xgboost is not installed; using GradientBoostingClassifier instead.")
        models["GradientBoosting"] = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        )
        tree_model_name = "GradientBoosting"

    return models, tree_model_name


def build_pipeline(preprocessor: ColumnTransformer, model: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )


def apply_smote(
    preprocessor: ColumnTransformer,
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform only the training set and balance both classes to 1:1."""
    x_train_processed = preprocessor.fit_transform(x_train)
    class_counts = y_train.value_counts().sort_index()
    minority_count = int(class_counts.min())

    if minority_count < 2:
        raise ValueError(
            "SMOTE requires at least 2 minority-class samples; the current training set has too few defect samples."
        )

    smote = SMOTE(
        sampling_strategy=1.0,
        random_state=42,
        k_neighbors=min(5, minority_count - 1),
    )
    x_train_resampled, y_train_resampled = smote.fit_resample(
        x_train_processed,
        y_train,
    )

    print(f"Training-set class distribution before oversampling: {class_counts.to_dict()}")
    print(
        "Training-set class distribution after oversampling: "
        f"{pd.Series(y_train_resampled).value_counts().sort_index().to_dict()}"
    )
    return x_train_resampled, np.asarray(y_train_resampled)


def evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Print and return standard binary-classification metrics."""
    predictions = pipeline.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print(f"\n{'=' * 70}")
    print(f"Model: {model_name}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))
    print("Classification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Good product (0)", "Defective product (1)"],
            zero_division=0,
        )
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def get_feature_names(pipeline: Pipeline) -> np.ndarray:
    preprocessor = pipeline.named_steps["preprocessor"]
    return preprocessor.get_feature_names_out()


def print_feature_importance(
    model_name: str,
    pipeline: Pipeline,
    output_path: str | Path = "feature_importance.png",
) -> str:
    """Print and plot feature importance for a tree-based model."""
    classifier = pipeline.named_steps["classifier"]
    if not hasattr(classifier, "feature_importances_"):
        raise ValueError(f"Model {model_name} does not support feature_importances_")

    feature_names = get_feature_names(pipeline)
    importances = np.asarray(classifier.feature_importances_)
    importance_table = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False)

    print(f"\n{'=' * 70}")
    print(f"{model_name} feature importance (highest to lowest):")
    print(importance_table.to_string(index=False))

    plot_table = importance_table.head(15).sort_values("importance")
    plt.figure(figsize=(10, 6))
    plt.barh(plot_table["feature"], plot_table["importance"])
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title(f"Top Feature Importances - {model_name}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Feature importance chart saved to: {output_path}")

    return str(importance_table.iloc[0]["feature"])


def load_and_predict(
    new_data: pd.DataFrame | dict[str, Any] | list[dict[str, Any]],
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Load the saved pipeline and predict one or more new wafer samples.

    The input should contain the same feature columns used during training,
    except for defect_label, which is optional and ignored if present.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved model not found: {path}")

    bundle = joblib.load(path)
    pipeline = bundle["pipeline"] if isinstance(bundle, dict) else bundle
    if isinstance(new_data, dict):
        dataframe = pd.DataFrame([new_data])
    elif isinstance(new_data, list):
        dataframe = pd.DataFrame(new_data)
    elif isinstance(new_data, pd.DataFrame):
        dataframe = new_data.copy()
    else:
        raise TypeError("new_data must be a DataFrame, dict, or list[dict]")

    dataframe = dataframe.drop(columns=[TARGET_COLUMN], errors="ignore")
    predictions = pipeline.predict(dataframe)
    probabilities = pipeline.predict_proba(dataframe)[:, 1]
    return pd.DataFrame(
        {
            "predicted_label": predictions.astype(int),
            "defect_probability": probabilities,
        }
    )


def train_and_evaluate(
    csv_path: str | Path = DEFAULT_CSV,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> None:
    """Train, evaluate, save the best model, and demonstrate prediction."""
    dataframe = load_dataset(csv_path)
    x = dataframe.drop(columns=[TARGET_COLUMN])
    y = dataframe[TARGET_COLUMN].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    models, tree_model_name = make_models()
    results: dict[str, dict[str, float]] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    shared_preprocessor, _, _ = build_preprocessor(x_train)
    x_train_resampled, y_train_resampled = apply_smote(
        shared_preprocessor,
        x_train,
        y_train,
    )

    for model_name, classifier in models.items():
        classifier.fit(x_train_resampled, y_train_resampled)
        pipeline = build_pipeline(shared_preprocessor, classifier)
        results[model_name] = evaluate_model(
            model_name, pipeline, x_test, y_test
        )
        trained_pipelines[model_name] = pipeline

    best_model_name = max(results, key=lambda name: results[name]["f1"])
    best_pipeline = trained_pipelines[best_model_name]
    bundle = {
        "pipeline": best_pipeline,
        "model_name": best_model_name,
        "feature_columns": list(x.columns),
        "target_column": TARGET_COLUMN,
    }
    joblib.dump(bundle, model_path)
    print(f"\nBest model saved to: {model_path}")

    important_feature = print_feature_importance(
        tree_model_name,
        trained_pipelines[tree_model_name],
    )

    sample = x_test.iloc[[0]]
    sample_prediction = best_pipeline.predict(sample)[0]
    sample_probability = best_pipeline.predict_proba(sample)[0, 1]
    print(f"\n{'=' * 70}")
    print("Test-sample prediction demo:")
    print(sample.to_string(index=False))
    print(f"Predicted class: {int(sample_prediction)} (0 = good product, 1 = defective product)")
    print(f"Probability of being defective: {sample_probability:.4f}")
    print(f"True label: {int(y_test.iloc[0])}")

    print(
        f"\nSummary: {best_model_name} achieved the highest F1 score ({results[best_model_name]['f1']:.4f}), "
        f"and the most important feature in the tree model is {important_feature}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Semiconductor wafer defect binary classifier")
    parser.add_argument("--csv", default=DEFAULT_CSV, help="CSV file path")
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Best model save path",
    )
    args = parser.parse_args()

    try:
        train_and_evaluate(args.csv, args.model_path)
    except (FileNotFoundError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
