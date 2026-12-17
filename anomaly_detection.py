"""Semiconductor wafer defect detection with Isolation Forest.

Isolation Forest is trained only on normal wafers (defect_label == 0),
so it can be used when labeled defect samples are extremely rare.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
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
from sklearn.preprocessing import StandardScaler


DEFAULT_CSV = "semiconductor_wafer_defect_dataset.csv"
TARGET_COLUMN = "defect_label"
CONTAMINATION = 0.05
CONTAMINATION_VALUES = [0.05, 0.02, 0.01, 0.005, 0.002]
RANDOM_STATE = 42

CORE_FEATURE_COLUMNS = [
    "temperature_c",
    "pressure_torr",
    "gas_flow_sccm",
    "etch_rate_nm_min",
]
OPTIONAL_FEATURE_COLUMNS = [
    "voltage_v",
    "current_ma",
]
REQUIRED_COLUMNS = set(CORE_FEATURE_COLUMNS + [TARGET_COLUMN])
PREVIOUS_XGBOOST_RECALL = 0.0


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load, validate, and numerically clean the wafer dataset."""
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

    feature_columns = CORE_FEATURE_COLUMNS + [
        column for column in OPTIONAL_FEATURE_COLUMNS
        if column in dataframe.columns
    ]
    for column in feature_columns + [TARGET_COLUMN]:
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")

    dataframe = dataframe.dropna(
        subset=feature_columns + [TARGET_COLUMN]
    ).copy()
    if not dataframe[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("defect_label can only contain 0 or 1")
    if dataframe[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Data must contain both good and defective samples")

    return dataframe


def evaluate_contamination(
    contamination: float,
    normal_training_data: pd.DataFrame,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float | int]:
    """Train one Isolation Forest and return its defect metrics."""
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    contamination=contamination,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(normal_training_data)

    raw_predictions = model.predict(x_test)
    predictions = np.where(raw_predictions == -1, 1, 0)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    false_positive_count = int(matrix[0, 1])

    return {
        "contamination": contamination,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "false_positives": false_positive_count,
        "predictions": predictions,
        "confusion_matrix": matrix,
    }


def print_parameter_scan(
    normal_training_data: pd.DataFrame,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Scan contamination values, print metrics, and recommend one value."""
    scan_results: list[dict[str, float | int]] = []

    print("\n" + "=" * 70)
    print("contamination parameter scan")
    for contamination in CONTAMINATION_VALUES:
        result = evaluate_contamination(
            contamination,
            normal_training_data,
            x_test,
            y_test,
        )
        scan_results.append(result)
        print(
            f"contamination={contamination:.3f} | "
            f"Recall={result['recall']:.4f} | "
            f"Precision={result['precision']:.4f} | "
            f"FP={result['false_positives']}"
        )

    highest_recall = max(float(result["recall"]) for result in scan_results)
    allowed_recall_drop = 0.05
    eligible_results = [
        result
        for result in scan_results
        if float(result["recall"]) >= highest_recall - allowed_recall_drop
    ]
    recommended = min(
        eligible_results,
        key=lambda result: (
            int(result["false_positives"]),
            -float(result["precision"]),
        ),
    )

    print("\nSummary:")
    print("contamination | recall | precision | false positives")
    print("--------------|--------|-----------|----------------")
    for result in scan_results:
        print(
            f"{float(result['contamination']):.3f}          | "
            f"{float(result['recall']):.4f} | "
            f"{float(result['precision']):.4f} | "
            f"{int(result['false_positives'])}"
        )

    print(
        "\nRecommended: contamination="
        f"{float(recommended['contamination']):.3f}."
        f"With recall not lower than the maximum recall {highest_recall:.4f}"
        f" minus {allowed_recall_drop:.2f}, "
        f"this value has the fewest false positives (FP={int(recommended['false_positives'])})."
    )


def run_anomaly_detection(csv_path: str | Path = DEFAULT_CSV) -> None:
    """Train Isolation Forest on normal data and evaluate on untouched test data."""
    dataframe = load_dataset(csv_path)
    feature_columns = CORE_FEATURE_COLUMNS + [
        column for column in OPTIONAL_FEATURE_COLUMNS
        if column in dataframe.columns
    ]

    x = dataframe[feature_columns]
    y = dataframe[TARGET_COLUMN].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    normal_training_data = x_train[y_train == 0]
    if len(normal_training_data) < 2:
        raise ValueError("There are too few normal samples in the training set to train Isolation Forest")

    print(f"Numeric features used: {', '.join(feature_columns)}")
    print(f"Total training samples: {len(x_train)}")
    print(f"Normal samples used only for training: {len(normal_training_data)}")
    print(f"Test samples: {len(x_test)}")

    result = evaluate_contamination(
        CONTAMINATION,
        normal_training_data,
        x_test,
        y_test,
    )
    predictions = result["predictions"]
    accuracy = float(result["accuracy"])
    precision = float(result["precision"])
    recall = float(result["recall"])
    f1 = float(result["f1"])

    print("\n" + "=" * 70)
    print("Isolation Forest anomaly detection results")
    print(f"contamination: {CONTAMINATION}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("Confusion matrix (rows = true labels, columns = predicted labels; label order is 0, 1):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))
    print("Classification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Good/Normal (0)", "Defect/Anomaly (1)"],
            zero_division=0,
        )
    )

    print("\n" + "=" * 70)
    print(
        f"Recall comparison: Isolation Forest={recall:.4f}, "
        f"previous XGBoost={PREVIOUS_XGBOOST_RECALL:.4f}."
    )
    if recall > PREVIOUS_XGBOOST_RECALL:
        print("Conclusion: Isolation Forest achieved a higher recall for defect samples.")
    elif recall < PREVIOUS_XGBOOST_RECALL:
        print("Conclusion: The previous XGBoost achieved a higher recall for defect samples.")
    else:
        print("Conclusion: Both approaches achieved the same defect recall.")

    print_parameter_scan(normal_training_data, x_test, y_test)


if __name__ == "__main__":
    try:
        run_anomaly_detection()
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Run failed: {exc}") from exc
