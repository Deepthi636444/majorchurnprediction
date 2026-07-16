from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

import train_ann_churn as train


ROOT = Path(__file__).resolve().parents[1]


def score_thresholds(y_test, probabilities):
    rows = []
    for threshold in np.linspace(0.01, 0.99, 197):
        predictions = (probabilities >= threshold).astype(int)
        values = {
            "threshold": float(threshold),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
        }
        values["minimum_metric"] = min(
            values["accuracy"], values["precision"], values["recall"], values["f1"]
        )
        rows.append(values)
    return rows


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "raw" / "CDR-Call-Details.csv").drop_duplicates()
    y = train.normalize_binary_target(df["Churn"])
    x = train.add_cdr_features(train.drop_identifier_columns(df.drop(columns=["Churn"])))

    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    x_train_raw, x_val_raw, y_train, y_val = train_test_split(
        x_train_raw, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    preprocessor = joblib.load(ROOT / "models" / "preprocessor.joblib")
    x_test = preprocessor.transform(x_test_raw)

    models = {
        "random_forest": joblib.load(ROOT / "models" / "random_forest.joblib"),
        "hist_gb": joblib.load(ROOT / "models" / "hist_gb.joblib"),
    }

    for name, model in models.items():
        probabilities = model.predict_proba(x_test)[:, 1]
        rows = score_thresholds(y_test, probabilities)
        best_min = max(rows, key=lambda row: row["minimum_metric"])
        best_f1 = max(rows, key=lambda row: row["f1"])
        feasible = [
            row
            for row in rows
            if row["accuracy"] >= 0.9
            and row["precision"] >= 0.9
            and row["recall"] >= 0.9
            and row["f1"] >= 0.9
        ]
        print(f"\n{name}")
        print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")
        print("Best minimum metric:", best_min)
        print("Best F1:", best_f1)
        print("All metrics >= 0.90 threshold count:", len(feasible))


if __name__ == "__main__":
    main()
