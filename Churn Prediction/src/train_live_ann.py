from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

import train_ann_churn as train


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "raw" / "CDR-Call-Details.csv"
MODEL_FILE = ROOT / "models" / "live_ann_mlp.joblib"


def main() -> None:
    df = pd.read_csv(DATA_FILE).drop_duplicates()
    y = train.normalize_binary_target(df["Churn"])
    x = train.add_cdr_features(train.drop_identifier_columns(df.drop(columns=["Churn"])))

    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    x_train_raw, x_val_raw, y_train, y_val = train_test_split(
        x_train_raw, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    preprocessor = joblib.load(ROOT / "models" / "preprocessor.joblib")
    x_train = preprocessor.transform(x_train_raw)
    x_test = preprocessor.transform(x_test_raw)

    ann = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.0003,
        learning_rate_init=0.001,
        batch_size=128,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )
    ann.fit(x_train, y_train)
    probabilities = ann.predict_proba(x_test)[:, 1]
    predictions = ann.predict(x_test)

    print(
        {
            "accuracy": accuracy_score(y_test, predictions),
            "precision_weighted": precision_score(y_test, predictions, average="weighted"),
            "recall_weighted": recall_score(y_test, predictions, average="weighted"),
            "f1_weighted": f1_score(y_test, predictions, average="weighted"),
            "roc_auc": roc_auc_score(y_test, probabilities),
        }
    )

    joblib.dump(ann, MODEL_FILE)
    print(f"Saved live ANN model to {MODEL_FILE}")


if __name__ == "__main__":
    main()
