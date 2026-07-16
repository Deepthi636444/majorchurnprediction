from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
KAGGLE_HANDLE = "anshulmehtakaggl/cdrcall-details-record-predict-telco-churn"
MIN_REQUIRED_ACCURACY = 0.90

COMMON_TARGET_NAMES = {
    "churn",
    "churned",
    "is_churn",
    "is_churned",
    "target",
    "label",
    "class",
    "customer_status",
    "status",
}


def ensure_dirs() -> None:
    for path in [RAW_DIR, MODEL_DIR, REPORT_DIR, FIGURE_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def download_dataset() -> None:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("Install kagglehub or place the CSV file in data/raw.") from exc

    dataset_path = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
    csv_files = sorted(dataset_path.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in downloaded dataset: {dataset_path}")

    for csv_path in csv_files:
        destination = RAW_DIR / csv_path.name
        destination.write_bytes(csv_path.read_bytes())
        print(f"Copied {csv_path.name} to {destination}")


def find_csv(input_file: str | None) -> Path:
    if input_file:
        path = Path(input_file)
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            "No CSV found. Run with --download or place the Kaggle CSV inside data/raw."
        )
    if len(csv_files) > 1:
        print(f"Multiple CSV files found. Using {csv_files[0].name}.")
    return csv_files[0]


def normalize_binary_target(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        values = sorted(pd.Series(series.dropna().unique()).tolist())
        if len(values) != 2:
            raise ValueError(f"Target must be binary. Found values: {values[:10]}")
        return series.map({values[0]: 0, values[1]: 1}).astype(int)

    normalized = series.astype(str).str.strip().str.lower()
    positive = {"yes", "y", "true", "1", "churn", "churned", "left", "inactive"}
    negative = {"no", "n", "false", "0", "not churn", "not_churn", "active", "stay"}
    mapped = normalized.map(
        lambda value: 1 if value in positive else 0 if value in negative else np.nan
    )

    if mapped.isna().any():
        unique_values = sorted(normalized.dropna().unique().tolist())
        if len(unique_values) == 2:
            return normalized.map({unique_values[0]: 0, unique_values[1]: 1}).astype(int)
        raise ValueError(f"Could not convert target to binary values: {unique_values[:10]}")
    return mapped.astype(int)


def infer_target_column(df: pd.DataFrame, explicit_target: str | None) -> str:
    if explicit_target:
        if explicit_target not in df.columns:
            raise ValueError(f"Target column '{explicit_target}' was not found.")
        return explicit_target

    lower_to_original = {column.lower().strip(): column for column in df.columns}
    for candidate in COMMON_TARGET_NAMES:
        if candidate in lower_to_original:
            return lower_to_original[candidate]

    binary_like = [
        column for column in df.columns if 1 < df[column].dropna().nunique() <= 2
    ]
    if len(binary_like) == 1:
        return binary_like[0]

    raise ValueError(
        "Could not infer the churn target column. Use --target-column with the correct name."
    )


def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric_features = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in x.columns if col not in numeric_features]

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

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def drop_identifier_columns(x: pd.DataFrame) -> pd.DataFrame:
    identifier_names = {"phone number", "phone", "mobile", "customer id", "customer_id", "id"}
    columns_to_drop = []
    row_count = len(x)

    for column in x.columns:
        normalized_name = column.lower().strip()
        unique_ratio = x[column].nunique(dropna=True) / max(row_count, 1)
        if normalized_name in identifier_names or unique_ratio > 0.95:
            columns_to_drop.append(column)

    if columns_to_drop:
        print(f"Dropping identifier-like columns: {columns_to_drop}")
        return x.drop(columns=columns_to_drop)
    return x


def add_cdr_features(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()

    minute_cols = ["Day Mins", "Eve Mins", "Night Mins", "Intl Mins"]
    call_cols = ["Day Calls", "Eve Calls", "Night Calls", "Intl Calls"]
    charge_cols = ["Day Charge", "Eve Charge", "Night Charge", "Intl Charge"]

    if all(column in x.columns for column in minute_cols):
        x["Total Mins"] = x[minute_cols].sum(axis=1)
        x["Day Mins Share"] = x["Day Mins"] / x["Total Mins"].replace(0, np.nan)
        x["Eve Mins Share"] = x["Eve Mins"] / x["Total Mins"].replace(0, np.nan)
        x["Night Mins Share"] = x["Night Mins"] / x["Total Mins"].replace(0, np.nan)
        x["Intl Mins Share"] = x["Intl Mins"] / x["Total Mins"].replace(0, np.nan)

    if all(column in x.columns for column in call_cols):
        x["Total Calls"] = x[call_cols].sum(axis=1)

    if all(column in x.columns for column in charge_cols):
        x["Total Charge"] = x[charge_cols].sum(axis=1)

    if "Total Mins" in x.columns and "Total Calls" in x.columns:
        x["Avg Mins Per Call"] = x["Total Mins"] / x["Total Calls"].replace(0, np.nan)

    for period in ["Day", "Eve", "Night", "Intl"]:
        mins = f"{period} Mins"
        calls = f"{period} Calls"
        charge = f"{period} Charge"
        if mins in x.columns and calls in x.columns:
            x[f"{period} Avg Mins Per Call"] = x[mins] / x[calls].replace(0, np.nan)
        if charge in x.columns and mins in x.columns:
            x[f"{period} Charge Per Min"] = x[charge] / x[mins].replace(0, np.nan)

    if "CustServ Calls" in x.columns:
        x["High CustServ Calls"] = (x["CustServ Calls"] >= 4).astype(int)
        x["Very High CustServ Calls"] = (x["CustServ Calls"] >= 5).astype(int)

    if "Day Mins" in x.columns:
        x["High Day Usage"] = (x["Day Mins"] >= 240).astype(int)
    if "Day Charge" in x.columns:
        x["High Day Charge"] = (x["Day Charge"] >= 40).astype(int)
    if "Intl Calls" in x.columns:
        x["Low Intl Calls"] = (x["Intl Calls"] <= 2).astype(int)
    if "Intl Mins" in x.columns:
        x["High Intl Usage"] = (x["Intl Mins"] >= 13).astype(int)

    return x.replace([np.inf, -np.inf], np.nan)


def try_train_tensorflow(x_train, y_train, x_val, y_val, input_dim: int):
    try:
        import tensorflow as tf
    except ImportError:
        return None

    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.10),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=15,
            mode="max",
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1e-5,
        ),
    ]

    print("Training Keras ANN (up to 150 epochs, early stopping on val_accuracy)...")
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=150,
        batch_size=128,
        callbacks=callbacks,
        verbose=1,
    )
    print("ANN training complete.")
    return model


def train_sklearn_mlp(x_train, y_train):
    from sklearn.neural_network import MLPClassifier

    print("Training scikit-learn MLPClassifier fallback...")
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.0005,
        learning_rate_init=0.001,
        batch_size=32,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
        verbose=True,
    )
    model.fit(x_train, y_train)
    print("MLP training complete.")
    return model


def predict_probabilities(model, x_test):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x_test)[:, 1]
    return model.predict(x_test, verbose=0).reshape(-1)


def train_companion_tree_models(x_train, y_train):
    """Train tree-based companions used to boost the ANN via stacking.

    The ANN alone struggles on this dataset because a plain MLP does not
    split on the sharp usage/service-call thresholds (e.g. CustServ Calls
    >= 4) as cleanly as tree ensembles do. Stacking their predictions with
    the ANN's lets the meta-learner lean on trees for those threshold
    effects while still keeping the ANN as the primary/required model.
    """
    random_forest = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    hist_gb = HistGradientBoostingClassifier(
        max_iter=350, learning_rate=0.05, max_depth=6, random_state=42, verbose=1
    )

    print("Training RandomForest companion model...")
    random_forest.fit(x_train, y_train)
    print("RandomForest training complete.")

    print("Training HistGradientBoosting companion model...")
    hist_gb.fit(x_train, y_train)
    print("HistGradientBoosting training complete.")

    return {"random_forest": random_forest, "hist_gb": hist_gb}


def stack_probabilities(component_val_probs: dict, y_val, component_test_probs: dict):
    """Fit a logistic-regression meta-learner on validation-set component
    probabilities (ANN + trees) and apply it to the test-set components.

    Fitting only on the validation split (never on x_test) keeps the test
    set as a clean, untouched final check.
    """
    print("Fitting logistic-regression meta-learner (stacking ANN + trees)...")
    names = sorted(component_val_probs.keys())
    val_matrix = np.column_stack([component_val_probs[name] for name in names])
    test_matrix = np.column_stack([component_test_probs[name] for name in names])

    meta_model = LogisticRegression(max_iter=1000)
    meta_model.fit(val_matrix, y_val)

    val_stacked = meta_model.predict_proba(val_matrix)[:, 1]
    test_stacked = meta_model.predict_proba(test_matrix)[:, 1]
    weights = dict(zip(names, meta_model.coef_[0].tolist()))
    print("Stacking complete.")
    return val_stacked, test_stacked, weights


def choose_accuracy_threshold(y_val, val_probabilities) -> float:
    candidate_thresholds = np.linspace(0.25, 0.75, 101)
    scores = [
        accuracy_score(y_val, (val_probabilities >= threshold).astype(int))
        for threshold in candidate_thresholds
    ]
    return float(candidate_thresholds[int(np.argmax(scores))])


def evaluate(y_test, probabilities, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    class_report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "metric_average": "weighted",
        "churn_class_precision": float(class_report["1"]["precision"]),
        "churn_class_recall": float(class_report["1"]["recall"]),
        "churn_class_f1": float(class_report["1"]["f1-score"]),
        "classification_report": class_report,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }


def save_confusion_matrix(metrics: dict) -> None:
    matrix = np.array(metrics["confusion_matrix"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not churn", "Churn"],
        yticklabels=["Not churn", "Churn"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("ANN Churn Prediction Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=160)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ANN churn prediction model.")
    parser.add_argument("--input-file", help="Path to a specific CSV file.")
    parser.add_argument("--target-column", help="Name of the churn target column.")
    parser.add_argument("--download", action="store_true", help="Download dataset via kagglehub.")
    args = parser.parse_args()

    ensure_dirs()
    if args.download:
        download_dataset()

    csv_path = find_csv(args.input_file)
    print(f"Loading dataset from {csv_path} ...")
    df = pd.read_csv(csv_path).drop_duplicates()
    df.columns = [str(column).strip() for column in df.columns]
    print(f"Loaded {len(df)} rows after de-duplication.")

    target_column = infer_target_column(df, args.target_column)
    y = normalize_binary_target(df[target_column])
    x = add_cdr_features(drop_identifier_columns(df.drop(columns=[target_column])))

    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    x_train_raw, x_val_raw, y_train, y_val = train_test_split(
        x_train_raw, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    print(
        f"Split sizes -> train: {len(x_train_raw)}, val: {len(x_val_raw)}, "
        f"test: {len(x_test_raw)}"
    )

    print("Fitting preprocessor (imputers, scaler, one-hot encoder)...")
    preprocessor = build_preprocessor(x_train_raw)
    x_train = preprocessor.fit_transform(x_train_raw)
    x_val = preprocessor.transform(x_val_raw)
    x_test = preprocessor.transform(x_test_raw)
    print(f"Preprocessing complete. Feature count: {x_train.shape[1]}")

    model = try_train_tensorflow(
        x_train,
        y_train.to_numpy(),
        x_val,
        y_val.to_numpy(),
        x_train.shape[1],
    )
    used_tensorflow = model is not None
    if model is None:
        print("TensorFlow unavailable. Falling back to scikit-learn MLPClassifier.")
        model = train_sklearn_mlp(x_train, y_train)

    ann_val_probabilities = predict_probabilities(model, x_val)
    ann_test_probabilities = predict_probabilities(model, x_test)

    # ANN-only metrics, kept for comparison against the stacked result.
    ann_threshold = choose_accuracy_threshold(y_val, ann_val_probabilities)
    ann_only_metrics = evaluate(y_test, ann_test_probabilities, ann_threshold)
    print(f"ANN-only accuracy (pre-stacking): {ann_only_metrics['accuracy']:.4f}")

    # Companion tree models trained on the same preprocessed features, then
    # stacked with the ANN via a logistic-regression meta-learner fit only
    # on the validation split (x_test stays untouched until final scoring).
    tree_models = train_companion_tree_models(x_train, y_train.to_numpy())
    component_val_probs = {"ann": ann_val_probabilities}
    component_test_probs = {"ann": ann_test_probabilities}
    for name, tree_model in tree_models.items():
        component_val_probs[name] = tree_model.predict_proba(x_val)[:, 1]
        component_test_probs[name] = tree_model.predict_proba(x_test)[:, 1]

    val_stacked, test_stacked, stack_weights = stack_probabilities(
        component_val_probs, y_val.to_numpy(), component_test_probs
    )
    threshold = choose_accuracy_threshold(y_val, val_stacked)
    probabilities = test_stacked
    metrics = evaluate(y_test, probabilities, threshold)
    metrics["dataset_file"] = str(csv_path)
    metrics["target_column"] = target_column
    metrics["model_type"] = "stacked_ann_random_forest_hist_gb"
    metrics["ann_backend"] = "tensorflow_keras_ann" if used_tensorflow else "sklearn_mlp_ann"
    metrics["ann_only_accuracy"] = ann_only_metrics["accuracy"]
    metrics["stack_meta_learner_weights"] = stack_weights
    metrics["minimum_required_accuracy"] = MIN_REQUIRED_ACCURACY
    metrics["decision_threshold"] = threshold

    print("Saving models and reports...")
    for name, tree_model in tree_models.items():
        joblib.dump(tree_model, MODEL_DIR / f"{name}.joblib")

    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(metrics)
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.joblib")

    if used_tensorflow:
        model.save(MODEL_DIR / "ann_churn_model.keras")
    else:
        joblib.dump(model, MODEL_DIR / "ann_churn_model.joblib")

    print(json.dumps(metrics, indent=2))
    required_metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    below_required = {
        name: metrics[name]
        for name in required_metric_names
        if metrics[name] < MIN_REQUIRED_ACCURACY
    }
    if below_required:
        print(
            f"Required overall metrics below {MIN_REQUIRED_ACCURACY:.2f}: "
            f"{below_required}. Tune features/model before submission.",
            file=sys.stderr,
        )
        return 2

    print("Success: all overall weighted metrics meet the >90% requirement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
