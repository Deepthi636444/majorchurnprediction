from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "raw" / "CDR-Call-Details.csv"


def main() -> None:
    df = pd.read_csv(DATA_FILE).drop_duplicates()
    y = df["Churn"].astype(int)
    x = df.drop(columns=["Churn", "Phone Number"])
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_features = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in x.columns if col not in numeric_features]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1, class_weight=None
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300, random_state=42, n_jobs=-1, class_weight=None
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.06, random_state=42
        ),
    }

    for name, model in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        prob = pipe.predict_proba(x_test)[:, 1]
        print(name, "accuracy", round(accuracy_score(y_test, pred), 4), "auc", round(roc_auc_score(y_test, prob), 4))


if __name__ == "__main__":
    main()
