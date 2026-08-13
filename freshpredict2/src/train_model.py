"""
Final production training pipeline — combines the choices demonstrated and
justified in eda.py / scaling.py / encoding.py / missing_values.py into one
trained, packaged model:
  - One-Hot encoding for Fruit (justified in encoding.py: nominal, low cardinality)
  - StandardScaler for numeric features (justified in scaling.py for the
    linear baseline; harmless for the tree champion)
  - SimpleImputer as a safety net (this dataset has no real missing values,
    but the production pipeline stays robust to future data that might)
  - RandomForest vs LogisticRegression, champion selected by test ROC-AUC

Run standalone with: python src/train_model.py
Outputs: models/champion.joblib, models/registry.json
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from data_cleaning import run as clean_run

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_COLS = ["Temp", "Humid (%)", "Light (Fux)", "CO2 (pmm)"]
CATEGORICAL_COLS = ["Fruit"]


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())])
    categorical_pipeline = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_COLS),
        ("cat", categorical_pipeline, CATEGORICAL_COLS),
    ])


def evaluate(pipeline, X_test, y_test) -> dict:
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }


def run() -> dict:
    df = clean_run(save=True)
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = (df["Class"] == "Good").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    candidates = {
        "logistic_regression": Pipeline([("preprocessor", build_preprocessor()),
                                           ("classifier", LogisticRegression(max_iter=2000))]),
        "random_forest": Pipeline([("preprocessor", build_preprocessor()),
                                     ("classifier", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))]),
    }

    results = {}
    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        results[name] = evaluate(pipeline, X_test, y_test)
        print(f"[train_model] {name}: {results[name]}")

    champion_name = max(results, key=lambda n: results[n]["roc_auc"])
    champion_pipeline = candidates[champion_name]
    joblib.dump(champion_pipeline, MODELS_DIR / "champion.joblib")

    registry = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "champion_model": champion_name,
        "champion_artifact": "champion.joblib",
        "feature_columns": list(X.columns),
        "target_mapping": {"0": "Bad", "1": "Good"},
        "test_metrics_all_models": results,
    }
    with open(MODELS_DIR / "registry.json", "w") as f:
        json.dump(registry, f, indent=2)

    print(f"[train_model] Champion: {champion_name} — saved to models/champion.joblib")
    return registry


if __name__ == "__main__":
    run()
