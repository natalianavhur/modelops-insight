from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from database.registry import register_model_version, add_metric, log_audit_event
from database.queries import get_latest_dataset_version_id
from database.db import get_conn


FEATURES_PATH = Path("data/processed/features.csv")
METRICS_PATH = Path("data/processed/baseline_metrics.json")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

ALGORITHM = "LogisticRegression"
FEATURE_COLUMNS = ["return", "ma_5", "ma_10", "Volume"]


def train_baseline_model(
    features_path: str | Path = FEATURES_PATH,
    metrics_path: str | Path = METRICS_PATH,
    models_dir: str | Path = MODELS_DIR,
) -> dict:
    features_path = Path(features_path)
    metrics_path = Path(metrics_path)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(features_path)

    if "Date" not in df.columns:
        raise ValueError("features.csv must contain a Date column for chronological splitting.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("Date").reset_index(drop=True)

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target"]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    cm = confusion_matrix(y_test, preds)

    metrics_payload = {
        "algorithm": ALGORITHM,
        "features": FEATURE_COLUMNS,
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "rows_total": int(len(df)),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "train_start_date": str(train_df["Date"].min().date()),
        "train_end_date": str(train_df["Date"].max().date()),
        "test_start_date": str(test_df["Date"].min().date()),
        "test_end_date": str(test_df["Date"].max().date()),
        "test_target_distribution": {
            str(k): int(v) for k, v in y_test.value_counts().to_dict().items()
        },
    }

    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    dataset_version_id = get_latest_dataset_version_id()

    temp_artifact_path = "models/PENDING.pkl"

    model_version_id = register_model_version(
        dataset_version_id=dataset_version_id,
        algorithm=ALGORITHM,
        feature_list=FEATURE_COLUMNS,
        state="CANDIDATE",
        artifact_path=temp_artifact_path,
        notes="Baseline model trained from features.csv with chronological split",
    )

    artifact_path = models_dir / f"{model_version_id}.pkl"
    joblib.dump(model, artifact_path)

    with get_conn() as conn:
        conn.execute(
            "UPDATE model_versions SET artifact_path = ? WHERE model_version_id = ?",
            (artifact_path.as_posix(), model_version_id),
        )

    add_metric(model_version_id, "accuracy", float(acc), details={"split": "chronological_80_20"})
    add_metric(model_version_id, "precision", float(precision), details={})
    add_metric(model_version_id, "recall", float(recall), details={})
    add_metric(model_version_id, "f1_score", float(f1), details={})
    add_metric(model_version_id, "confusion_matrix", 0.0, details={"matrix": cm.tolist()})

    log_audit_event(
        event_type="MODEL_TRAINED",
        entity_type="model_version",
        entity_id=model_version_id,
        payload={
            "metrics_path": metrics_path.as_posix(),
            "algorithm": ALGORITHM,
            "rows_train": int(len(train_df)),
            "rows_test": int(len(test_df)),
        },
    )

    return {
        "model_version_id": model_version_id,
        "artifact_path": artifact_path.as_posix(),
        "metrics_path": metrics_path.as_posix(),
        "metrics": metrics_payload,
    }


def main() -> None:
    result = train_baseline_model()
    print("Saved metrics to:", Path(result["metrics_path"]).resolve())
    print("Saved model to:", Path(result["artifact_path"]).resolve())
    print("Registered model_version_id:", result["model_version_id"])


if __name__ == "__main__":
    main()