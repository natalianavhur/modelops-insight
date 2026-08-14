from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from database.db import get_conn
from database.queries import get_latest_dataset_version_id
from database.registry import register_model_version, add_metric, log_audit_event
from lifecycle.approval_service import approve_model, ThresholdNotMetError
from lifecycle.activation_service import activate_model
from lifecycle.comparison_service import ensure_candidate_beats_active, ActiveModelNotFoundError, ComparisonError


FEATURES_PATH = Path("data/processed/features.csv")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("data/processed")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

COMPARISON_REPORT_PATH = REPORTS_DIR / "model_comparison_report.json"

FEATURE_COLUMNS = ["return", "ma_5", "ma_10", "Volume"]
PRIMARY_METRIC = "f1_score"


def load_and_split_features(features_path: str | Path = FEATURES_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(features_path)

    if "Date" not in df.columns:
        raise ValueError("features.csv must contain a Date column for chronological splitting.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("Date").reset_index(drop=True)

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    return train_df, test_df


def evaluate_model(model, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target"]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target"]

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    cm = confusion_matrix(y_test, preds)

    probability_available = hasattr(model, "predict_proba")

    return {
        "model": model,
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "train_start_date": str(train_df["Date"].min().date()),
        "train_end_date": str(train_df["Date"].max().date()),
        "test_start_date": str(test_df["Date"].min().date()),
        "test_end_date": str(test_df["Date"].max().date()),
        "test_target_distribution": {
            str(k): int(v) for k, v in y_test.value_counts().to_dict().items()
        },
        "probability_available": probability_available,
    }


def register_trained_model(
    algorithm: str,
    evaluation: dict[str, Any],
    dataset_version_id: str,
    db_path: str | Path | None = None,
) -> str:
    temp_artifact_path = "models/PENDING.pkl"

    model_version_id = register_model_version(
        dataset_version_id=dataset_version_id,
        algorithm=algorithm,
        feature_list=FEATURE_COLUMNS,
        state="CANDIDATE",
        artifact_path=temp_artifact_path,
        notes=f"{algorithm} trained in three-model comparison workflow",
        db_path=db_path,
    )

    artifact_path = MODELS_DIR / f"{model_version_id}.pkl"
    joblib.dump(evaluation["model"], artifact_path)

    with get_conn(db_path) as conn:
        conn.execute(
            "UPDATE model_versions SET artifact_path = ? WHERE model_version_id = ?",
            (artifact_path.as_posix(), model_version_id),
        )

    add_metric(model_version_id, "accuracy", evaluation["accuracy"], details={}, db_path=db_path)
    add_metric(model_version_id, "precision", evaluation["precision"], details={}, db_path=db_path)
    add_metric(model_version_id, "recall", evaluation["recall"], details={}, db_path=db_path)
    add_metric(model_version_id, "f1_score", evaluation["f1_score"], details={}, db_path=db_path)
    add_metric(
        model_version_id,
        "confusion_matrix",
        0.0,
        details={"matrix": evaluation["confusion_matrix"]},
        db_path=db_path,
    )

    log_audit_event(
        event_type="MODEL_TRAINED",
        entity_type="model_version",
        entity_id=model_version_id,
        payload={
            "algorithm": algorithm,
            "rows_train": evaluation["rows_train"],
            "rows_test": evaluation["rows_test"],
            "train_start_date": evaluation["train_start_date"],
            "train_end_date": evaluation["train_end_date"],
            "test_start_date": evaluation["test_start_date"],
            "test_end_date": evaluation["test_end_date"],
        },
        db_path=db_path,
    )

    return model_version_id


def build_model_configs() -> list[tuple[str, Any]]:
    return [
        ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=42)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("GradientBoosting", GradientBoostingClassifier(random_state=42)),
    ]


def choose_best_model(results: list[dict[str, Any]], metric_name: str = PRIMARY_METRIC) -> dict[str, Any]:
    if metric_name not in {"accuracy", "precision", "recall", "f1_score"}:
        raise ValueError(f"Unsupported primary metric: {metric_name}")

    return max(results, key=lambda x: x[metric_name])


def maybe_promote_best_model(
    best_result: dict[str, Any],
    operator_role: str = "System Owner",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    model_version_id = best_result["model_version_id"]

    approval_result = None
    activation_result = None

    try:
        approval_result = approve_model(
            model_version_id=model_version_id,
            approver_role=operator_role,
            reason_text=f"Best model selected by {PRIMARY_METRIC} in comparison workflow",
            db_path=db_path,
        )
    except ThresholdNotMetError:
        return {
            "model_version_id": model_version_id,
            "approved": False,
            "activated": False,
            "reason": "best_model_failed_thresholds",
        }

    try:
        ensure_candidate_beats_active(
            candidate_model_version_id=model_version_id,
            metric_name=PRIMARY_METRIC,
            db_path=db_path,
        )
        activation_result = activate_model(
            model_version_id=model_version_id,
            activated_by_role=operator_role,
            reason_text=f"Best approved model selected by {PRIMARY_METRIC}",
            db_path=db_path,
        )
    except ActiveModelNotFoundError:
        activation_result = activate_model(
            model_version_id=model_version_id,
            activated_by_role=operator_role,
            reason_text="First active model established from comparison workflow",
            db_path=db_path,
        )
    except ComparisonError:
        return {
            "model_version_id": model_version_id,
            "approved": True,
            "activated": False,
            "reason": "best_candidate_did_not_beat_current_active",
        }

    return {
        "model_version_id": model_version_id,
        "approved": approval_result is not None,
        "activated": activation_result is not None,
        "reason": None,
    }


def run_three_model_workflow(
    features_path: str | Path = FEATURES_PATH,
    comparison_report_path: str | Path = COMPARISON_REPORT_PATH,
    promote_best: bool = True,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    train_df, test_df = load_and_split_features(features_path)
    dataset_version_id = get_latest_dataset_version_id(db_path=db_path)

    results: list[dict[str, Any]] = []

    for algorithm, model in build_model_configs():
        evaluation = evaluate_model(model, train_df, test_df)
        model_version_id = register_trained_model(
            algorithm=algorithm,
            evaluation=evaluation,
            dataset_version_id=dataset_version_id,
            db_path=db_path,
        )

        results.append(
            {
                "model_version_id": model_version_id,
                "algorithm": algorithm,
                "accuracy": evaluation["accuracy"],
                "precision": evaluation["precision"],
                "recall": evaluation["recall"],
                "f1_score": evaluation["f1_score"],
                "confusion_matrix": evaluation["confusion_matrix"],
                "artifact_path": str(MODELS_DIR / f"{model_version_id}.pkl"),
            }
        )

    best_result = choose_best_model(results, metric_name=PRIMARY_METRIC)

    promotion_result = None
    if promote_best:
        promotion_result = maybe_promote_best_model(
            best_result=best_result,
            operator_role="System Owner",
            db_path=db_path,
        )

    report = {
        "primary_metric": PRIMARY_METRIC,
        "models": results,
        "best_model": best_result,
        "promotion_result": promotion_result,
    }

    comparison_report_path = Path(comparison_report_path)
    comparison_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    log_audit_event(
        event_type="MODEL_COMPARISON_WORKFLOW_COMPLETED",
        entity_type="dataset_version",
        entity_id=dataset_version_id,
        payload={
            "primary_metric": PRIMARY_METRIC,
            "best_model_version_id": best_result["model_version_id"],
            "best_algorithm": best_result["algorithm"],
            "report_path": comparison_report_path.as_posix(),
        },
        db_path=db_path,
    )

    return report


def main() -> None:
    report = run_three_model_workflow(promote_best=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()