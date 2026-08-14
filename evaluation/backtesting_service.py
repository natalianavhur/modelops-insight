from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression


FEATURES_PATH = Path("data/processed/features.csv")
BACKTEST_REPORT_PATH = Path("data/processed/backtesting_report.json")
FEATURE_COLUMNS = ["return", "ma_5", "ma_10", "Volume"]


class BacktestingError(Exception):
    pass


def load_feature_data(features_path: str | Path = FEATURES_PATH) -> pd.DataFrame:
    df = pd.read_csv(features_path)

    if "Date" not in df.columns or "target" not in df.columns:
        raise BacktestingError("features.csv must contain Date and target columns.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("Date").reset_index(drop=True)

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise BacktestingError(f"Missing required feature columns: {missing}")

    return df


def compute_window_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def run_walk_forward_backtest(
    model=None,
    features_path: str | Path = FEATURES_PATH,
    initial_train_size: int = 3000,
    test_window_size: int = 500,
    step_size: int = 500,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    if model is None:
        model = LogisticRegression(max_iter=1000, random_state=42)

    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS

    df = load_feature_data(features_path)

    if len(df) < initial_train_size + test_window_size:
        raise BacktestingError("Not enough rows for requested backtest configuration.")

    windows: list[dict[str, Any]] = []
    start_test = initial_train_size
    window_id = 1

    while start_test + test_window_size <= len(df):
        train_df = df.iloc[:start_test].copy()
        test_df = df.iloc[start_test:start_test + test_window_size].copy()

        X_train = train_df[feature_columns]
        y_train = train_df["target"]

        X_test = test_df[feature_columns]
        y_test = test_df["target"]

        current_model = clone(model)
        current_model.fit(X_train, y_train)
        preds = current_model.predict(X_test)

        metrics = compute_window_metrics(y_test, preds)

        windows.append(
            {
                "window_id": window_id,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "train_start_date": str(train_df["Date"].min().date()),
                "train_end_date": str(train_df["Date"].max().date()),
                "test_start_date": str(test_df["Date"].min().date()),
                "test_end_date": str(test_df["Date"].max().date()),
                **metrics,
            }
        )

        window_id += 1
        start_test += step_size

    summary = {
        "window_count": len(windows),
        "mean_accuracy": float(pd.DataFrame(windows)["accuracy"].mean()),
        "mean_precision": float(pd.DataFrame(windows)["precision"].mean()),
        "mean_recall": float(pd.DataFrame(windows)["recall"].mean()),
        "mean_f1_score": float(pd.DataFrame(windows)["f1_score"].mean()),
    }

    return {
        "strategy": "walk_forward",
        "initial_train_size": initial_train_size,
        "test_window_size": test_window_size,
        "step_size": step_size,
        "feature_columns": feature_columns,
        "summary": summary,
        "windows": windows,
    }


def save_backtest_report(
    report: dict[str, Any],
    output_path: str | Path = BACKTEST_REPORT_PATH,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    report = run_walk_forward_backtest()
    path = save_backtest_report(report)
    print(f"Saved backtesting report to: {path}")
    print(json.dumps(report["summary"], indent=2))

if __name__ == "__main__":
    main()