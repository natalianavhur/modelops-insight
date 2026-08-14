from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from evaluation.backtesting_service import (
    BacktestingError,
    run_walk_forward_backtest,
    save_backtest_report,
)


@pytest.fixture
def temp_backtest_features(tmp_path: Path) -> Path:
    rows = []
    for i in range(120):
        rows.append(
            {
                "Date": f"2024-01-{(i % 28) + 1:02d}",
                "ticker": "AAPL",
                "sector": "Technology",
                "Open": 100 + i,
                "High": 101 + i,
                "Low": 99 + i,
                "Close": 100 + i,
                "Volume": 1000 + (i * 10),
                "return": 0.01 if i % 2 == 0 else -0.01,
                "ma_5": 100 + i * 0.5,
                "ma_10": 100 + i * 0.4,
                "vol_change": 0.02 if i % 3 == 0 else -0.01,
                "target": 1 if i % 2 == 0 else 0,
            }
        )

    df = pd.DataFrame(rows)
    features_path = tmp_path / "features.csv"
    df.to_csv(features_path, index=False)
    return features_path


def test_run_walk_forward_backtest_returns_expected_structure(temp_backtest_features):
    report = run_walk_forward_backtest(
        features_path=temp_backtest_features,
        initial_train_size=60,
        test_window_size=20,
        step_size=20,
    )

    assert report["strategy"] == "walk_forward"
    assert "summary" in report
    assert "windows" in report
    assert len(report["windows"]) > 0

    first_window = report["windows"][0]
    assert "accuracy" in first_window
    assert "precision" in first_window
    assert "recall" in first_window
    assert "f1_score" in first_window
    assert "train_start_date" in first_window
    assert "test_end_date" in first_window


def test_backtest_summary_contains_mean_metrics(temp_backtest_features):
    report = run_walk_forward_backtest(
        features_path=temp_backtest_features,
        initial_train_size=60,
        test_window_size=20,
        step_size=20,
    )

    summary = report["summary"]
    assert "mean_accuracy" in summary
    assert "mean_precision" in summary
    assert "mean_recall" in summary
    assert "mean_f1_score" in summary


def test_save_backtest_report_writes_json(temp_backtest_features, tmp_path):
    report = run_walk_forward_backtest(
        features_path=temp_backtest_features,
        initial_train_size=60,
        test_window_size=20,
        step_size=20,
    )

    output_path = tmp_path / "backtesting_report.json"
    written = save_backtest_report(report, output_path=output_path)

    assert written.exists()

    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["strategy"] == "walk_forward"
    assert "summary" in payload
    assert "windows" in payload


def test_backtest_raises_if_not_enough_rows(temp_backtest_features):
    with pytest.raises(BacktestingError):
        run_walk_forward_backtest(
            features_path=temp_backtest_features,
            initial_train_size=200,
            test_window_size=20,
            step_size=20,
        )