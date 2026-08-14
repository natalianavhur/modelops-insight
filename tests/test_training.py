from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from training.train_model import train_baseline_model


@pytest.fixture
def temp_training_features(tmp_path: Path) -> Path:
    features_path = tmp_path / "features.csv"

    df = pd.DataFrame(
        [
            {"Date": "2024-01-01", "ticker": "AAPL", "return": 0.01, "ma_5": 100, "ma_10": 99, "Volume": 1000, "target": 1},
            {"Date": "2024-01-02", "ticker": "AAPL", "return": -0.01, "ma_5": 101, "ma_10": 100, "Volume": 1100, "target": 0},
            {"Date": "2024-01-03", "ticker": "AAPL", "return": 0.02, "ma_5": 102, "ma_10": 101, "Volume": 1200, "target": 1},
            {"Date": "2024-01-04", "ticker": "AAPL", "return": -0.02, "ma_5": 101, "ma_10": 101, "Volume": 1300, "target": 0},
            {"Date": "2024-01-05", "ticker": "AAPL", "return": 0.03, "ma_5": 103, "ma_10": 102, "Volume": 1400, "target": 1},
            {"Date": "2024-01-06", "ticker": "AAPL", "return": -0.01, "ma_5": 104, "ma_10": 103, "Volume": 1500, "target": 0},
            {"Date": "2024-01-07", "ticker": "AAPL", "return": 0.02, "ma_5": 105, "ma_10": 104, "Volume": 1600, "target": 1},
            {"Date": "2024-01-08", "ticker": "AAPL", "return": -0.02, "ma_5": 104, "ma_10": 104, "Volume": 1700, "target": 0},
            {"Date": "2024-01-09", "ticker": "AAPL", "return": 0.01, "ma_5": 106, "ma_10": 105, "Volume": 1800, "target": 1},
            {"Date": "2024-01-10", "ticker": "AAPL", "return": -0.01, "ma_5": 107, "ma_10": 106, "Volume": 1900, "target": 0},
        ]
    )
    df.to_csv(features_path, index=False)
    return features_path


def test_training_writes_metrics_json(patch_test_db, monkeypatch, seeded_db, temp_training_features, tmp_path):
    metrics_path = tmp_path / "baseline_metrics.json"
    models_dir = tmp_path / "models"

    monkeypatch.setattr(
        "training.train_model.get_latest_dataset_version_id",
        lambda: seeded_db["dataset_version_id"],
    )

    result = train_baseline_model(
        features_path=temp_training_features,
        metrics_path=metrics_path,
        models_dir=models_dir,
    )

    assert metrics_path.exists()

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "accuracy" in payload
    assert "precision" in payload
    assert "recall" in payload
    assert "f1_score" in payload
    assert "train_start_date" in payload
    assert "test_end_date" in payload


def test_training_registers_model_and_artifact(patch_test_db, monkeypatch, seeded_db, temp_training_features, tmp_path):
    metrics_path = tmp_path / "baseline_metrics.json"
    models_dir = tmp_path / "models"

    monkeypatch.setattr(
        "training.train_model.get_latest_dataset_version_id",
        lambda: seeded_db["dataset_version_id"],
    )

    result = train_baseline_model(
        features_path=temp_training_features,
        metrics_path=metrics_path,
        models_dir=models_dir,
    )

    assert Path(result["artifact_path"]).exists()
    assert result["model_version_id"] is not None


def test_training_persists_metrics_to_sqlite(patch_test_db, monkeypatch, seeded_db, temp_training_features, tmp_path):
    metrics_path = tmp_path / "baseline_metrics.json"
    models_dir = tmp_path / "models"

    monkeypatch.setattr(
        "training.train_model.get_latest_dataset_version_id",
        lambda: seeded_db["dataset_version_id"],
    )

    result = train_baseline_model(
        features_path=temp_training_features,
        metrics_path=metrics_path,
        models_dir=models_dir,
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    rows = conn.execute(
        """
        SELECT metric_name
        FROM evaluation_metrics
        WHERE model_version_id = ?
        """,
        (result["model_version_id"],),
    ).fetchall()
    conn.close()

    metric_names = {row[0] for row in rows}

    assert "accuracy" in metric_names
    assert "precision" in metric_names
    assert "recall" in metric_names
    assert "f1_score" in metric_names
    assert "confusion_matrix" in metric_names


def test_training_logs_audit_event(patch_test_db, monkeypatch, seeded_db, temp_training_features, tmp_path):
    metrics_path = tmp_path / "baseline_metrics.json"
    models_dir = tmp_path / "models"

    monkeypatch.setattr(
        "training.train_model.get_latest_dataset_version_id",
        lambda: seeded_db["dataset_version_id"],
    )

    result = train_baseline_model(
        features_path=temp_training_features,
        metrics_path=metrics_path,
        models_dir=models_dir,
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT event_type, entity_type, entity_id
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (result["model_version_id"],),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == "MODEL_TRAINED"
    assert row[1] == "model_version"
    assert row[2] == result["model_version_id"]