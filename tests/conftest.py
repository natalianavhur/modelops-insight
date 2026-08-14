from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from api.main import app


@pytest.fixture
def temp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "test_modelops.db"


@pytest.fixture
def temp_features_path(tmp_path: Path) -> Path:
    features_path = tmp_path / "features.csv"

    df = pd.DataFrame(
        [
            {
                "Date": "2024-01-10",
                "ticker": "AAPL",
                "return": 0.01,
                "ma_5": 180.0,
                "ma_10": 178.0,
                "Volume": 1000000,
                "target": 1,
            },
            {
                "Date": "2024-01-11",
                "ticker": "AAPL",
                "return": 0.02,
                "ma_5": 181.0,
                "ma_10": 179.0,
                "Volume": 1100000,
                "target": 1,
            },
            {
                "Date": "2024-01-11",
                "ticker": "MSFT",
                "return": -0.01,
                "ma_5": 320.0,
                "ma_10": 318.0,
                "Volume": 900000,
                "target": 0,
            },
        ]
    )
    df.to_csv(features_path, index=False)
    return features_path


@pytest.fixture
def temp_model_artifact(tmp_path: Path) -> Path:
    artifact_path = tmp_path / "active_model.pkl"

    X = pd.DataFrame(
        [
            {"return": 0.01, "ma_5": 180.0, "ma_10": 178.0, "Volume": 1000000},
            {"return": -0.02, "ma_5": 175.0, "ma_10": 177.0, "Volume": 1200000},
            {"return": 0.03, "ma_5": 182.0, "ma_10": 179.0, "Volume": 900000},
            {"return": -0.01, "ma_5": 178.0, "ma_10": 180.0, "Volume": 950000},
        ]
    )
    y = [1, 0, 1, 0]

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    joblib.dump(model, artifact_path)

    return artifact_path


@pytest.fixture
def seeded_db(temp_db_path: Path, temp_model_artifact: Path) -> dict:
    conn = sqlite3.connect(temp_db_path)
    conn.row_factory = sqlite3.Row

    conn.executescript(
        """
        CREATE TABLE dataset_versions (
            dataset_version_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            source TEXT NOT NULL,
            tickers TEXT NOT NULL,
            sectors TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            date_min TEXT NOT NULL,
            date_max TEXT NOT NULL,
            file_path TEXT NOT NULL,
            schema_hash TEXT NOT NULL
        );

        CREATE TABLE model_versions (
            model_version_id TEXT PRIMARY KEY,
            created_at TEXT,
            dataset_version_id TEXT NOT NULL,
            algorithm TEXT NOT NULL,
            feature_list TEXT NOT NULL,
            state TEXT NOT NULL,
            artifact_path TEXT NOT NULL,
            notes TEXT,
            FOREIGN KEY (dataset_version_id) REFERENCES dataset_versions(dataset_version_id)
        );

        CREATE TABLE evaluation_metrics (
            evaluation_id TEXT PRIMARY KEY,
            model_version_id TEXT NOT NULL,
            metric_name TEXT NOT NULL,
            metric_value REAL NOT NULL,
            details_json TEXT,
            created_at TEXT,
            FOREIGN KEY (model_version_id) REFERENCES model_versions(model_version_id)
        );

        CREATE TABLE audit_events (
            event_id TEXT PRIMARY KEY,
            created_at TEXT,
            event_type TEXT,
            entity_type TEXT,
            entity_id TEXT,
            payload_json TEXT
        );

        CREATE TABLE approval_log (
            decision_id TEXT PRIMARY KEY,
            model_version_id TEXT NOT NULL,
            decided_at TEXT NOT NULL,
            decided_by_role TEXT NOT NULL,
            decision_type TEXT NOT NULL,
            decision TEXT NOT NULL,
            reason_text TEXT,
            metrics_snapshot_json TEXT,
            FOREIGN KEY (model_version_id) REFERENCES model_versions(model_version_id)
        );

        CREATE TABLE drift_events (
            drift_event_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            model_version_id TEXT NOT NULL,
            feature_name TEXT NOT NULL,
            drift_metric_name TEXT NOT NULL,
            drift_metric_value REAL NOT NULL,
            threshold_value REAL NOT NULL,
            window_start TEXT NOT NULL,
            window_end TEXT NOT NULL,
            acknowledged INTEGER NOT NULL DEFAULT 0,
            acknowledged_at TEXT,
            decision TEXT,
            FOREIGN KEY (model_version_id) REFERENCES model_versions(model_version_id)
        );

        CREATE TABLE dashboard_review_log (
            review_id TEXT PRIMARY KEY,
            review_date TEXT NOT NULL,
            reviewer_name TEXT NOT NULL,
            confirmation_statement TEXT NOT NULL
        );
        """
    )

    conn.execute(
        """
        INSERT INTO dataset_versions (
            dataset_version_id, created_at, source, tickers, sectors,
            start_date, end_date, row_count, date_min, date_max, file_path, schema_hash
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "ds_001",
            "2026-03-13T00:00:00Z",
            "test_source",
            json.dumps(["AAPL", "MSFT"]),
            json.dumps(["Technology"]),
            "2024-01-01",
            "2024-01-31",
            3,
            "2024-01-10",
            "2024-01-11",
            "data/processed/features.csv",
            "fakehash",
        ),
    )

    feature_list = json.dumps(["return", "ma_5", "ma_10", "Volume"])

    conn.execute(
        """
        INSERT INTO model_versions (
            model_version_id, created_at, dataset_version_id, algorithm,
            feature_list, state, artifact_path, notes
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "model_active_001",
            "2026-03-13T00:01:00Z",
            "ds_001",
            "LogisticRegression",
            feature_list,
            "ACTIVE",
            str(temp_model_artifact),
            "active test model",
        ),
    )

    conn.execute(
        """
        INSERT INTO model_versions (
            model_version_id, created_at, dataset_version_id, algorithm,
            feature_list, state, artifact_path, notes
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "model_candidate_001",
            "2026-03-13T00:02:00Z",
            "ds_001",
            "LogisticRegression",
            feature_list,
            "CANDIDATE",
            str(temp_model_artifact),
            "candidate test model",
        ),
    )

    conn.commit()
    conn.close()

    return {
        "db_path": temp_db_path,
        "active_model_id": "model_active_001",
        "candidate_model_id": "model_candidate_001",
        "dataset_version_id": "ds_001",
    }


@pytest.fixture
def patch_test_db(monkeypatch, seeded_db):
    monkeypatch.setenv("MODELOPS_DB_PATH", str(seeded_db["db_path"]))
    return seeded_db["db_path"]


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)