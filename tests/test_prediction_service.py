from __future__ import annotations

import sqlite3

import pytest

from api.prediction_service import (
    predict_for_ticker,
    ModelNotFoundError,
    ModelNotActiveError,
    InvalidTickerError,
    ArtifactMissingError,
)


def test_predict_rejects_unknown_model_version(seeded_db, temp_features_path):
    with pytest.raises(ModelNotFoundError):
        predict_for_ticker(
            ticker="AAPL",
            model_version_id="missing_model",
            db_path=seeded_db["db_path"],
            features_path=temp_features_path,
        )


def test_predict_rejects_non_active_model(seeded_db, temp_features_path):
    with pytest.raises(ModelNotActiveError):
        predict_for_ticker(
            ticker="AAPL",
            model_version_id=seeded_db["candidate_model_id"],
            db_path=seeded_db["db_path"],
            features_path=temp_features_path,
        )


def test_predict_rejects_invalid_ticker(seeded_db, temp_features_path):
    with pytest.raises(InvalidTickerError):
        predict_for_ticker(
            ticker="BADTICKER",
            model_version_id=seeded_db["active_model_id"],
            db_path=seeded_db["db_path"],
            features_path=temp_features_path,
        )


def test_predict_returns_traceable_result_for_active_model(seeded_db, temp_features_path):
    result = predict_for_ticker(
        ticker="AAPL",
        model_version_id=seeded_db["active_model_id"],
        db_path=seeded_db["db_path"],
        features_path=temp_features_path,
    )

    assert result.ticker == "AAPL"
    assert result.model_version_id == seeded_db["active_model_id"]
    assert result.dataset_version_id == seeded_db["dataset_version_id"]
    assert result.feature_row_date == "2024-01-11"
    assert result.prediction in (0, 1)
    assert result.timestamp is not None


def test_predict_logs_successful_prediction_event(seeded_db, temp_features_path):
    predict_for_ticker(
        ticker="AAPL",
        model_version_id=seeded_db["active_model_id"],
        db_path=seeded_db["db_path"],
        features_path=temp_features_path,
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT event_type, entity_type, entity_id, payload_json
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (seeded_db["active_model_id"],),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == "PREDICTION_SUCCEEDED"
    assert row[1] == "model_version"
    assert row[2] == seeded_db["active_model_id"]


def test_predict_logs_blocked_prediction_event(seeded_db, temp_features_path):
    with pytest.raises(ModelNotActiveError):
        predict_for_ticker(
            ticker="AAPL",
            model_version_id=seeded_db["candidate_model_id"],
            db_path=seeded_db["db_path"],
            features_path=temp_features_path,
        )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT event_type, entity_id, payload_json
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (seeded_db["candidate_model_id"],),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == "PREDICTION_BLOCKED"
    assert row[1] == seeded_db["candidate_model_id"]


def test_predict_rejects_missing_artifact(seeded_db, temp_features_path):
    conn = sqlite3.connect(seeded_db["db_path"])
    conn.execute(
        "UPDATE model_versions SET artifact_path = ? WHERE model_version_id = ?",
        ("missing_model.pkl", seeded_db["active_model_id"]),
    )
    conn.commit()
    conn.close()

    with pytest.raises(ArtifactMissingError):
        predict_for_ticker(
            ticker="AAPL",
            model_version_id=seeded_db["active_model_id"],
            db_path=seeded_db["db_path"],
            features_path=temp_features_path,
        )