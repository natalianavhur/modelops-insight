from __future__ import annotations

import sqlite3

import pytest

from monitoring.drift_service import (
    compute_simple_mean_drift,
    create_drift_event,
    acknowledge_drift_event,
    DriftEventNotFoundError,
)


def test_compute_simple_mean_drift():
    drift = compute_simple_mean_drift(training_mean=100.0, recent_mean=120.0)
    assert drift == 0.2


def test_create_drift_event_records_alert_when_threshold_exceeded(seeded_db, patch_test_db):
    result = create_drift_event(
        model_version_id=seeded_db["active_model_id"],
        feature_name="return",
        drift_metric_name="mean_relative_shift",
        drift_metric_value=0.25,
        threshold_value=0.10,
        window_start="2026-03-01",
        window_end="2026-03-07",
        db_path=seeded_db["db_path"],
    )

    assert result["model_version_id"] == seeded_db["active_model_id"]
    assert result["threshold_exceeded"] is True
    assert result["acknowledged"] is False

    conn = sqlite3.connect(seeded_db["db_path"])
    drift_row = conn.execute(
        """
        SELECT feature_name, drift_metric_name, drift_metric_value, threshold_value, acknowledged
        FROM drift_events
        WHERE drift_event_id = ?
        """,
        (result["drift_event_id"],),
    ).fetchone()

    audit_row = conn.execute(
        """
        SELECT event_type
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (seeded_db["active_model_id"],),
    ).fetchone()
    conn.close()

    assert drift_row is not None
    assert drift_row[0] == "return"
    assert drift_row[1] == "mean_relative_shift"
    assert drift_row[2] == 0.25
    assert drift_row[3] == 0.10
    assert drift_row[4] == 0

    assert audit_row is not None
    assert audit_row[0] == "DRIFT_ALERT"


def test_create_drift_event_records_non_alert_when_under_threshold(seeded_db, patch_test_db):
    result = create_drift_event(
        model_version_id=seeded_db["active_model_id"],
        feature_name="ma_5",
        drift_metric_name="mean_relative_shift",
        drift_metric_value=0.03,
        threshold_value=0.10,
        window_start="2026-03-01",
        window_end="2026-03-07",
        db_path=seeded_db["db_path"],
    )

    assert result["threshold_exceeded"] is False

    conn = sqlite3.connect(seeded_db["db_path"])
    audit_row = conn.execute(
        """
        SELECT event_type
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (seeded_db["active_model_id"],),
    ).fetchone()
    conn.close()

    assert audit_row is not None
    assert audit_row[0] == "DRIFT_RECORDED"


def test_acknowledge_drift_event_updates_record_and_logs(seeded_db, patch_test_db):
    created = create_drift_event(
        model_version_id=seeded_db["active_model_id"],
        feature_name="Volume",
        drift_metric_name="mean_relative_shift",
        drift_metric_value=0.30,
        threshold_value=0.10,
        window_start="2026-03-01",
        window_end="2026-03-07",
        db_path=seeded_db["db_path"],
    )

    result = acknowledge_drift_event(
        drift_event_id=created["drift_event_id"],
        human_decision="CONTINUE_MONITORING",
        acknowledged_by_role="Chief QA",
        db_path=seeded_db["db_path"],
    )

    assert result["acknowledged"] is True
    assert result["decision"] == "CONTINUE_MONITORING"

    conn = sqlite3.connect(seeded_db["db_path"])
    drift_row = conn.execute(
        """
        SELECT acknowledged, acknowledged_at, decision
        FROM drift_events
        WHERE drift_event_id = ?
        """,
        (created["drift_event_id"],),
    ).fetchone()

    audit_row = conn.execute(
        """
        SELECT event_type
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (seeded_db["active_model_id"],),
    ).fetchone()
    conn.close()

    assert drift_row is not None
    assert drift_row[0] == 1
    assert drift_row[1] is not None
    assert drift_row[2] == "CONTINUE_MONITORING"

    assert audit_row is not None
    assert audit_row[0] == "DRIFT_ACKNOWLEDGED"


def test_acknowledge_drift_event_fails_for_missing_event(seeded_db, patch_test_db):
    with pytest.raises(DriftEventNotFoundError):
        acknowledge_drift_event(
            drift_event_id="missing_drift_event",
            human_decision="TRIGGER_RETRAINING",
            acknowledged_by_role="Chief QA",
            db_path=seeded_db["db_path"],
        )