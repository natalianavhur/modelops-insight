from __future__ import annotations

import json
import sqlite3

from database.registry import log_audit_event, log_prediction_event


def test_log_audit_event_inserts_row(patch_test_db, seeded_db):
    event_id = log_audit_event(
        event_type="UNIT_TEST_EVENT",
        entity_type="model_version",
        entity_id=seeded_db["candidate_model_id"],
        payload={"message": "audit logging works"},
        db_path=seeded_db["db_path"],
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT event_id, event_type, entity_type, entity_id, payload_json
        FROM audit_events
        WHERE event_id = ?
        """,
        (event_id,),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == event_id
    assert row[1] == "UNIT_TEST_EVENT"
    assert row[2] == "model_version"
    assert row[3] == seeded_db["candidate_model_id"]
    payload = json.loads(row[4])
    assert payload["message"] == "audit logging works"


def test_log_prediction_event_inserts_ticker_in_payload(patch_test_db, seeded_db):
    event_id = log_prediction_event(
        event_type="PREDICTION_SUCCEEDED",
        model_version_id=seeded_db["active_model_id"],
        ticker="AAPL",
        payload={"prediction": 1, "probability": 0.88},
        db_path=seeded_db["db_path"],
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT event_id, event_type, entity_id, payload_json
        FROM audit_events
        WHERE event_id = ?
        """,
        (event_id,),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == event_id
    assert row[1] == "PREDICTION_SUCCEEDED"
    assert row[2] == seeded_db["active_model_id"]

    payload = json.loads(row[3])
    assert payload["ticker"] == "AAPL"
    assert payload["prediction"] == 1
    assert payload["probability"] == 0.88


def test_audit_events_can_be_filtered_by_event_type(patch_test_db, seeded_db):
    log_audit_event(
        event_type="FILTER_TEST_A",
        entity_type="model_version",
        entity_id=seeded_db["candidate_model_id"],
        payload={"x": 1},
        db_path=seeded_db["db_path"],
    )
    log_audit_event(
        event_type="FILTER_TEST_B",
        entity_type="model_version",
        entity_id=seeded_db["candidate_model_id"],
        payload={"x": 2},
        db_path=seeded_db["db_path"],
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    rows = conn.execute(
        """
        SELECT event_type
        FROM audit_events
        WHERE event_type = ?
        """,
        ("FILTER_TEST_A",),
    ).fetchall()
    conn.close()

    assert len(rows) == 1
    assert rows[0][0] == "FILTER_TEST_A"


def test_audit_payload_is_valid_json(patch_test_db, seeded_db):
    event_id = log_audit_event(
        event_type="JSON_PAYLOAD_TEST",
        entity_type="model_version",
        entity_id=seeded_db["active_model_id"],
        payload={"nested": {"status": "ok"}, "count": 3},
        db_path=seeded_db["db_path"],
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT payload_json
        FROM audit_events
        WHERE event_id = ?
        """,
        (event_id,),
    ).fetchone()
    conn.close()

    assert row is not None
    payload = json.loads(row[0])
    assert payload["nested"]["status"] == "ok"
    assert payload["count"] == 3