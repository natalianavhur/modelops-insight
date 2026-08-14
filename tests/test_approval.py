from __future__ import annotations

import sqlite3
import pytest

from lifecycle.approval_service import (
    approve_model,
    get_threshold_status,
    ModelNotCandidateError,
    ThresholdNotMetError,
)


@pytest.fixture
def approval_ready_db(seeded_db, patch_test_db):
    conn = sqlite3.connect(seeded_db["db_path"])

    conn.execute(
        """
        INSERT INTO evaluation_metrics (
            evaluation_id, model_version_id, created_at, metric_name, metric_value, details_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("eval_acc_pass", seeded_db["candidate_model_id"], "2026-03-13T01:00:00Z", "accuracy", 0.82, "{}"),
    )
    conn.execute(
        """
        INSERT INTO evaluation_metrics (
            evaluation_id, model_version_id, created_at, metric_name, metric_value, details_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("eval_f1_pass", seeded_db["candidate_model_id"], "2026-03-13T01:00:01Z", "f1_score", 0.79, "{}"),
    )

    conn.commit()
    conn.close()
    return seeded_db


@pytest.fixture
def approval_blocked_db(seeded_db, patch_test_db):
    conn = sqlite3.connect(seeded_db["db_path"])

    conn.execute(
        """
        INSERT INTO evaluation_metrics (
            evaluation_id, model_version_id, created_at, metric_name, metric_value, details_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("eval_acc_fail", seeded_db["candidate_model_id"], "2026-03-13T01:10:00Z", "accuracy", 0.55, "{}"),
    )
    conn.execute(
        """
        INSERT INTO evaluation_metrics (
            evaluation_id, model_version_id, created_at, metric_name, metric_value, details_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("eval_f1_fail", seeded_db["candidate_model_id"], "2026-03-13T01:10:01Z", "f1_score", 0.52, "{}"),
    )

    conn.commit()
    conn.close()
    return seeded_db


def test_get_threshold_status_passes(approval_ready_db):
    status = get_threshold_status(
        model_version_id=approval_ready_db["candidate_model_id"],
        db_path=approval_ready_db["db_path"],
    )

    assert status["passed"] is True
    assert status["accuracy"] == 0.82
    assert status["f1_score"] == 0.79


def test_approve_model_succeeds_and_updates_state(approval_ready_db):
    result = approve_model(
        model_version_id=approval_ready_db["candidate_model_id"],
        approver_role="Chief QA",
        reason_text="Thresholds met",
        db_path=approval_ready_db["db_path"],
    )

    assert result["new_state"] == "APPROVED"
    assert result["model_version_id"] == approval_ready_db["candidate_model_id"]

    conn = sqlite3.connect(approval_ready_db["db_path"])

    state_row = conn.execute(
        "SELECT state FROM model_versions WHERE model_version_id = ?",
        (approval_ready_db["candidate_model_id"],),
    ).fetchone()

    approval_row = conn.execute(
        """
        SELECT decision_type, decision, decided_by_role, reason_text, metrics_snapshot_json
        FROM approval_log
        WHERE model_version_id = ?
        ORDER BY decided_at DESC
        LIMIT 1
        """,
        (approval_ready_db["candidate_model_id"],),
    ).fetchone()

    conn.close()

    assert state_row is not None
    assert state_row[0] == "APPROVED"

    assert approval_row is not None
    assert approval_row[0] == "HUMAN_REVIEW"
    assert approval_row[1] == "APPROVED"
    assert approval_row[2] == "Chief QA"
    assert approval_row[3] == "Thresholds met"
    assert approval_row[4] is not None


def test_approve_model_fails_when_thresholds_not_met(approval_blocked_db):
    with pytest.raises(ThresholdNotMetError):
        approve_model(
            model_version_id=approval_blocked_db["candidate_model_id"],
            approver_role="Chief QA",
            reason_text="Should fail",
            db_path=approval_blocked_db["db_path"],
        )

    conn = sqlite3.connect(approval_blocked_db["db_path"])

    state_row = conn.execute(
        "SELECT state FROM model_versions WHERE model_version_id = ?",
        (approval_blocked_db["candidate_model_id"],),
    ).fetchone()

    approval_row = conn.execute(
        """
        SELECT decision
        FROM approval_log
        WHERE model_version_id = ?
        """,
        (approval_blocked_db["candidate_model_id"],),
    ).fetchone()

    audit_row = conn.execute(
        """
        SELECT event_type
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (approval_blocked_db["candidate_model_id"],),
    ).fetchone()

    conn.close()

    assert state_row is not None
    assert state_row[0] == "CANDIDATE"
    assert approval_row is None
    assert audit_row is not None
    assert audit_row[0] == "MODEL_APPROVAL_BLOCKED"


def test_approve_model_fails_if_not_candidate(approval_ready_db):
    conn = sqlite3.connect(approval_ready_db["db_path"])
    conn.execute(
        "UPDATE model_versions SET state = ? WHERE model_version_id = ?",
        ("ACTIVE", approval_ready_db["candidate_model_id"]),
    )
    conn.commit()
    conn.close()

    with pytest.raises(ModelNotCandidateError):
        approve_model(
            model_version_id=approval_ready_db["candidate_model_id"],
            approver_role="Chief QA",
            reason_text="Wrong state",
            db_path=approval_ready_db["db_path"],
        )