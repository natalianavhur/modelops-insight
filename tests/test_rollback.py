from __future__ import annotations

import json
import sqlite3

import pytest

from lifecycle.rollback_service import (
    rollback_to_model,
    RollbackTargetNotApprovedError,
    NoActiveModelError,
)


@pytest.fixture
def rollback_ready_db(seeded_db, patch_test_db):
    conn = sqlite3.connect(seeded_db["db_path"])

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
            "model_previous_approved_001",
            "2026-03-13T03:00:00Z",
            seeded_db["dataset_version_id"],
            "GradientBoosting",
            feature_list,
            "APPROVED",
            "models/model_previous_approved_001.pkl",
            "previous approved model for rollback",
        ),
    )

    conn.commit()
    conn.close()

    return {
        **seeded_db,
        "rollback_target_model_id": "model_previous_approved_001",
    }


def test_rollback_succeeds_and_switches_active_model(rollback_ready_db):
    result = rollback_to_model(
        target_model_version_id=rollback_ready_db["rollback_target_model_id"],
        rolled_back_by_role="Chief QA",
        reason_text="New active model underperformed",
        db_path=rollback_ready_db["db_path"],
    )

    assert result["target_model_version_id"] == rollback_ready_db["rollback_target_model_id"]
    assert result["new_state"] == "ACTIVE"
    assert result["previous_active_model_id"] == rollback_ready_db["active_model_id"]

    conn = sqlite3.connect(rollback_ready_db["db_path"])

    target_row = conn.execute(
        "SELECT state FROM model_versions WHERE model_version_id = ?",
        (rollback_ready_db["rollback_target_model_id"],),
    ).fetchone()

    previous_active_row = conn.execute(
        "SELECT state FROM model_versions WHERE model_version_id = ?",
        (rollback_ready_db["active_model_id"],),
    ).fetchone()

    audit_row = conn.execute(
        """
        SELECT event_type
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (rollback_ready_db["rollback_target_model_id"],),
    ).fetchone()

    conn.close()

    assert target_row is not None
    assert target_row[0] == "ACTIVE"

    assert previous_active_row is not None
    assert previous_active_row[0] == "RETIRED"

    assert audit_row is not None
    assert audit_row[0] == "MODEL_ROLLBACK_EXECUTED"


def test_rollback_fails_if_target_not_approved(seeded_db, patch_test_db):
    with pytest.raises(RollbackTargetNotApprovedError):
        rollback_to_model(
            target_model_version_id=seeded_db["candidate_model_id"],
            rolled_back_by_role="Chief QA",
            reason_text="Should fail",
            db_path=seeded_db["db_path"],
        )


def test_rollback_fails_if_no_active_model(rollback_ready_db):
    conn = sqlite3.connect(rollback_ready_db["db_path"])
    conn.execute(
        "UPDATE model_versions SET state = ? WHERE model_version_id = ?",
        ("RETIRED", rollback_ready_db["active_model_id"]),
    )
    conn.commit()
    conn.close()

    with pytest.raises(NoActiveModelError):
        rollback_to_model(
            target_model_version_id=rollback_ready_db["rollback_target_model_id"],
            rolled_back_by_role="Chief QA",
            reason_text="No active model exists",
            db_path=rollback_ready_db["db_path"],
        )


def test_rollback_keeps_only_one_active_model(rollback_ready_db):
    rollback_to_model(
        target_model_version_id=rollback_ready_db["rollback_target_model_id"],
        rolled_back_by_role="Chief QA",
        reason_text="Rollback executed",
        db_path=rollback_ready_db["db_path"],
    )

    conn = sqlite3.connect(rollback_ready_db["db_path"])
    rows = conn.execute(
        """
        SELECT model_version_id
        FROM model_versions
        WHERE state = 'ACTIVE'
        """
    ).fetchall()
    conn.close()

    assert len(rows) == 1
    assert rows[0][0] == rollback_ready_db["rollback_target_model_id"]