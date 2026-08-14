from __future__ import annotations

import json
import sqlite3

import pytest

from lifecycle.activation_service import activate_model, ModelNotApprovedError


@pytest.fixture
def activation_ready_db(seeded_db, patch_test_db):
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
            "model_approved_001",
            "2026-03-13T02:00:00Z",
            seeded_db["dataset_version_id"],
            "RandomForest",
            feature_list,
            "APPROVED",
            "models/model_approved_001.pkl",
            "approved test model",
        ),
    )

    conn.commit()
    conn.close()

    return {
        **seeded_db,
        "approved_model_id": "model_approved_001",
    }


def test_activate_model_succeeds_for_approved_model(activation_ready_db):
    result = activate_model(
        model_version_id=activation_ready_db["approved_model_id"],
        activated_by_role="Chief QA",
        reason_text="Candidate outperformed current model",
        db_path=activation_ready_db["db_path"],
    )

    assert result["model_version_id"] == activation_ready_db["approved_model_id"]
    assert result["new_state"] == "ACTIVE"
    assert result["activated_by_role"] == "Chief QA"

    conn = sqlite3.connect(activation_ready_db["db_path"])

    new_state_row = conn.execute(
        "SELECT state FROM model_versions WHERE model_version_id = ?",
        (activation_ready_db["approved_model_id"],),
    ).fetchone()

    old_state_row = conn.execute(
        "SELECT state FROM model_versions WHERE model_version_id = ?",
        (activation_ready_db["active_model_id"],),
    ).fetchone()

    audit_row = conn.execute(
        """
        SELECT event_type
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (activation_ready_db["approved_model_id"],),
    ).fetchone()

    conn.close()

    assert new_state_row is not None
    assert new_state_row[0] == "ACTIVE"

    assert old_state_row is not None
    assert old_state_row[0] == "RETIRED"

    assert audit_row is not None
    assert audit_row[0] == "MODEL_ACTIVATED"


def test_activate_model_fails_if_not_approved(seeded_db, patch_test_db):
    with pytest.raises(ModelNotApprovedError):
        activate_model(
            model_version_id=seeded_db["candidate_model_id"],
            activated_by_role="Chief QA",
            reason_text="Should fail",
            db_path=seeded_db["db_path"],
        )


def test_activate_model_keeps_only_one_active_model(activation_ready_db):
    activate_model(
        model_version_id=activation_ready_db["approved_model_id"],
        activated_by_role="Chief QA",
        reason_text="Promote approved model",
        db_path=activation_ready_db["db_path"],
    )

    conn = sqlite3.connect(activation_ready_db["db_path"])
    rows = conn.execute(
        """
        SELECT model_version_id
        FROM model_versions
        WHERE state = 'ACTIVE'
        """
    ).fetchall()
    conn.close()

    assert len(rows) == 1
    assert rows[0][0] == activation_ready_db["approved_model_id"]


def test_activate_model_returns_previous_active_model_id(activation_ready_db):
    result = activate_model(
        model_version_id=activation_ready_db["approved_model_id"],
        activated_by_role="Chief QA",
        reason_text="Promote approved model",
        db_path=activation_ready_db["db_path"],
    )

    assert result["previous_active_model_id"] == activation_ready_db["active_model_id"]