from __future__ import annotations

import json
import sqlite3

import pytest

from lifecycle.approval_service import approve_model, ModelNotCandidateError
from lifecycle.activation_service import activate_model, ModelNotApprovedError
from lifecycle.rollback_service import rollback_to_model, RollbackTargetNotApprovedError
from database.queries import get_model_state


@pytest.fixture
def lifecycle_ready_db(seeded_db, patch_test_db):
    conn = sqlite3.connect(seeded_db["db_path"])

    feature_list = json.dumps(["return", "ma_5", "ma_10", "Volume"])

    # DRAFT model
    conn.execute(
        """
        INSERT INTO model_versions (
            model_version_id, created_at, dataset_version_id, algorithm,
            feature_list, state, artifact_path, notes
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "model_draft_001",
            "2026-03-14T00:00:00Z",
            seeded_db["dataset_version_id"],
            "LogisticRegression",
            feature_list,
            "DRAFT",
            "models/model_draft_001.pkl",
            "draft lifecycle model",
        ),
    )

    # APPROVED model for activation/rollback tests
    conn.execute(
        """
        INSERT INTO model_versions (
            model_version_id, created_at, dataset_version_id, algorithm,
            feature_list, state, artifact_path, notes
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "model_approved_lifecycle_001",
            "2026-03-14T00:01:00Z",
            seeded_db["dataset_version_id"],
            "RandomForest",
            feature_list,
            "APPROVED",
            "models/model_approved_lifecycle_001.pkl",
            "approved lifecycle model",
        ),
    )

    # Metrics so candidate can be approved
    conn.execute(
        """
        INSERT INTO evaluation_metrics (
            evaluation_id, model_version_id, created_at, metric_name, metric_value, details_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("lc_acc_001", seeded_db["candidate_model_id"], "2026-03-14T00:02:00Z", "accuracy", 0.84, "{}"),
    )
    conn.execute(
        """
        INSERT INTO evaluation_metrics (
            evaluation_id, model_version_id, created_at, metric_name, metric_value, details_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("lc_f1_001", seeded_db["candidate_model_id"], "2026-03-14T00:02:01Z", "f1_score", 0.81, "{}"),
    )

    conn.commit()
    conn.close()

    return {
        **seeded_db,
        "draft_model_id": "model_draft_001",
        "approved_model_id": "model_approved_lifecycle_001",
    }


def test_candidate_can_transition_to_approved_through_approval_service(lifecycle_ready_db):
    result = approve_model(
        model_version_id=lifecycle_ready_db["candidate_model_id"],
        approver_role="Chief QA",
        reason_text="Lifecycle transition test",
        db_path=lifecycle_ready_db["db_path"],
    )

    assert result["new_state"] == "APPROVED"

    state = get_model_state(
        lifecycle_ready_db["candidate_model_id"],
        db_path=lifecycle_ready_db["db_path"],
    )
    assert state == "APPROVED"


def test_approved_can_transition_to_active_through_activation_service(lifecycle_ready_db):
    result = activate_model(
        model_version_id=lifecycle_ready_db["approved_model_id"],
        activated_by_role="Chief QA",
        reason_text="Lifecycle activation test",
        db_path=lifecycle_ready_db["db_path"],
    )

    assert result["new_state"] == "ACTIVE"

    state = get_model_state(
        lifecycle_ready_db["approved_model_id"],
        db_path=lifecycle_ready_db["db_path"],
    )
    assert state == "ACTIVE"


def test_draft_cannot_transition_directly_to_active(lifecycle_ready_db):
    with pytest.raises(ModelNotApprovedError):
        activate_model(
            model_version_id=lifecycle_ready_db["draft_model_id"],
            activated_by_role="Chief QA",
            reason_text="Invalid transition",
            db_path=lifecycle_ready_db["db_path"],
        )


def test_active_cannot_be_approved_again(lifecycle_ready_db):
    with pytest.raises(ModelNotCandidateError):
        approve_model(
            model_version_id=lifecycle_ready_db["active_model_id"],
            approver_role="Chief QA",
            reason_text="Invalid approval transition",
            db_path=lifecycle_ready_db["db_path"],
        )


def test_candidate_cannot_be_used_as_rollback_target(lifecycle_ready_db):
    with pytest.raises(RollbackTargetNotApprovedError):
        rollback_to_model(
            target_model_version_id=lifecycle_ready_db["candidate_model_id"],
            rolled_back_by_role="Chief QA",
            reason_text="Invalid rollback target",
            db_path=lifecycle_ready_db["db_path"],
        )