from __future__ import annotations

import json
import sqlite3

import pytest

from lifecycle.comparison_service import (
    compare_candidate_to_active,
    ensure_candidate_beats_active,
    CandidateNotApprovedError,
    ActiveModelNotFoundError,
    MissingComparisonMetricError,
    ComparisonError,
)


@pytest.fixture
def comparison_ready_db(seeded_db, patch_test_db):
    conn = sqlite3.connect(seeded_db["db_path"])

    feature_list = json.dumps(["return", "ma_5", "ma_10", "Volume"])

    # Add an APPROVED candidate model
    conn.execute(
        """
        INSERT INTO model_versions (
            model_version_id, created_at, dataset_version_id, algorithm,
            feature_list, state, artifact_path, notes
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "model_approved_candidate_001",
            "2026-03-13T04:00:00Z",
            seeded_db["dataset_version_id"],
            "RandomForest",
            feature_list,
            "APPROVED",
            "models/model_approved_candidate_001.pkl",
            "approved candidate model",
        ),
    )

    # ACTIVE model metric
    conn.execute(
        """
        INSERT INTO evaluation_metrics (
            evaluation_id, model_version_id, created_at, metric_name, metric_value, details_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("eval_active_acc", seeded_db["active_model_id"], "2026-03-13T04:10:00Z", "accuracy", 0.72, "{}"),
    )

    # Candidate metric (better)
    conn.execute(
        """
        INSERT INTO evaluation_metrics (
            evaluation_id, model_version_id, created_at, metric_name, metric_value, details_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("eval_candidate_acc", "model_approved_candidate_001", "2026-03-13T04:11:00Z", "accuracy", 0.81, "{}"),
    )

    conn.commit()
    conn.close()

    return {
        **seeded_db,
        "approved_candidate_model_id": "model_approved_candidate_001",
    }


@pytest.fixture
def comparison_blocked_db(seeded_db, patch_test_db):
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
            "model_approved_candidate_002",
            "2026-03-13T04:20:00Z",
            seeded_db["dataset_version_id"],
            "GradientBoosting",
            feature_list,
            "APPROVED",
            "models/model_approved_candidate_002.pkl",
            "weaker approved candidate model",
        ),
    )

    conn.execute(
        """
        INSERT INTO evaluation_metrics (
            evaluation_id, model_version_id, created_at, metric_name, metric_value, details_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("eval_active_acc_2", seeded_db["active_model_id"], "2026-03-13T04:21:00Z", "accuracy", 0.76, "{}"),
    )

    conn.execute(
        """
        INSERT INTO evaluation_metrics (
            evaluation_id, model_version_id, created_at, metric_name, metric_value, details_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("eval_candidate_acc_2", "model_approved_candidate_002", "2026-03-13T04:22:00Z", "accuracy", 0.71, "{}"),
    )

    conn.commit()
    conn.close()

    return {
        **seeded_db,
        "approved_candidate_model_id": "model_approved_candidate_002",
    }


def test_compare_candidate_to_active_succeeds(comparison_ready_db):
    result = compare_candidate_to_active(
        candidate_model_version_id=comparison_ready_db["approved_candidate_model_id"],
        metric_name="accuracy",
        db_path=comparison_ready_db["db_path"],
    )

    assert result["candidate_model_version_id"] == comparison_ready_db["approved_candidate_model_id"]
    assert result["active_model_version_id"] == comparison_ready_db["active_model_id"]
    assert result["metric_name"] == "accuracy"
    assert result["candidate_metric"] == 0.81
    assert result["active_metric"] == 0.72
    assert result["candidate_better"] is True


def test_ensure_candidate_beats_active_succeeds(comparison_ready_db):
    result = ensure_candidate_beats_active(
        candidate_model_version_id=comparison_ready_db["approved_candidate_model_id"],
        metric_name="accuracy",
        db_path=comparison_ready_db["db_path"],
    )

    assert result["candidate_better"] is True
    assert result["difference"] > 0


def test_ensure_candidate_beats_active_fails_when_candidate_is_weaker(comparison_blocked_db):
    with pytest.raises(ComparisonError):
        ensure_candidate_beats_active(
            candidate_model_version_id=comparison_blocked_db["approved_candidate_model_id"],
            metric_name="accuracy",
            db_path=comparison_blocked_db["db_path"],
        )

    conn = sqlite3.connect(comparison_blocked_db["db_path"])
    row = conn.execute(
        """
        SELECT event_type
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (comparison_blocked_db["approved_candidate_model_id"],),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == "MODEL_ACTIVATION_BLOCKED"


def test_compare_fails_if_candidate_not_approved(seeded_db, patch_test_db):
    with pytest.raises(CandidateNotApprovedError):
        compare_candidate_to_active(
            candidate_model_version_id=seeded_db["candidate_model_id"],
            metric_name="accuracy",
            db_path=seeded_db["db_path"],
        )


def test_compare_fails_if_no_active_model(comparison_ready_db):
    conn = sqlite3.connect(comparison_ready_db["db_path"])
    conn.execute(
        "UPDATE model_versions SET state = ? WHERE model_version_id = ?",
        ("RETIRED", comparison_ready_db["active_model_id"]),
    )
    conn.commit()
    conn.close()

    with pytest.raises(ActiveModelNotFoundError):
        compare_candidate_to_active(
            candidate_model_version_id=comparison_ready_db["approved_candidate_model_id"],
            metric_name="accuracy",
            db_path=comparison_ready_db["db_path"],
        )


def test_compare_fails_if_metric_missing(comparison_ready_db):
    conn = sqlite3.connect(comparison_ready_db["db_path"])
    conn.execute(
        """
        DELETE FROM evaluation_metrics
        WHERE model_version_id = ? AND metric_name = ?
        """,
        (comparison_ready_db["approved_candidate_model_id"], "accuracy"),
    )
    conn.commit()
    conn.close()

    with pytest.raises(MissingComparisonMetricError):
        compare_candidate_to_active(
            candidate_model_version_id=comparison_ready_db["approved_candidate_model_id"],
            metric_name="accuracy",
            db_path=comparison_ready_db["db_path"],
        )