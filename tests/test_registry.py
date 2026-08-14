from __future__ import annotations

import json
import sqlite3

from database.queries import get_model_state
from database.registry import (
    register_dataset_version,
    register_model_version,
    add_metric,
    update_model_state,
    record_approval_decision,
)


def test_register_dataset_version_inserts_row(patch_test_db, seeded_db):
    dataset_version_id = register_dataset_version(
        source="Yahoo Finance (yfinance)",
        tickers=["AAPL", "MSFT"],
        sectors=["Technology"],
        start_date="2024-01-01",
        end_date="2024-01-31",
        row_count=100,
        date_min="2024-01-01",
        date_max="2024-01-31",
        file_path="data/processed/stocks_combined.csv",
        columns=["Date", "Open", "High", "Low", "Close", "Volume", "ticker", "sector"],
        db_path=seeded_db["db_path"],
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT source, row_count, file_path
        FROM dataset_versions
        WHERE dataset_version_id = ?
        """,
        (dataset_version_id,),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == "Yahoo Finance (yfinance)"
    assert row[1] == 100
    assert row[2] == "data/processed/stocks_combined.csv"


def test_register_model_version_inserts_row(patch_test_db, seeded_db):
    model_version_id = register_model_version(
        dataset_version_id=seeded_db["dataset_version_id"],
        algorithm="LogisticRegression",
        feature_list=["return", "ma_5", "ma_10", "Volume"],
        state="CANDIDATE",
        artifact_path="models/test_model.pkl",
        notes="registry unit test",
        db_path=seeded_db["db_path"],
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT dataset_version_id, algorithm, state, artifact_path, notes
        FROM model_versions
        WHERE model_version_id = ?
        """,
        (model_version_id,),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == seeded_db["dataset_version_id"]
    assert row[1] == "LogisticRegression"
    assert row[2] == "CANDIDATE"
    assert row[3] == "models/test_model.pkl"
    assert row[4] == "registry unit test"


def test_add_metric_inserts_metric_row(patch_test_db, seeded_db):
    evaluation_id = add_metric(
        model_version_id=seeded_db["candidate_model_id"],
        metric_name="accuracy",
        metric_value=0.81,
        details={"split": "chronological_80_20"},
        db_path=seeded_db["db_path"],
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT evaluation_id, metric_name, metric_value, details_json
        FROM evaluation_metrics
        WHERE evaluation_id = ?
        """,
        (evaluation_id,),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == evaluation_id
    assert row[1] == "accuracy"
    assert row[2] == 0.81
    assert json.loads(row[3])["split"] == "chronological_80_20"


def test_update_model_state_changes_state(patch_test_db, seeded_db):
    update_model_state(
        model_version_id=seeded_db["candidate_model_id"],
        new_state="APPROVED",
        reason="registry state update test",
        db_path=seeded_db["db_path"],
    )

    state = get_model_state(
        model_version_id=seeded_db["candidate_model_id"],
        db_path=seeded_db["db_path"],
    )
    assert state == "APPROVED"


def test_record_approval_decision_inserts_approval_row(patch_test_db, seeded_db):
    decision_id = record_approval_decision(
        model_version_id=seeded_db["candidate_model_id"],
        decision_type="HUMAN_REVIEW",
        decision="APPROVED",
        decided_by_role="Chief QA",
        reason_text="Thresholds met",
        metrics_snapshot={"accuracy": 0.82, "f1_score": 0.79},
        db_path=seeded_db["db_path"],
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT decision_id, decision_type, decision, decided_by_role, reason_text, metrics_snapshot_json
        FROM approval_log
        WHERE decision_id = ?
        """,
        (decision_id,),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == decision_id
    assert row[1] == "HUMAN_REVIEW"
    assert row[2] == "APPROVED"
    assert row[3] == "Chief QA"
    assert row[4] == "Thresholds met"
    snapshot = json.loads(row[5])
    assert snapshot["accuracy"] == 0.82
    assert snapshot["f1_score"] == 0.79