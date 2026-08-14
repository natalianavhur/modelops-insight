from __future__ import annotations

import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from database.db import get_conn


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def schema_hash(columns: Iterable[str]) -> str:
    joined = "|".join(columns)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def log_audit_event(
    event_type: str,
    entity_type: str,
    entity_id: str,
    payload: dict | None = None,
    db_path: str | Path | None = None,
) -> str:
    event_id = str(uuid4())
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_events(event_id, created_at, event_type, entity_type, entity_id, payload_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (event_id, utc_now(), event_type, entity_type, entity_id, json_dumps(payload or {})),
        )
    return event_id


def log_prediction_event(
    event_type: str,
    model_version_id: str,
    ticker: str,
    payload: dict | None = None,
    db_path: str | Path | None = None,
) -> str:
    merged_payload = {"ticker": ticker, **(payload or {})}
    return log_audit_event(
        event_type=event_type,
        entity_type="model_version",
        entity_id=model_version_id,
        payload=merged_payload,
        db_path=db_path,
    )


def register_dataset_version(
    source: str,
    tickers: list[str],
    sectors: list[str],
    start_date: str,
    end_date: str,
    row_count: int,
    date_min: str,
    date_max: str,
    file_path: str,
    columns: list[str],
    db_path: str | Path | None = None,
) -> str:
    dataset_version_id = str(uuid4())
    shash = schema_hash(columns)

    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO dataset_versions(
                dataset_version_id, created_at, source, tickers, sectors, start_date, end_date,
                row_count, date_min, date_max, file_path, schema_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_version_id,
                utc_now(),
                source,
                json_dumps(tickers),
                json_dumps(sectors),
                start_date,
                end_date,
                row_count,
                date_min,
                date_max,
                file_path,
                shash,
            ),
        )

    log_audit_event(
        "DATASET_REGISTERED",
        "dataset_version",
        dataset_version_id,
        {"row_count": row_count, "date_min": date_min, "date_max": date_max, "schema_hash": shash},
        db_path=db_path,
    )
    return dataset_version_id


def register_model_version(
    dataset_version_id: str,
    algorithm: str,
    feature_list: list[str],
    state: str,
    artifact_path: str,
    notes: str | None = None,
    db_path: str | Path | None = None,
) -> str:
    model_version_id = str(uuid4())

    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_versions(
                model_version_id, created_at, dataset_version_id, algorithm, feature_list, state, artifact_path, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_version_id,
                utc_now(),
                dataset_version_id,
                algorithm,
                json_dumps(feature_list),
                state,
                artifact_path,
                notes,
            ),
        )

    log_audit_event(
        "MODEL_REGISTERED",
        "model_version",
        model_version_id,
        {"dataset_version_id": dataset_version_id, "algorithm": algorithm, "state": state},
        db_path=db_path,
    )
    return model_version_id


def add_metric(
    model_version_id: str,
    metric_name: str,
    metric_value: float,
    details: dict | None = None,
    db_path: str | Path | None = None,
) -> str:
    evaluation_id = str(uuid4())

    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO evaluation_metrics(
                evaluation_id, model_version_id, created_at, metric_name, metric_value, details_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                evaluation_id,
                model_version_id,
                utc_now(),
                metric_name,
                float(metric_value),
                json_dumps(details or {}),
            ),
        )

    log_audit_event(
        "METRIC_RECORDED",
        "model_version",
        model_version_id,
        {"metric_name": metric_name, "metric_value": float(metric_value)},
        db_path=db_path,
    )
    return evaluation_id


def update_model_state(
    model_version_id: str,
    new_state: str,
    reason: str | None = None,
    db_path: str | Path | None = None,
) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            """
            UPDATE model_versions
            SET state = ?
            WHERE model_version_id = ?
            """,
            (new_state, model_version_id),
        )

    log_audit_event(
        "MODEL_STATE_CHANGED",
        "model_version",
        model_version_id,
        {"new_state": new_state, "reason": reason},
        db_path=db_path,
    )


def record_approval_decision(
    model_version_id: str,
    decision_type: str,
    decision: str,
    decided_by_role: str,
    reason_text: str | None = None,
    metrics_snapshot: dict | None = None,
    db_path: str | Path | None = None,
) -> str:
    decision_id = str(uuid4())

    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO approval_log(
                decision_id,
                model_version_id,
                decided_at,
                decided_by_role,
                decision_type,
                decision,
                reason_text,
                metrics_snapshot_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision_id,
                model_version_id,
                utc_now(),
                decided_by_role,
                decision_type,
                decision,
                reason_text,
                json_dumps(metrics_snapshot or {}),
            ),
        )

    log_audit_event(
        "MODEL_APPROVAL_RECORDED",
        "model_version",
        model_version_id,
        {
            "decision_id": decision_id,
            "decision_type": decision_type,
            "decision": decision,
            "decided_by_role": decided_by_role,
            "reason_text": reason_text,
        },
        db_path=db_path,
    )
    return decision_id