from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from database.db import get_conn
from database.registry import log_audit_event, utc_now


class DriftError(Exception):
    pass


class DriftEventNotFoundError(DriftError):
    pass


def compute_simple_mean_drift(
    training_mean: float,
    recent_mean: float,
) -> float:
    """
    Simple relative drift score based on mean difference.
    This is a lightweight placeholder metric for the prototype.
    """
    if training_mean == 0:
        return abs(recent_mean)
    return abs(recent_mean - training_mean) / abs(training_mean)


def create_drift_event(
    model_version_id: str,
    feature_name: str,
    drift_metric_name: str,
    drift_metric_value: float,
    threshold_value: float,
    window_start: str,
    window_end: str,
    db_path: str | Path | None = None,
) -> dict:
    drift_event_id = str(uuid4())
    created_at = utc_now()
    exceeded = drift_metric_value > threshold_value

    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO drift_events (
                drift_event_id,
                created_at,
                model_version_id,
                feature_name,
                drift_metric_name,
                drift_metric_value,
                threshold_value,
                window_start,
                window_end,
                acknowledged,
                acknowledged_at,
                decision
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                drift_event_id,
                created_at,
                model_version_id,
                feature_name,
                drift_metric_name,
                float(drift_metric_value),
                float(threshold_value),
                window_start,
                window_end,
                0,
                None,
                None,
            ),
        )

    log_audit_event(
        event_type="DRIFT_ALERT" if exceeded else "DRIFT_RECORDED",
        entity_type="model_version",
        entity_id=model_version_id,
        payload={
            "drift_event_id": drift_event_id,
            "feature_name": feature_name,
            "drift_metric_name": drift_metric_name,
            "drift_metric_value": float(drift_metric_value),
            "threshold_value": float(threshold_value),
            "window_start": window_start,
            "window_end": window_end,
            "threshold_exceeded": exceeded,
        },
        db_path=db_path,
    )

    return {
        "drift_event_id": drift_event_id,
        "model_version_id": model_version_id,
        "feature_name": feature_name,
        "drift_metric_name": drift_metric_name,
        "drift_metric_value": float(drift_metric_value),
        "threshold_value": float(threshold_value),
        "threshold_exceeded": exceeded,
        "acknowledged": False,
    }


def acknowledge_drift_event(
    drift_event_id: str,
    human_decision: str,
    acknowledged_by_role: str,
    db_path: str | Path | None = None,
) -> dict:
    """
    human_decision examples:
    - CONTINUE_MONITORING
    - TRIGGER_RETRAINING
    """
    acknowledged_at = utc_now()

    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT drift_event_id, model_version_id, acknowledged
            FROM drift_events
            WHERE drift_event_id = ?
            """,
            (drift_event_id,),
        ).fetchone()

        if not row:
            raise DriftEventNotFoundError(
                f"Drift event {drift_event_id} was not found."
            )

        conn.execute(
            """
            UPDATE drift_events
            SET acknowledged = 1,
                acknowledged_at = ?,
                decision = ?
            WHERE drift_event_id = ?
            """,
            (
                acknowledged_at,
                human_decision,
                drift_event_id,
            ),
        )

        model_version_id = row["model_version_id"]

    log_audit_event(
        event_type="DRIFT_ACKNOWLEDGED",
        entity_type="model_version",
        entity_id=model_version_id,
        payload={
            "drift_event_id": drift_event_id,
            "acknowledged_by_role": acknowledged_by_role,
            "decision": human_decision,
            "acknowledged_at": acknowledged_at,
        },
        db_path=db_path,
    )

    return {
        "drift_event_id": drift_event_id,
        "model_version_id": model_version_id,
        "acknowledged": True,
        "decision": human_decision,
        "acknowledged_by_role": acknowledged_by_role,
        "acknowledged_at": acknowledged_at,
    }