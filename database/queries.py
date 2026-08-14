from __future__ import annotations

from pathlib import Path
from typing import Any

from database.db import get_conn


def get_latest_dataset_version_id(db_path: str | Path | None = None) -> str:
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT dataset_version_id
            FROM dataset_versions
            ORDER BY created_at DESC
            LIMIT 1
            """
        ).fetchone()

    if row is None:
        raise RuntimeError("No dataset_versions found. Run validation first.")

    return row["dataset_version_id"]


def get_model_version(model_version_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                model_version_id,
                dataset_version_id,
                algorithm,
                feature_list,
                state,
                artifact_path,
                notes,
                created_at
            FROM model_versions
            WHERE model_version_id = ?
            """,
            (model_version_id,),
        ).fetchone()

    return dict(row) if row else None


def get_model_state(model_version_id: str, db_path: str | Path | None = None) -> str | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT state
            FROM model_versions
            WHERE model_version_id = ?
            """,
            (model_version_id,),
        ).fetchone()

    return row["state"] if row else None


def get_model_artifact_path(model_version_id: str, db_path: str | Path | None = None) -> str | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT artifact_path
            FROM model_versions
            WHERE model_version_id = ?
            """,
            (model_version_id,),
        ).fetchone()

    return row["artifact_path"] if row else None


def get_model_dataset_version_id(model_version_id: str, db_path: str | Path | None = None) -> str | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT dataset_version_id
            FROM model_versions
            WHERE model_version_id = ?
            """,
            (model_version_id,),
        ).fetchone()

    return row["dataset_version_id"] if row else None


def get_model_metric(
    model_version_id: str,
    metric_name: str,
    db_path: str | Path | None = None,
) -> float | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT metric_value
            FROM evaluation_metrics
            WHERE model_version_id = ? AND metric_name = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (model_version_id, metric_name),
        ).fetchone()

    return float(row["metric_value"]) if row else None


def get_model_metrics(
    model_version_id: str,
    db_path: str | Path | None = None,
) -> dict[str, float]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT metric_name, metric_value
            FROM evaluation_metrics
            WHERE model_version_id = ?
            ORDER BY created_at ASC
            """,
            (model_version_id,),
        ).fetchall()

    metrics: dict[str, float] = {}
    for row in rows:
        metrics[row["metric_name"]] = float(row["metric_value"])
    return metrics


def get_active_model_version(db_path: str | Path | None = None) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                model_version_id,
                dataset_version_id,
                algorithm,
                feature_list,
                state,
                artifact_path,
                notes,
                created_at
            FROM model_versions
            WHERE state = 'ACTIVE'
            ORDER BY created_at DESC
            LIMIT 1
            """
        ).fetchone()

    return dict(row) if row else None


def list_models_by_state(
    state: str,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                model_version_id,
                dataset_version_id,
                algorithm,
                feature_list,
                state,
                artifact_path,
                notes,
                created_at
            FROM model_versions
            WHERE state = ?
            ORDER BY created_at DESC
            """,
            (state,),
        ).fetchall()

    return [dict(row) for row in rows]