from __future__ import annotations

from pathlib import Path

from database.queries import (
    get_active_model_version,
    get_model_metric,
    get_model_state,
)
from database.registry import log_audit_event


PRIMARY_METRIC = "accuracy"


class ComparisonError(Exception):
    pass


class CandidateNotApprovedError(ComparisonError):
    pass


class ActiveModelNotFoundError(ComparisonError):
    pass


class MissingComparisonMetricError(ComparisonError):
    pass


def compare_candidate_to_active(
    candidate_model_version_id: str,
    metric_name: str = PRIMARY_METRIC,
    db_path: str | Path | None = None,
) -> dict:
    candidate_state = get_model_state(candidate_model_version_id, db_path=db_path)
    if candidate_state != "APPROVED":
        raise CandidateNotApprovedError(
            f"Candidate model {candidate_model_version_id} must be in APPROVED state for comparison."
        )

    active_model = get_active_model_version(db_path=db_path)
    if not active_model:
        raise ActiveModelNotFoundError("No ACTIVE model exists for comparison.")

    active_model_version_id = active_model["model_version_id"]

    candidate_metric = get_model_metric(
        candidate_model_version_id,
        metric_name,
        db_path=db_path,
    )
    active_metric = get_model_metric(
        active_model_version_id,
        metric_name,
        db_path=db_path,
    )

    if candidate_metric is None:
        raise MissingComparisonMetricError(
            f"Candidate model {candidate_model_version_id} is missing metric '{metric_name}'."
        )
    if active_metric is None:
        raise MissingComparisonMetricError(
            f"Active model {active_model_version_id} is missing metric '{metric_name}'."
        )

    candidate_better = candidate_metric > active_metric

    result = {
        "candidate_model_version_id": candidate_model_version_id,
        "active_model_version_id": active_model_version_id,
        "metric_name": metric_name,
        "candidate_metric": float(candidate_metric),
        "active_metric": float(active_metric),
        "candidate_better": candidate_better,
        "difference": float(candidate_metric - active_metric),
    }

    log_audit_event(
        event_type="MODEL_COMPARISON_COMPLETED",
        entity_type="model_version",
        entity_id=candidate_model_version_id,
        payload=result,
        db_path=db_path,
    )

    return result


def ensure_candidate_beats_active(
    candidate_model_version_id: str,
    metric_name: str = PRIMARY_METRIC,
    db_path: str | Path | None = None,
) -> dict:
    result = compare_candidate_to_active(
        candidate_model_version_id=candidate_model_version_id,
        metric_name=metric_name,
        db_path=db_path,
    )

    if not result["candidate_better"]:
        log_audit_event(
            event_type="MODEL_ACTIVATION_BLOCKED",
            entity_type="model_version",
            entity_id=candidate_model_version_id,
            payload={
                "reason": "candidate_not_better_than_active",
                "metric_name": metric_name,
                "candidate_metric": result["candidate_metric"],
                "active_metric": result["active_metric"],
            },
            db_path=db_path,
        )
        raise ComparisonError(
            f"Candidate model {candidate_model_version_id} does not beat the ACTIVE model on {metric_name}."
        )

    return result