from __future__ import annotations

from pathlib import Path

from database.queries import get_model_metrics, get_model_state
from database.registry import (
    record_approval_decision,
    update_model_state,
    log_audit_event,
)

MIN_ACCURACY = 0.60
MIN_F1_SCORE = 0.60


class ApprovalError(Exception):
    pass


class ModelNotCandidateError(ApprovalError):
    pass


class ThresholdNotMetError(ApprovalError):
    pass


class MissingMetricsError(ApprovalError):
    pass


def get_threshold_status(
    model_version_id: str,
    db_path: str | Path | None = None,
) -> dict:
    metrics = get_model_metrics(model_version_id, db_path=db_path)

    accuracy = metrics.get("accuracy")
    f1_score = metrics.get("f1_score")

    if accuracy is None or f1_score is None:
        raise MissingMetricsError(
            f"Model {model_version_id} is missing required metrics for approval."
        )

    passed = accuracy >= MIN_ACCURACY and f1_score >= MIN_F1_SCORE

    return {
        "model_version_id": model_version_id,
        "accuracy": accuracy,
        "f1_score": f1_score,
        "min_accuracy": MIN_ACCURACY,
        "min_f1_score": MIN_F1_SCORE,
        "passed": passed,
    }


def approve_model(
    model_version_id: str,
    approver_role: str,
    reason_text: str | None = None,
    db_path: str | Path | None = None,
) -> dict:
    state = get_model_state(model_version_id, db_path=db_path)
    if state != "CANDIDATE":
        raise ModelNotCandidateError(
            f"Model {model_version_id} must be in CANDIDATE state to be approved."
        )

    threshold_status = get_threshold_status(model_version_id, db_path=db_path)

    if not threshold_status["passed"]:
        log_audit_event(
            event_type="MODEL_APPROVAL_BLOCKED",
            entity_type="model_version",
            entity_id=model_version_id,
            payload={
                "reason": "threshold_not_met",
                "accuracy": threshold_status["accuracy"],
                "f1_score": threshold_status["f1_score"],
                "min_accuracy": threshold_status["min_accuracy"],
                "min_f1_score": threshold_status["min_f1_score"],
            },
            db_path=db_path,
        )
        raise ThresholdNotMetError(
            f"Model {model_version_id} does not meet approval thresholds."
        )

    decision_id = record_approval_decision(
        model_version_id=model_version_id,
        decision_type="HUMAN_REVIEW",
        decision="APPROVED",
        decided_by_role=approver_role,
        reason_text=reason_text,
        metrics_snapshot={
            "accuracy": threshold_status["accuracy"],
            "f1_score": threshold_status["f1_score"],
            "min_accuracy": threshold_status["min_accuracy"],
            "min_f1_score": threshold_status["min_f1_score"],
        },
        db_path=db_path,
    )

    update_model_state(
        model_version_id=model_version_id,
        new_state="APPROVED",
        reason="Thresholds met and approval recorded",
        db_path=db_path,
    )

    return {
        "decision_id": decision_id,
        "model_version_id": model_version_id,
        "new_state": "APPROVED",
        "accuracy": threshold_status["accuracy"],
        "f1_score": threshold_status["f1_score"],
        "approver_role": approver_role,
    }