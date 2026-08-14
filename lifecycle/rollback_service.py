from __future__ import annotations

from pathlib import Path

from database.queries import get_model_state, get_active_model_version
from database.registry import update_model_state, log_audit_event


class RollbackError(Exception):
    pass


class RollbackTargetNotApprovedError(RollbackError):
    pass


class NoActiveModelError(RollbackError):
    pass


def rollback_to_model(
    target_model_version_id: str,
    rolled_back_by_role: str,
    reason_text: str | None = None,
    db_path: str | Path | None = None,
) -> dict:
    """
    Retire the current ACTIVE model and reactivate a previously APPROVED model.
    """
    target_state = get_model_state(target_model_version_id, db_path=db_path)
    if target_state != "APPROVED":
        raise RollbackTargetNotApprovedError(
            f"Rollback target {target_model_version_id} must be in APPROVED state."
        )

    current_active = get_active_model_version(db_path=db_path)
    if not current_active:
        raise NoActiveModelError("No ACTIVE model exists to roll back from.")

    current_active_model_id = current_active["model_version_id"]

    update_model_state(
        model_version_id=current_active_model_id,
        new_state="RETIRED",
        reason=f"Rolled back in favor of model {target_model_version_id}",
        db_path=db_path,
    )

    update_model_state(
        model_version_id=target_model_version_id,
        new_state="ACTIVE",
        reason="Reactivated through rollback",
        db_path=db_path,
    )

    log_audit_event(
        event_type="MODEL_ROLLBACK_EXECUTED",
        entity_type="model_version",
        entity_id=target_model_version_id,
        payload={
            "rolled_back_by_role": rolled_back_by_role,
            "reason_text": reason_text,
            "previous_active_model_id": current_active_model_id,
        },
        db_path=db_path,
    )

    return {
        "target_model_version_id": target_model_version_id,
        "new_state": "ACTIVE",
        "previous_active_model_id": current_active_model_id,
        "rolled_back_by_role": rolled_back_by_role,
    }