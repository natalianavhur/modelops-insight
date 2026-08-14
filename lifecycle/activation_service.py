from __future__ import annotations

from pathlib import Path

from database.queries import get_model_state, get_active_model_version
from database.registry import update_model_state, log_audit_event


class ActivationError(Exception):
    pass


class ModelNotApprovedError(ActivationError):
    pass


def activate_model(
    model_version_id: str,
    activated_by_role: str,
    reason_text: str | None = None,
    db_path: str | Path | None = None,
) -> dict:
    """
    Promote an APPROVED model to ACTIVE.
    If another ACTIVE model exists, retire it first.
    """
    state = get_model_state(model_version_id, db_path=db_path)
    if state != "APPROVED":
        raise ModelNotApprovedError(
            f"Model {model_version_id} must be in APPROVED state to be activated."
        )

    current_active = get_active_model_version(db_path=db_path)
    previous_active_model_id = None

    if current_active and current_active["model_version_id"] != model_version_id:
        previous_active_model_id = current_active["model_version_id"]

        update_model_state(
            model_version_id=previous_active_model_id,
            new_state="RETIRED",
            reason=f"Replaced by activation of model {model_version_id}",
            db_path=db_path,
        )

    update_model_state(
        model_version_id=model_version_id,
        new_state="ACTIVE",
        reason="Approved model promoted to active",
        db_path=db_path,
    )

    log_audit_event(
        event_type="MODEL_ACTIVATED",
        entity_type="model_version",
        entity_id=model_version_id,
        payload={
            "activated_by_role": activated_by_role,
            "reason_text": reason_text,
            "previous_active_model_id": previous_active_model_id,
        },
        db_path=db_path,
    )

    return {
        "model_version_id": model_version_id,
        "new_state": "ACTIVE",
        "previous_active_model_id": previous_active_model_id,
        "activated_by_role": activated_by_role,
    }