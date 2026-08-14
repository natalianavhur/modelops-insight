from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from database.db import get_conn
from database.registry import log_audit_event, utc_now


def record_dashboard_review(
    reviewer_name: str,
    confirmation_statement: str,
    db_path: str | Path | None = None,
) -> str:
    review_id = str(uuid4())
    review_date = utc_now()

    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO dashboard_review_log (
                review_id,
                review_date,
                reviewer_name,
                confirmation_statement
            ) VALUES (?, ?, ?, ?)
            """,
            (review_id, review_date, reviewer_name, confirmation_statement),
        )

    log_audit_event(
        event_type="DASHBOARD_REVIEW_RECORDED",
        entity_type="dashboard",
        entity_id=review_id,
        payload={
            "reviewer_name": reviewer_name,
            "confirmation_statement": confirmation_statement,
        },
        db_path=db_path,
    )

    return review_id