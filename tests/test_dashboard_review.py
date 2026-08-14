from __future__ import annotations

import sqlite3

from governance.review_service import record_dashboard_review


def test_record_dashboard_review(patch_test_db, seeded_db):
    review_id = record_dashboard_review(
        reviewer_name="Test User",
        confirmation_statement="Dashboard is clear and understandable.",
        db_path=seeded_db["db_path"],
    )

    assert review_id is not None

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT reviewer_name, confirmation_statement
        FROM dashboard_review_log
        WHERE review_id = ?
        """,
        (review_id,),
    ).fetchone()

    audit_row = conn.execute(
        """
        SELECT event_type, entity_type, entity_id
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (review_id,),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == "Test User"
    assert "clear" in row[1]

    assert audit_row is not None
    assert audit_row[0] == "DASHBOARD_REVIEW_RECORDED"
    assert audit_row[1] == "dashboard"
    assert audit_row[2] == review_id