from __future__ import annotations
from pathlib import Path
from database.db import get_conn

SCHEMA_PATH = Path("database") / "schema.sql"

def init_db() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_conn() as conn:
        conn.executescript(schema)

if __name__ == "__main__":
    init_db()
    print("Initialized SQLite DB at database/modelops.db")