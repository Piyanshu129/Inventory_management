"""Database connection and query helpers using SQLAlchemy."""

import logging
import sqlite3
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text, event
from sqlalchemy.engine import Engine

from config import settings

logger = logging.getLogger(__name__)


def _get_engine() -> Engine:
    db_path = Path(settings.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
        echo=False,
    )

    # Apply SQLite pragmas for safety
    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_conn, _):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


_engine = _get_engine()


def init_db() -> None:
    """Initialize database schema from schema.sql."""
    schema_file = Path(__file__).parent / "schema.sql"
    ddl = schema_file.read_text()
    with _engine.begin() as conn:
        for statement in ddl.split(";"):
            stmt = statement.strip()
            if stmt:
                conn.execute(text(stmt))
    logger.info("Database initialized at %s", settings.db_path)


def execute_query(sql: str, params: dict | None = None) -> list[dict[str, Any]]:
    """Execute a SQL query and return results as a list of dicts."""
    with _engine.connect() as conn:
        result = conn.execute(text(sql), params or {})
        if result.returns_rows:
            cols = list(result.keys())
            return [dict(zip(cols, row)) for row in result.fetchall()]
        return []


def execute_write(sql: str, params: dict | None = None) -> int:
    """Execute a write query (INSERT/UPDATE/DELETE). Returns rowcount."""
    with _engine.begin() as conn:
        result = conn.execute(text(sql), params or {})
        return result.rowcount


def get_engine() -> Engine:
    return _engine


# ── Read-only access (used for model-generated SQL) ───────────────────────────

def _make_readonly_engine(db_path: str | Path) -> Engine:
    """Engine whose connections are opened with SQLite's mode=ro: writes fail at the database level."""
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    return create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(uri, uri=True, check_same_thread=False),
    )


_ro_engine: Engine | None = None


def execute_readonly_query(sql: str, params: dict | None = None, fetch_limit: int | None = None) -> list[dict[str, Any]]:
    """
    Run a query on a read-only connection and return up to `fetch_limit` rows as dicts.
    Even if a write statement slips past the keyword checks, SQLite rejects it.
    """
    global _ro_engine
    if _ro_engine is None:
        _ro_engine = _make_readonly_engine(settings.db_path)
    with _ro_engine.connect() as conn:
        result = conn.execute(text(sql), params or {})
        if not result.returns_rows:
            return []
        cols = list(result.keys())
        rows = result.fetchmany(fetch_limit) if fetch_limit else result.fetchall()
        return [dict(zip(cols, row)) for row in rows]
