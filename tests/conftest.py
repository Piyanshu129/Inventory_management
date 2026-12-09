"""Shared test setup."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(autouse=True)
def route_readonly_queries_through_execute_query(monkeypatch):
    """
    run_sql_query uses db.database.execute_readonly_query (a read-only SQLite connection).
    The per-test fixtures patch execute_query to point at a temporary database, so route the
    read-only helper through whatever execute_query is at call time. Tests that need the real
    read-only engine use db.database._make_readonly_engine directly.
    """
    import db.database as db_mod

    def _readonly(sql, params=None, fetch_limit=None):
        rows = db_mod.execute_query(sql, params)
        return rows[:fetch_limit] if fetch_limit else rows

    monkeypatch.setattr(db_mod, "execute_readonly_query", _readonly)
