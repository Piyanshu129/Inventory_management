"""
Tool: run_sql_query

Input:  {"query": "SQL SELECT string"}
Output: dict with query results
"""

from __future__ import annotations
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from db import database as _db

# Allowed statement prefixes (read-only guard)
ALLOWED_PREFIXES = re.compile(
    r"^\s*(SELECT|WITH|EXPLAIN)\b", re.IGNORECASE
)

# Block dangerous keywords even in subqueries (defense in depth: the connection is read-only anyway).
# REPLACE is not listed: "REPLACE INTO" is already rejected by the prefix check, and blocking the word
# would also block SQLite's harmless replace() string function.
BLOCKED_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


def run_sql_query(query: str, max_rows: int | None = None) -> dict:
    """
    Execute a read-only SQL query against the products database.

    Args:
        query: SQL SELECT statement

    Returns:
        {
          "success": bool,
          "query": str,
          "row_count": int,
          "results": list[dict],
          "truncated": bool  (True if more than max_rows rows matched),
          "error": str (only on failure)
        }
    """
    q = query.strip()

    # Safety: only allow SELECT / WITH / EXPLAIN
    if not ALLOWED_PREFIXES.match(q):
        return {
            "success": False,
            "query": q,
            "error": "Only SELECT queries are permitted. Mutations are not allowed.",
        }

    if BLOCKED_KEYWORDS.search(q):
        return {
            "success": False,
            "query": q,
            "error": "Query contains a disallowed keyword (DML/DDL).",
        }

    limit = max_rows or settings.max_sql_rows
    try:
        # Fetch one extra row to know whether the result was cut off.
        rows = _db.execute_readonly_query(q, fetch_limit=limit + 1)
        truncated = len(rows) > limit
        results = rows[:limit]
        return {
            "success": True,
            "query": q,
            "row_count": len(results),
            "results": results,
            "truncated": truncated,
        }
    except Exception as exc:
        return {
            "success": False,
            "query": q,
            "error": str(exc),
        }
