"""
Tests for the review fixes: embedder import, model caching, read-only SQL, update confirmation,
LLM error handling, per-session API memory, API-key auth and settings aliases.
"""

import sqlite3
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Shared DB fixture (same pattern as the other test files) ──────────────────

@pytest.fixture()
def db_engine(tmp_path):
    from sqlalchemy import create_engine, text

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})
    ddl = (Path(__file__).parent.parent / "db" / "schema.sql").read_text()
    with engine.begin() as conn:
        for stmt in ddl.split(";"):
            if stmt.strip():
                conn.execute(text(stmt.strip()))
        conn.execute(text("""
            INSERT INTO products VALUES
              ('P0001', 'Hydraulic Pump Pro', 'Machinery', 5, 10, 499.99, 'Gear pump 250 bar SAE B flange'),
              ('P0002', 'Power Supply 24VDC', 'Electronics', 50, 15, 129.99, 'Industrial 24VDC 10A UL listed')
        """))
    return engine


@pytest.fixture()
def patch_db(db_engine, monkeypatch):
    from sqlalchemy import text as sa_text

    def _query(sql, params=None):
        with db_engine.connect() as conn:
            result = conn.execute(sa_text(sql), params or {})
            if result.returns_rows:
                cols = list(result.keys())
                return [dict(zip(cols, row)) for row in result.fetchall()]
            return []

    def _write(sql, params=None):
        with db_engine.begin() as conn:
            return conn.execute(sa_text(sql), params or {}).rowcount

    import db.database as db_mod
    monkeypatch.setattr(db_mod, "execute_query", _query)
    monkeypatch.setattr(db_mod, "execute_write", _write)
    monkeypatch.setattr(db_mod, "execute_readonly_query", lambda sql, params=None, fetch_limit=None: _query(sql, params))
    return _query


def _stock(query, pid):
    return query("SELECT stock FROM products WHERE product_id = :p", {"p": pid})[0]["stock"]


# ── 1. Embedder imports and the embedding model is loaded once ────────────────

@pytest.fixture()
def fake_vector_libs(monkeypatch):
    """Stand-ins for chromadb and sentence_transformers (both heavy) so the modules can be imported."""
    created = []

    class FakeModel:
        def __init__(self, name):
            created.append(name)

        def encode(self, texts, **_kw):
            class _Arr(list):  # mimics a numpy array's .tolist()
                def tolist(self):
                    return [r.tolist() if isinstance(r, _Arr) else r for r in self]
            return _Arr([_Arr([0.1, 0.2, 0.3]) for _ in texts])

    class FakeCollection:
        def count(self):
            return 1

        def query(self, **_kw):
            return {
                "ids": [["P0001"]],
                "metadatas": [[{"name": "Hydraulic Pump Pro", "category": "Machinery", "stock": 5,
                                "reorder_level": 10, "price": 499.99}]],
                "documents": [["Gear pump"]],
                "distances": [[0.1]],
            }

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def get_or_create_collection(self, **_kw):
            return FakeCollection()

    chromadb = types.ModuleType("chromadb")
    chromadb.PersistentClient = FakeClient
    chromadb.HttpClient = FakeClient
    chromadb.ClientAPI = object
    chromadb.Collection = object
    chroma_config = types.ModuleType("chromadb.config")
    chroma_config.Settings = lambda **kw: kw
    st = types.ModuleType("sentence_transformers")
    st.SentenceTransformer = FakeModel

    monkeypatch.setitem(sys.modules, "chromadb", chromadb)
    monkeypatch.setitem(sys.modules, "chromadb.config", chroma_config)
    monkeypatch.setitem(sys.modules, "sentence_transformers", st)
    for mod in ("vector_db.embedder", "vector_db.retriever"):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    yield created
    for mod in ("vector_db.embedder", "vector_db.retriever"):
        sys.modules.pop(mod, None)


def test_embedder_compiles():
    import py_compile
    py_compile.compile(str(Path(__file__).parent.parent / "vector_db" / "embedder.py"), doraise=True)


def test_semantic_search_reuses_the_embedding_model(fake_vector_libs, tmp_path, monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "chroma_path", str(tmp_path / "chroma"))
    monkeypatch.setattr(settings, "chroma_host", None)
    from vector_db.retriever import semantic_search

    first = semantic_search("hydraulic pump")
    semantic_search("another query")
    assert first[0]["product_id"] == "P0001"
    assert fake_vector_libs == [settings.embedding_model]  # constructed once, not per query


# ── 2. Generated SQL runs on a read-only connection, with a row cap ───────────

def test_readonly_engine_reads_but_cannot_write(tmp_path):
    from sqlalchemy import text
    from db.database import _make_readonly_engine

    path = tmp_path / "ro.db"
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")  # same mode the app uses
    con.execute("CREATE TABLE products (product_id TEXT, stock INT)")
    con.execute("INSERT INTO products VALUES ('P0001', 5)")
    con.commit()
    con.close()

    engine = _make_readonly_engine(path)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT stock FROM products")).scalar() == 5
        with pytest.raises(Exception, match="readonly"):
            conn.execute(text("UPDATE products SET stock = 0"))


def test_run_sql_query_caps_rows(patch_db):
    from tools.run_sql_query import run_sql_query
    result = run_sql_query("SELECT * FROM products", max_rows=1)
    assert result["success"] and result["row_count"] == 1 and result["truncated"] is True
    full = run_sql_query("SELECT * FROM products", max_rows=10)
    assert full["row_count"] == 2 and full["truncated"] is False


def test_replace_function_is_allowed(patch_db):
    from tools.run_sql_query import run_sql_query
    result = run_sql_query("SELECT replace(name, 'Pro', 'Max') AS n FROM products WHERE product_id = 'P0001'")
    assert result["success"], result
    assert result["results"][0]["n"] == "Hydraulic Pump Max"


# ── 3. The agent asks before changing stock ───────────────────────────────────

@pytest.fixture()
def agent(patch_db):
    from agent.react_agent import InventoryAgent
    with patch("agent.llm_client.chat_completion", return_value="Done."):
        yield InventoryAgent()


def test_update_waits_for_yes(agent, patch_db):
    reply = agent.chat("Update stock for P0001 to 100 units")
    assert "confirm" in reply.lower()
    assert agent.pending_update == {"product_id": "P0001", "name": "Hydraulic Pump Pro",
                                    "current_stock": 5, "new_stock": 100}
    assert _stock(patch_db, "P0001") == 5  # nothing written yet

    agent.chat("yes")
    assert _stock(patch_db, "P0001") == 100
    assert agent.pending_update is None


def test_update_cancelled_with_no(agent, patch_db):
    agent.chat("Update stock for P0001 to 100 units")
    reply = agent.chat("no")
    assert "cancelled" in reply.lower()
    assert _stock(patch_db, "P0001") == 5


def test_other_message_discards_pending_update(agent, patch_db):
    agent.chat("Update stock for P0001 to 100 units")
    agent.chat("Check stock for P0002")
    assert agent.pending_update is None
    agent.chat("yes")  # nothing pending any more
    assert _stock(patch_db, "P0001") == 5


def test_update_unknown_product_is_not_queued(agent):
    reply = agent.chat("Update stock for P9999 to 10 units")
    assert agent.pending_update is None
    assert reply


def test_confirmation_can_be_disabled(agent, patch_db, monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "require_update_confirmation", False)
    agent.chat("Update stock for P0001 to 42 units")
    assert _stock(patch_db, "P0001") == 42


# ── 4. LLM errors are reported, not hidden ────────────────────────────────────

def _request():
    import httpx
    return httpx.Request("POST", "https://llm.example/v1/chat/completions")


def test_api_error_raises_llm_error():
    import httpx
    import openai
    from agent import llm_client

    err = openai.AuthenticationError("bad key", response=httpx.Response(401, request=_request()), body=None)
    fake = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
        create=lambda **kw: (_ for _ in ()).throw(err))))
    with patch.object(llm_client, "_get_client", return_value=fake):
        with pytest.raises(llm_client.LLMError, match="401"):
            llm_client.chat_completion([{"role": "user", "content": "hi"}])


def test_unreachable_server_uses_marked_offline_stub():
    import openai
    from agent import llm_client

    err = openai.APIConnectionError(request=_request())
    fake = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
        create=lambda **kw: (_ for _ in ()).throw(err))))
    with patch.object(llm_client, "_get_client", return_value=fake):
        reply = llm_client.chat_completion([{"role": "user", "content": "check stock for P0001"}])
    assert llm_client.is_offline(reply)
    assert not llm_client.is_offline("{ a real answer that starts with a brace }")


def test_agent_shows_data_when_llm_errors(patch_db):
    from agent.llm_client import LLMError
    from agent.react_agent import InventoryAgent

    with patch("agent.llm_client.chat_completion", side_effect=LLMError("LLM request failed (HTTP 401): bad key")):
        reply = InventoryAgent().chat("Check stock for P0001")
    assert "Hydraulic Pump Pro" in reply  # data still shown
    assert "HTTP 401" in reply            # and the reason is visible


# ── 5. API: one memory per session, optional API key ──────────────────────────

@pytest.fixture()
def client(patch_db, monkeypatch):
    from fastapi.testclient import TestClient
    import main

    monkeypatch.setattr(main, "_sessions", type(main._sessions)())
    with patch("agent.llm_client.chat_completion", return_value="ok"):
        yield TestClient(main.app), main


def test_sessions_have_separate_memory(client):
    tc, main = client
    tc.post("/chat", json={"message": "Check stock for P0001", "session_id": "alice"})
    tc.post("/chat", json={"message": "Hello", "session_id": "bob"})
    alice, _ = main._sessions["alice"]
    bob, _ = main._sessions["bob"]
    assert alice is not bob
    assert "Check stock for P0001" in alice.memory.get_context_string(last_n=10)
    assert "Check stock for P0001" not in bob.memory.get_context_string(last_n=10)
    assert "Hello" not in alice.memory.get_context_string(last_n=10)


def test_chat_returns_pending_update_and_confirms(client, patch_db):
    tc, _ = client
    r = tc.post("/chat", json={"message": "Update stock for P0001 to 77 units", "session_id": "s1"}).json()
    assert r["pending_update"]["new_stock"] == 77
    assert _stock(patch_db, "P0001") == 5
    r = tc.post("/chat", json={"message": "yes", "session_id": "s1"}).json()
    assert r["pending_update"] is None
    assert _stock(patch_db, "P0001") == 77


def test_delete_session(client):
    tc, main = client
    tc.post("/chat", json={"message": "Hello", "session_id": "gone"})
    assert tc.delete("/sessions/gone").json() == {"session_id": "gone", "deleted": True}
    assert "gone" not in main._sessions


def test_api_key_required_when_configured(client, monkeypatch):
    tc, _ = client
    from config import settings
    monkeypatch.setattr(settings, "api_key", "s3cret")

    assert tc.get("/health").status_code == 200
    assert tc.get("/tools").status_code == 401
    assert tc.get("/tools", headers={"X-API-Key": "wrong"}).status_code == 401
    assert tc.get("/tools", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert tc.post("/tool", json={"tool": "update_inventory",
                                  "input": {"product_id": "P0001", "quantity": 1}}).status_code == 401


def test_api_open_without_key(client, monkeypatch):
    tc, _ = client
    from config import settings
    monkeypatch.setattr(settings, "api_key", None)
    assert tc.get("/tools").status_code == 200


# ── 6. Settings ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("var", ["LOCAL_SQL_MODEL_PATH", "LOCAL_SQL_MODEL"])
def test_local_model_path_env_names(var, monkeypatch):
    from config import Settings
    monkeypatch.setenv(var, "/models/sql-lora")
    assert Settings(_env_file=None).local_sql_model_path == "/models/sql-lora"
