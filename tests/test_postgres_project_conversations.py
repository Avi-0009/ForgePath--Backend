"""Real PostgreSQL checks against a dedicated, initially empty local database."""
import importlib.util
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import inspect, text
from sqlalchemy.engine import make_url

from app.core.config import settings
from app.db.postgres_sync import postgres_sync_engine
from app.services import project_conversations as store


@pytest.fixture(scope="module")
def database():
    value = os.getenv("FORGEPATH_CONVERSATION_TEST_DATABASE_URL")
    if not value:
        pytest.skip("Dedicated PostgreSQL conversation test database not configured")
    url = make_url(value)
    assert url.get_backend_name() == "postgresql"
    assert url.host in ("localhost", "127.0.0.1")
    assert re.fullmatch(r"forgepath_conversations_test(?:_[a-z0-9]+)?", url.database or "")
    assert url.port is not None and url.port != 5432
    engine = postgres_sync_engine(value)
    path = Path(__file__).resolve().parents[1] / "alembic/versions/8c74f20a1d93_project_conversations.py"
    spec = importlib.util.spec_from_file_location("conversation_test_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    try:
        with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
            assert not inspect(conn).get_table_names(), "Use a fresh disposable conversation test database"
            migration.upgrade()
            migration.downgrade()
            assert not inspect(conn).get_table_names()
            migration.upgrade()
        yield value, engine, migration
    finally:
        engine.dispose()


@pytest.fixture(autouse=True)
def postgres_store(monkeypatch, database):
    url, _, _ = database
    monkeypatch.setattr(settings, "database_url", url)
    monkeypatch.setattr(settings, "project_conversation_backend", "postgresql")
    store._postgres_engine.cache_clear()
    yield
    store._postgres_engine().dispose()
    store._postgres_engine.cache_clear()


def test_ordered_messages_survive_a_new_application_process_and_are_deleted(database, tmp_path):
    owner, project, snapshot = uuid4(), uuid4(), uuid4()
    sha = "a" * 64
    created = store.create_thread(owner, project, snapshot, sha)
    thread = UUID(created["id"])
    for revision, question in enumerate(("Where is checkout handled?", "How does that work?")):
        lease, history = store.reserve_turn(owner, project, thread, snapshot, sha, revision)
        assert [turn["ordinal"] for turn in history] == list(range(1, revision + 1))
        saved = store.finish_turn(owner, project, thread, lease, revision, question,
                                  {"summary": "Verified snapshot evidence – café"}, snapshot, sha)
    assert saved["revision"] == 2
    assert store.list_threads(owner, project, snapshot, sha)[0]["title"] == "Where is checkout handled?"
    url, engine, migration = database
    root = Path(__file__).resolve().parents[1]
    program = """
import json
import sys
from types import SimpleNamespace
from uuid import UUID

from fastapi import FastAPI
from fastapi.testclient import TestClient
from app.api.v1.routes import project_conversations as routes

owner, project, thread, snapshot = map(UUID, sys.argv[1:5])
manifest = SimpleNamespace(snapshot_id=snapshot, sha256=sys.argv[5])

async def fixture_sources(project_id, user, db):
    assert (user.id, project_id) == (owner, project)
    return manifest, []

routes._owned_sources = fixture_sources
app = FastAPI()
app.include_router(routes.router)
app.dependency_overrides[routes.get_current_user] = lambda: SimpleNamespace(id=owner)
app.dependency_overrides[routes.get_db] = lambda: None
with TestClient(app) as client:
    response = client.get(f"/projects/{project}/investigation/conversations/{thread}")
    response.raise_for_status()
    print(json.dumps(response.json()))
"""
    env = {**os.environ, "DATABASE_URL": url, "PROJECT_CONVERSATION_BACKEND": "postgresql",
           "PYTHONPATH": str(root)}
    child = subprocess.run(
        [sys.executable, "-B", "-c", program, *map(str, (owner, project, thread, snapshot)), sha],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=20,
    )
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout) == saved
    with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
        with pytest.raises(RuntimeError, match="Preserve the tables"):
            migration.downgrade()
    store.delete_thread(owner, project, thread)
    with engine.connect() as conn:
        assert conn.scalar(text("SELECT count(*) FROM forgepath_conversation_turns WHERE thread_id=:id"),
                           {"id": str(thread)}) == 0


def test_scoping_contention_and_deletion_barrier(monkeypatch):
    owner, project, snapshot = uuid4(), uuid4(), uuid4()
    sha = "b" * 64
    monkeypatch.setattr(store, "MAX_THREADS_PER_PROJECT", 1)

    def create():
        try:
            return store.create_thread(owner, project, snapshot, sha)
        except store.ConversationLimit:
            return None

    with ThreadPoolExecutor(max_workers=5) as pool:
        created = [result for result in pool.map(lambda _: create(), range(5)) if result]
    assert len(created) == 1
    thread = UUID(created[0]["id"])
    for foreign_owner, foreign_project in ((uuid4(), project), (owner, uuid4())):
        assert store.list_threads(foreign_owner, foreign_project, snapshot, sha) == []
        with pytest.raises(store.ConversationNotFound):
            store.get_thread(foreign_owner, foreign_project, thread, snapshot, sha)
        with pytest.raises(store.ConversationNotFound):
            store.delete_thread(foreign_owner, foreign_project, thread)

    def reserve():
        try:
            return store.reserve_turn(owner, project, thread, snapshot, sha, 0)[0]
        except store.ConversationConflict:
            return None

    with ThreadPoolExecutor(max_workers=5) as pool:
        tokens = [token for token in pool.map(lambda _: reserve(), range(5)) if token]
    assert len(tokens) == 1
    store.cancel_turn(owner, project, thread, "wrong token")
    assert reserve() is None
    store.cancel_turn(owner, project, thread, tokens[0])
    next_token = reserve()
    assert next_token and next_token != tokens[0]
    assert store.get_thread(owner, project, thread, uuid4(), sha)["stale"]
    store.purge_project_conversations(owner, project)
    with pytest.raises(store.ConversationNotFound):
        store.finish_turn(owner, project, thread, next_token, 0, "Late answer", {}, snapshot, sha)
    with pytest.raises(store.ConversationNotFound):
        create()
    assert store.list_threads(owner, project, snapshot, sha) == []
