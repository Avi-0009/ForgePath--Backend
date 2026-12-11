"""Isolated SQL persistence/ownership checks; no Docker or provider calls."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api.v1.routes import project_test_jobs as routes
from app.models.project import Project
from app.models.project_test_job import ProjectTestJob


@asynccontextmanager
async def database(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'jobs.sqlite3'}")
    @event.listens_for(engine.sync_engine, "connect")
    def configure(connection, _):
        connection.create_function("btrim", 1, lambda value: value.strip())
        connection.execute("PRAGMA foreign_keys=ON")
    async with engine.begin() as connection:
        await connection.execute(text("CREATE TABLE users (id CHAR(32) PRIMARY KEY)"))
        await connection.run_sync(Project.__table__.create)
        await connection.run_sync(ProjectTestJob.__table__.create)
    owner, project_id = uuid4(), uuid4()
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as db:
        await db.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": owner.hex})
        db.add(Project(id=project_id, user_id=owner, name="Test project", status="ready"))
        await db.commit()
    try:
        yield sessions, SimpleNamespace(id=owner), project_id
    finally:
        await engine.dispose()


def payload(snapshot_id, **changes):
    return routes.SubmitTestJob(**{
        "request_id": uuid4(), "expected_snapshot_id": snapshot_id,
        "runner": "pytest", "approval": "run", **changes,
    })


def manifest(monkeypatch):
    value = SimpleNamespace(snapshot_id=uuid4(), sha256="a" * 64)
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda *_: value)
    return value


def test_jobs_persist_deduplicate_and_cancel(tmp_path, monkeypatch):
    source = manifest(monkeypatch)
    async def scenario():
        async with database(tmp_path) as (sessions, user, project):
            request = payload(source.snapshot_id)
            async with sessions() as db:
                job = await routes.submit_job(project, request, user, db)
                assert job.status == "queued"
                job_id = job.id
            # New sessions exercise durable history and refresh behaviour.
            async with sessions() as db:
                duplicate = await routes.submit_job(project, request, user, db)
                assert duplicate.id == job_id
            async with sessions() as db:
                rows = await routes.list_jobs(project, user, db, limit=25, offset=0)
                assert [row.id for row in rows] == [job_id]
                assert await routes.list_jobs(project, user, db, limit=25, offset=1) == []
            async with sessions() as db:
                cancelled = await routes.cancel_job(project, job_id, user, db)
                assert cancelled.status == "cancelled" and cancelled.finished_at
            async with sessions() as db:
                assert (await routes.cancel_job(project, job_id, user, db)).status == "cancelled"
                assert (await routes.get_job(project, job_id, user, db)).id == job_id
            async with sessions() as db:
                replay = await routes.submit_job(project, request, user, db)
                assert replay.status == "cancelled"  # Retries never resurrect execution.
    asyncio.run(scenario())


def test_disabled_submissions_preserve_history_and_idempotent_replays(tmp_path, monkeypatch):
    source = manifest(monkeypatch)

    async def scenario():
        async with database(tmp_path) as (sessions, user, project):
            request = payload(source.snapshot_id)
            async with sessions() as db:
                original_id = (await routes.submit_job(project, request, user, db)).id
            monkeypatch.setattr(routes.settings, "project_test_submissions_enabled", False)
            async with sessions() as db:
                assert (await routes.submit_job(project, request, user, db)).id == original_id
                with pytest.raises(HTTPException) as error:
                    await routes.submit_job(project, payload(source.snapshot_id), user, db)
                assert error.value.status_code == 503
                rows = await routes.list_jobs(project, user, db, limit=25, offset=0)
                assert [job.id for job in rows] == [original_id]

    asyncio.run(scenario())


def test_job_conflicts_and_stale_snapshot(tmp_path, monkeypatch):
    source = manifest(monkeypatch)
    async def scenario():
        async with database(tmp_path) as (sessions, user, project):
            request = payload(source.snapshot_id)
            async with sessions() as db:
                first = await routes.submit_job(project, request, user, db)
            for candidate in [payload(source.snapshot_id), payload(uuid4()),
                              request.model_copy(update={"runner": "go"})]:
                async with sessions() as db:
                    with pytest.raises(HTTPException) as exc:
                        await routes.submit_job(project, candidate, user, db)
                    assert exc.value.status_code == 409
            source.snapshot_id = uuid4()
            async with sessions() as db:
                second = await routes.submit_job(project, payload(source.snapshot_id), user, db)
                assert second.id != first.id
                assert (await routes.get_job(project, first.id, user, db)).status == "stale"
    asyncio.run(scenario())


def test_disallowed_runner_is_rejected_before_snapshot_access(tmp_path, monkeypatch):
    monkeypatch.setattr(routes.settings, "project_test_allowed_runners", frozenset({"pytest"}))
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda *_: pytest.fail("Unexpected snapshot read"))

    async def scenario():
        async with database(tmp_path) as (sessions, user, project), sessions() as db:
            with pytest.raises(HTTPException) as error:
                await routes.submit_job(project, payload(uuid4(), runner="npm"), user, db)
            assert error.value.status_code == 422
            assert await routes.list_jobs(project, user, db, limit=25, offset=0) == []

    asyncio.run(scenario())


def test_foreign_job_access_is_hidden(tmp_path, monkeypatch):
    source = manifest(monkeypatch)
    async def scenario():
        async with database(tmp_path) as (sessions, user, project):
            async with sessions() as db:
                job = await routes.submit_job(project, payload(source.snapshot_id), user, db)
            foreign = SimpleNamespace(id=uuid4())
            for operation in [
                lambda db: routes.worker_status(project, foreign, db),
                lambda db: routes.submit_job(project, payload(source.snapshot_id), foreign, db),
                lambda db: routes.list_jobs(project, foreign, db, limit=25, offset=0),
                lambda db: routes.get_job(project, job.id, foreign, db),
                lambda db: routes.cancel_job(project, job.id, foreign, db),
                lambda db: routes.get_job(project, uuid4(), user, db),
            ]:
                async with sessions() as db:
                    with pytest.raises(HTTPException) as exc:
                        await operation(db)
                    assert exc.value.status_code == 404
    asyncio.run(scenario())


@pytest.mark.parametrize("changes", [{"approval": "no"}, {"runner": "shell"}, {"timeout_seconds": 601}, {"workspace_root": "/private"}, {"request_id": "invalid"}])
def test_job_contract_rejects_unsafe_input(changes):
    with pytest.raises(ValidationError):
        payload(uuid4(), **changes)


def test_job_contract_requires_explicit_approval():
    data = payload(uuid4()).model_dump()
    del data["approval"]
    with pytest.raises(ValidationError):
        routes.SubmitTestJob(**data)


def test_worker_status_requires_authentication():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_db] = lambda: None
    with TestClient(app) as client:
        assert client.get(f"/projects/{uuid4()}/tests/worker-status").status_code == 401
