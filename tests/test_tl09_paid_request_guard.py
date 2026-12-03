"""Provider-free concurrency regressions; optional disposable PostgreSQL check."""
import asyncio
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

from app.services.test_execution import paid_request_guard as guard


class TestEngine:
    __test__ = False
    dialect = SimpleNamespace(name="sqlite")


def mock_database(monkeypatch):
    monkeypatch.setattr(guard, "AsyncEngine", TestEngine)
    return SimpleNamespace(bind=TestEngine())


def test_same_project_rejects_overlapping_paid_requests(monkeypatch):
    db = mock_database(monkeypatch)
    async def run():
        owner, project = uuid4(), uuid4()
        async with guard.paid_test_ai_request(db, owner, project) as verify:
            with pytest.raises(HTTPException) as exc:
                async with guard.paid_test_ai_request(db, owner, project):
                    pytest.fail("Duplicate request entered provider section")
            assert exc.value.status_code == 409
            await verify()
        async with guard.paid_test_ai_request(db, owner, project) as verify:
            await verify()
    asyncio.run(run())


def test_other_project_and_capacity(monkeypatch):
    db = mock_database(monkeypatch)
    async def run():
        owner = uuid4()
        async with guard.paid_test_ai_request(db, owner, uuid4()):
            async with guard.paid_test_ai_request(db, owner, uuid4()):
                with pytest.raises(HTTPException) as exc:
                    async with guard.paid_test_ai_request(db, owner, uuid4()):
                        pytest.fail("Exceeded capacity")
                assert exc.value.status_code == 503
    asyncio.run(run())


def test_provider_error_and_cancellation_release_guard(monkeypatch):
    db = mock_database(monkeypatch)
    async def run():
        owner, project = uuid4(), uuid4()
        with pytest.raises(RuntimeError):
            async with guard.paid_test_ai_request(db, owner, project):
                raise RuntimeError("provider error")
        entered = asyncio.Event()
        async def work():
            async with guard.paid_test_ai_request(db, owner, project):
                entered.set()
                await asyncio.Future()
        task = asyncio.create_task(work())
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        async with guard.paid_test_ai_request(db, owner, project) as verify:
            await verify()
    asyncio.run(run())


def test_unsupported_backend_fails_closed(monkeypatch):
    db = mock_database(monkeypatch)
    db.bind.dialect = SimpleNamespace(name="unknown")
    async def run():
        with pytest.raises(HTTPException) as exc:
            async with guard.paid_test_ai_request(db, uuid4(), uuid4()):
                pytest.fail("Provider section entered")
        assert exc.value.status_code == 503
    asyncio.run(run())


@pytest.mark.skipif(not os.environ.get("FORGEPATH_M10_TEST_DATABASE_URL"), reason="Disposable PostgreSQL URL not configured")
def test_postgresql_lock_excludes_independent_connection():
    async def run():
        engine = create_async_engine(os.environ["FORGEPATH_M10_TEST_DATABASE_URL"])
        try:
            sessions = async_sessionmaker(engine)
            owner, project = uuid4(), uuid4()
            key = guard.advisory_key(owner, project)
            query = text("SELECT pg_try_advisory_xact_lock(:key)")
            async with sessions() as db:
                async with guard.paid_test_ai_request(db, owner, project) as verify:
                    async with engine.connect() as other:
                        assert await other.scalar(query, {"key": key}) is False
                    await verify()
                async with engine.connect() as other:
                    assert await other.scalar(query, {"key": key}) is True
        finally:
            await engine.dispose()
    asyncio.run(run())
