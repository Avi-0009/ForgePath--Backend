"""Worker lifecycle checks without Docker, provider calls, or real project files."""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api.v1.routes import project_test_jobs as routes
from app.models.project import Project
from app.models.project_test_job import ProjectTestJob
from app.services.test_execution import worker


def test_persisted_output_has_utf8_byte_limit():
    output, truncated = worker._bounded_output("\u754c" * 30000)
    assert len(output.encode("utf-8")) <= worker.MAX_OUTPUT_BYTES
    assert truncated is True


@asynccontextmanager
async def database(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'worker.sqlite3'}")
    @event.listens_for(engine.sync_engine, "connect")
    def configure(connection, _):
        connection.create_function("btrim", 1, lambda value: value.strip())
        connection.execute("PRAGMA foreign_keys=ON")
    async with engine.begin() as connection:
        await connection.execute(text("CREATE TABLE users (id CHAR(32) PRIMARY KEY)"))
        await connection.run_sync(Project.__table__.create)
        await connection.run_sync(ProjectTestJob.__table__.create)
        await connection.run_sync(worker.TestWorkerSlot.__table__.create)
        await connection.execute(worker.TestWorkerSlot.__table__.insert().values(id=1))
        # This focused SQLite fixture does not create the PostgreSQL JSONB
        # review model, but project removal still needs its active-job guard.
        await connection.execute(text("""
            CREATE TABLE project_reviews (
                id CHAR(32) PRIMARY KEY,
                user_id CHAR(32) NOT NULL,
                project_id CHAR(32) NOT NULL,
                status VARCHAR(20) NOT NULL
            )
        """))
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(worker, "SessionLocal", sessions)
    owner, project_id, snapshot_id = uuid4(), uuid4(), uuid4()
    async with sessions() as db:
        await db.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": owner.hex})
        db.add(Project(id=project_id, user_id=owner, name="Worker test", status="ready"))
        await db.commit()
    source = SimpleNamespace(snapshot_id=snapshot_id, sha256="a" * 64)
    monkeypatch.setattr(worker, "read_snapshot_manifest", lambda *_: source)
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda *_: source)
    try:
        yield sessions, SimpleNamespace(id=owner), project_id, source
    finally:
        await engine.dispose()


async def queue(sessions, owner, project_id, source):
    async with sessions() as db:
        return await routes.submit_job(project_id, routes.SubmitTestJob(
            request_id=uuid4(), expected_snapshot_id=source.snapshot_id,
            runner="pytest", approval="run",
        ), owner, db)


def test_worker_claims_and_persists_result(tmp_path, monkeypatch):
    def execute(**kwargs):
        assert kwargs["streamed"] is True
        assert kwargs["container_name"].startswith("forgepath-job-")
        kwargs["heartbeat"]()
        return SimpleNamespace(status="passed", exit_code=0, duration_ms=17,
                               stdout="1 passed", stderr="", stdout_truncated=False,
                               stderr_truncated=False)
    monkeypatch.setattr(worker, "execute_project_tests", execute)

    async def scenario():
        async with database(tmp_path, monkeypatch) as (sessions, owner, project_id, source):
            queued = await queue(sessions, owner, project_id, source)
            assert await worker.process_once("worker-a") is True
            async with sessions() as db:
                saved = await routes.get_job(project_id, queued.id, owner, db)
                assert saved.status == "passed" and saved.stdout == "1 passed"
                assert saved.exit_code == 0 and saved.duration_ms == 17
                assert saved.started_at and saved.finished_at and saved.lease_expires_at is None
                contract = routes.TestJobResponse.model_validate(saved)
                assert contract.stdout == "1 passed" and contract.status == "passed"
            assert await worker.process_once("worker-a") is False
    asyncio.run(scenario())


def test_stale_snapshot_is_never_executed(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "execute_project_tests", lambda **_: 1 / 0)
    async def scenario():
        async with database(tmp_path, monkeypatch) as (sessions, owner, project_id, source):
            queued = await queue(sessions, owner, project_id, source)
            source.snapshot_id = uuid4()
            assert await worker.process_once("worker-b") is True
            async with sessions() as db:
                saved = await routes.get_job(project_id, queued.id, owner, db)
                assert saved.status == "stale" and saved.finished_at
    asyncio.run(scenario())


def test_worker_rejects_preexisting_job_for_disabled_runner(tmp_path, monkeypatch):
    def unexpected_call(*args, **kwargs):
        raise AssertionError("An unsupported runner must not read source or call Docker")

    async def scenario():
        async with database(tmp_path, monkeypatch) as (sessions, owner, project, source):
            async with sessions() as db:
                job = await routes.submit_job(project, routes.SubmitTestJob(
                    request_id=uuid4(), expected_snapshot_id=source.snapshot_id,
                    runner="npm", approval="run",
                ), owner, db)
            monkeypatch.setattr(worker.settings, "project_test_allowed_runners", frozenset({"pytest"}))
            monkeypatch.setattr(worker, "read_snapshot_manifest", unexpected_call)
            monkeypatch.setattr(worker, "execute_project_tests", unexpected_call)
            assert await worker.process_once("worker-pytest-only") is True
            async with sessions() as db:
                saved = await routes.get_job(project, job.id, owner, db)
                assert saved.status == "error"
                assert saved.error_message == "This test runner is unavailable on this worker."
                assert saved.lease_expires_at is None

    asyncio.run(scenario())


def test_worker_availability_during_execution_and_after_interruption(tmp_path, monkeypatch):
    from threading import Event
    from contextlib import suppress
    entered, release = Event(), Event()

    def execute(**_):
        entered.set()
        assert release.wait(5)
        return SimpleNamespace(status="passed", exit_code=0, duration_ms=17,
                               stdout="", stderr="", stdout_truncated=False, stderr_truncated=False)

    monkeypatch.setattr(worker, "execute_project_tests", execute)
    monkeypatch.setattr(worker, "HEARTBEAT_SECONDS", 0.03)

    async def scenario():
        async with database(tmp_path, monkeypatch) as (sessions, owner, project, source):
            async def status():
                async with sessions() as db:
                    return await routes.worker_status(project, owner, db)

            assert (await status()).availability == "unknown"
            job = await queue(sessions, owner, project, source)
            service = asyncio.create_task(worker.run_forever())
            try:
                assert await asyncio.to_thread(entered.wait, 4)
                first = await status()
                for _ in range(100):
                    await asyncio.sleep(0.02)
                    latest = await status()
                    if first.last_heartbeat_at and latest.last_heartbeat_at > first.last_heartbeat_at:
                        break
                    if first.last_heartbeat_at is None:
                        first = latest
                assert latest.availability == "online" and latest.last_heartbeat_at > first.last_heartbeat_at
                release.set()
                for _ in range(100):
                    async with sessions() as db:
                        saved = await db.get(ProjectTestJob, job.id)
                    if saved.status == "passed":
                        break
                    await asyncio.sleep(0.02)
                assert saved.status == "passed"
            finally:
                release.set()
                service.cancel()
                with suppress(asyncio.CancelledError):
                    await service
            async with sessions() as db:
                slot = await db.get(worker.TestWorkerSlot, 1)
                slot.last_heartbeat_at = worker._now() - timedelta(minutes=1)
                await db.commit()
            assert (await status()).availability == "offline"
    asyncio.run(scenario())


def test_queue_wait_stops_at_claim_or_queued_cancellation():
    now = datetime.now(timezone.utc)
    job = ProjectTestJob(created_at=now - timedelta(seconds=292), started_at=now, duration_ms=1297)
    assert job.queue_wait_ms == 292000 and job.duration_ms == 1297
    job.started_at = None
    job.finished_at = now - timedelta(seconds=32)
    assert job.queue_wait_ms == 260000
    job.finished_at = None
    assert job.queue_wait_ms >= 292000


def test_slot_migration_preserves_existing_history():
    import runpy
    from pathlib import Path
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from sqlalchemy import create_engine

    path = Path(__file__).resolve().parents[1] / "alembic/versions/c6a802bd9471_test_worker_slot.py"
    migration = runpy.run_path(str(path))
    engine = create_engine("sqlite:///:memory:")
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql("CREATE TABLE project_test_jobs (id INTEGER PRIMARY KEY, stdout TEXT)")
            connection.exec_driver_sql("INSERT INTO project_test_jobs VALUES (1, 'previous result')")
            with Operations.context(MigrationContext.configure(connection)):
                migration["upgrade"]()
                assert connection.exec_driver_sql("SELECT * FROM test_worker_slot").one() == (1, None)
                assert connection.exec_driver_sql("SELECT cleanup_blocked_at FROM project_test_jobs").scalar() is None
                migration["downgrade"]()
                assert connection.exec_driver_sql("SELECT * FROM project_test_jobs").one() == (1, "previous result")
    finally:
        engine.dispose()


def test_two_projects_share_one_execution_slot(tmp_path, monkeypatch):
    async def scenario():
        async with database(tmp_path, monkeypatch) as (sessions, owner, project, source):
            other = uuid4()
            async with sessions() as db:
                db.add(Project(id=other, user_id=owner.id, name="Second project", status="ready"))
                await db.commit()
            first = await queue(sessions, owner, project, source)
            second = await queue(sessions, owner, other, source)
            claims = await asyncio.gather(worker.claim_job("one"), worker.claim_job("two"))
            assert claims.count(None) == 1
            claimed = next(job for job in claims if job is not None)
            assert claimed in (first.id, second.id)
            await worker._finish(claimed, ["one", "two"][claims.index(claimed)], status="error")
            assert await worker.claim_job("three") == (second.id if claimed == first.id else first.id)
    asyncio.run(scenario())


def test_running_cancellation_is_observed_and_idempotent(tmp_path, monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()

    def execute(**kwargs):
        kwargs["heartbeat"]()
        # The caller requests cancellation before releasing this thread.
        asyncio.run_coroutine_threadsafe(signal_entered(), main_loop).result(timeout=5)
        asyncio.run_coroutine_threadsafe(wait_release(), main_loop).result(timeout=5)
        kwargs["heartbeat"]()
        assert kwargs["should_cancel"]() is True
        return SimpleNamespace(status="cancelled", exit_code=None, duration_ms=5,
                               stdout="", stderr="", stdout_truncated=False, stderr_truncated=False)

    async def signal_entered():
        entered.set()

    async def wait_release():
        await release.wait()

    monkeypatch.setattr(worker, "execute_project_tests", execute)

    async def scenario():
        nonlocal main_loop
        main_loop = asyncio.get_running_loop()
        async with database(tmp_path, monkeypatch) as (sessions, owner, project_id, source):
            queued = await queue(sessions, owner, project_id, source)
            task = asyncio.create_task(worker.process_once("worker-c"))
            await asyncio.wait_for(entered.wait(), timeout=5)
            async with sessions() as db:
                first = await routes.cancel_job(project_id, queued.id, owner, db)
                assert first.status == "running" and first.cancel_requested_at
            async with sessions() as db:
                second = await routes.cancel_job(project_id, queued.id, owner, db)
                assert second.cancel_requested_at == first.cancel_requested_at
            release.set()
            await asyncio.wait_for(task, timeout=5)
            async with sessions() as db:
                saved = await routes.get_job(project_id, queued.id, owner, db)
                assert saved.status == "cancelled" and saved.finished_at
    main_loop = None
    asyncio.run(scenario())


def test_expired_lease_cleans_container_before_failing(tmp_path, monkeypatch):
    cleaned = []
    monkeypatch.setattr(worker, "_verify_container_cleanup", lambda name: cleaned.append(name))
    async def scenario():
        async with database(tmp_path, monkeypatch) as (sessions, owner, project_id, source):
            queued = await queue(sessions, owner, project_id, source)
            async with sessions() as db:
                job = await db.get(ProjectTestJob, queued.id)
                job.status = "running"
                job.worker_id = "lost-worker"
                job.started_at = datetime.now(timezone.utc) - timedelta(minutes=2)
                job.lease_expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
                await db.commit()
            assert await worker.recover_expired() is True
            assert cleaned == [worker._container_name(queued.id)]
            async with sessions() as db:
                saved = await routes.get_job(project_id, queued.id, owner, db)
                assert saved.status == "error" and saved.finished_at
    asyncio.run(scenario())


def test_cleanup_failure_preserves_job_for_recovery(tmp_path, monkeypatch):
    from app.services.test_execution.project_runner import ProjectTestCleanupUnverified
    from app.services.test_execution.sandbox import SandboxCleanupError
    def execute(**kwargs):
        raise ProjectTestCleanupUnverified("cleanup failed")
    def fail(_):
        raise SandboxCleanupError("engine unavailable")
    monkeypatch.setattr(worker, "execute_project_tests", execute)
    monkeypatch.setattr(worker, "_verify_container_cleanup", fail)

    async def scenario():
        async with database(tmp_path, monkeypatch) as (sessions, owner, project_id, source):
            job = await queue(sessions, owner, project_id, source)
            assert await worker.process_once("worker-local") is True
            async with sessions() as db:
                saved = await routes.get_job(project_id, job.id, owner, db)
                assert saved.status == "running" and saved.finished_at is None
                assert saved.lease_expires_at is not None
            assert await worker.process_once("worker-local") is False
            monkeypatch.setattr(worker, "_verify_container_cleanup", lambda _: None)
            assert await worker.process_once("worker-local") is True
            async with sessions() as db:
                saved = await routes.get_job(project_id, job.id, owner, db)
                assert saved.status == "error" and saved.finished_at is not None
    asyncio.run(scenario())


def test_active_job_blocks_project_removal(tmp_path, monkeypatch):
    import pytest
    from fastapi import HTTPException
    from app.api.v1.routes import projects as project_routes
    async def scenario():
        async with database(tmp_path, monkeypatch) as (sessions, owner, project_id, source):
            queued = await queue(sessions, owner, project_id, source)
            async with sessions() as db:
                with pytest.raises(HTTPException) as exc:
                    await project_routes._require_no_active_tests(db, owner.id, project_id)
                assert exc.value.status_code == 409
                with pytest.raises(HTTPException) as deletion:
                    await project_routes.delete_project(project_id, SimpleNamespace(), owner, db)
                assert deletion.value.status_code == 409
                with pytest.raises(HTTPException) as archival:
                    await project_routes.update_project(project_id, project_routes.ProjectUpdateRequest(archive=True), owner, db)
                assert archival.value.status_code == 409
                await routes.cancel_job(project_id, queued.id, owner, db)
                await project_routes._require_no_active_tests(db, owner.id, project_id)
    asyncio.run(scenario())


def test_expired_lease_stays_running_if_cleanup_cannot_be_verified(tmp_path, monkeypatch):
    from app.services.test_execution.sandbox import SandboxError

    def fail_cleanup(_):
        raise SandboxError("Docker unavailable")

    monkeypatch.setattr(worker, "_verify_container_cleanup", fail_cleanup)

    async def scenario():
        async with database(tmp_path, monkeypatch) as (sessions, owner, project_id, source):
            queued = await queue(sessions, owner, project_id, source)
            async with sessions() as db:
                job = await db.get(ProjectTestJob, queued.id)
                job.status = "running"
                job.worker_id = "lost-worker"
                job.lease_expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
                await db.commit()
            assert await worker.recover_expired() is False
            async with sessions() as db:
                saved = await routes.get_job(project_id, queued.id, owner, db)
                assert saved.status == "running" and saved.finished_at is None
                assert saved.phase == "cleanup_blocked"
    asyncio.run(scenario())


def test_tl09_expired_worker_cannot_renew_lease(tmp_path, monkeypatch):
    import pytest

    async def scenario():
        async with database(tmp_path, monkeypatch) as (sessions, owner, project_id, source):
            queued = await queue(sessions, owner, project_id, source)
            assert await worker.claim_job("late-worker") == queued.id
            expired = datetime.now(timezone.utc) - timedelta(minutes=1)
            async with sessions() as db:
                job = await db.get(ProjectTestJob, queued.id)
                job.lease_expires_at = expired
                await db.commit()
            with pytest.raises(RuntimeError, match="lease was lost"):
                await worker._tick(queued.id, "late-worker")
            async with sessions() as db:
                saved = await db.get(ProjectTestJob, queued.id)
                assert saved.status == "running"
                assert saved.lease_expires_at.replace(tzinfo=timezone.utc) == expired
            cleaned = []
            monkeypatch.setattr(worker, "_verify_container_cleanup", cleaned.append)
            assert await worker.recover_expired() is True
            assert cleaned == [worker._container_name(queued.id)]
            async with sessions() as db:
                saved = await db.get(ProjectTestJob, queued.id)
                assert saved.status == "error"
                assert saved.finished_at is not None
    asyncio.run(scenario())


def test_tl09_expired_worker_cannot_publish_result(tmp_path, monkeypatch):
    async def scenario():
        async with database(tmp_path, monkeypatch) as (sessions, owner, project_id, source):
            queued = await queue(sessions, owner, project_id, source)
            assert await worker.claim_job("late-worker") == queued.id
            async with sessions() as db:
                job = await db.get(ProjectTestJob, queued.id)
                job.lease_expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
                await db.commit()
            result = SimpleNamespace(status="passed", exit_code=0, duration_ms=17,
                                     stdout="1 passed", stderr="", stdout_truncated=False,
                                     stderr_truncated=False)
            await worker._finish(queued.id, "late-worker", result)
            async with sessions() as db:
                saved = await db.get(ProjectTestJob, queued.id)
                assert saved.status == "running"
                assert saved.finished_at is None
                assert saved.exit_code is None
            cleaned = []
            monkeypatch.setattr(worker, "_verify_container_cleanup", cleaned.append)
            assert await worker.recover_expired() is True
            assert cleaned == [worker._container_name(queued.id)]
            async with sessions() as db:
                saved = await db.get(ProjectTestJob, queued.id)
                assert saved.status == "error"
                assert saved.exit_code is None
    asyncio.run(scenario())
