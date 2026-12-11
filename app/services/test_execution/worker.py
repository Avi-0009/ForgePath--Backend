"""Dedicated, single-slot worker for approved project snapshot tests.

Run separately from FastAPI. The worker alone needs access to a Docker engine.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from sqlalchemy import or_, select, update

from app.core.config import settings
from app.db.session import SessionLocal
from app.models.project import Project
from app.models.project_test_job import ProjectTestJob, TestWorkerSlot
from app.services.project_snapshots import read_snapshot_manifest
from app.services.test_execution.candidate import CandidateChanged, CandidateIdentity, resolve_candidate
from app.services.test_execution.project_runner import (
    ProjectSnapshotChanged, ProjectTestConfigurationError,
    ProjectTestCleanupUnverified, ProjectTestUnavailable, execute_project_tests,
)
from app.services.test_execution.sandbox import MAX_OUTPUT_BYTES, SandboxError, _verify_container_cleanup

logger = logging.getLogger(__name__)
LEASE_SECONDS = 30
POLL_SECONDS = 2
HEARTBEAT_SECONDS = 5


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _lease_expired(expires_at: datetime | None, now: datetime) -> bool:
    """A missing or elapsed lease cannot authorize a worker mutation."""
    if expires_at is None:
        return True
    # SQLite's test fixture returns naive UTC timestamps. PostgreSQL returns
    # timezone-aware values from the timezone-enabled column.
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at <= now


def _container_name(job_id: UUID) -> str:
    return f"forgepath-job-{job_id.hex}"


def _bounded_output(value: str) -> tuple[str, bool]:
    encoded = value.encode("utf-8")
    if len(encoded) <= MAX_OUTPUT_BYTES:
        return value, False
    return encoded[:MAX_OUTPUT_BYTES].decode("utf-8", errors="ignore"), True


async def recover_expired() -> bool:
    """Fail an abandoned run only after its sandbox container is gone."""
    async with SessionLocal() as db:
        job = (await db.execute(select(ProjectTestJob).where(
            ProjectTestJob.status == "running",
            or_(ProjectTestJob.lease_expires_at.is_(None), ProjectTestJob.lease_expires_at <= _now()),
        ).order_by(ProjectTestJob.started_at).with_for_update(skip_locked=True).limit(1))).scalar_one_or_none()
        if job is None:
            return False
        try:
            await asyncio.to_thread(_verify_container_cleanup, _container_name(job.id))
        except SandboxError:
            logger.exception("Could not verify cleanup for expired test job %s", job.id)
            job.cleanup_blocked_at = job.cleanup_blocked_at or _now()
            await db.commit()
            return False
        job.status = "cancelled" if job.cancel_requested_at is not None else "error"
        job.error_message = None if job.cancel_requested_at is not None else (
            "Worker stopped before the test result was saved. Submit a new approval to retry."
        )
        job.finished_at = _now()
        job.lease_expires_at = None
        await db.commit()
        return True


async def claim_job(worker_id: str) -> UUID | None:
    async with SessionLocal() as db:
        # Serialize the capacity check and claim in one short write transaction.
        # UPDATE also takes a write lock on SQLite, where FOR UPDATE is ignored.
        locked = await db.execute(update(TestWorkerSlot).where(TestWorkerSlot.id == 1).values(id=1))
        if locked.rowcount != 1:
            raise RuntimeError("Test Lab worker slot is missing. Check the database migration.")
        if await db.scalar(select(ProjectTestJob.id).where(ProjectTestJob.status == "running").limit(1)):
            return None
        job = (await db.execute(select(ProjectTestJob).join(
            Project, Project.id == ProjectTestJob.project_id,
        ).where(
            ProjectTestJob.status == "queued", Project.user_id == ProjectTestJob.user_id,
        ).order_by(ProjectTestJob.created_at, ProjectTestJob.id)
            .with_for_update(of=ProjectTestJob, skip_locked=True).limit(1))).scalar_one_or_none()
        if job is None:
            return None
        if job.cancel_requested_at is not None:
            job.status = "cancelled"
            job.finished_at = _now()
        else:
            job.status = "running"
            if job.execution_target == "proposed_patch":
                job.candidate_claimed = True
            job.started_at = _now()
            job.worker_id = worker_id
            job.lease_expires_at = _now() + timedelta(seconds=LEASE_SECONDS)
        await db.commit()
        return job.id if job.status == "running" else None


async def _tick(job_id: UUID, worker_id: str) -> bool:
    async with SessionLocal() as db:
        job = (await db.execute(select(ProjectTestJob).where(
            ProjectTestJob.id == job_id, ProjectTestJob.worker_id == worker_id,
            ProjectTestJob.status == "running",
        ).with_for_update())).scalar_one_or_none()
        now = _now()
        if (job is None or job.cleanup_blocked_at is not None
                or _lease_expired(job.lease_expires_at, now)):
            raise RuntimeError("Test job lease was lost.")
        job.lease_expires_at = now + timedelta(seconds=LEASE_SECONDS)
        cancelled = job.cancel_requested_at is not None
        await db.commit()
        return cancelled


async def _finish(job_id: UUID, worker_id: str, result=None, *, status: str | None = None,
                  message: str | None = None) -> None:
    async with SessionLocal() as db:
        job = (await db.execute(select(ProjectTestJob).where(
            ProjectTestJob.id == job_id, ProjectTestJob.worker_id == worker_id,
            ProjectTestJob.status == "running",
        ).with_for_update())).scalar_one_or_none()
        now = _now()
        if (job is None or job.cleanup_blocked_at is not None
                or _lease_expired(job.lease_expires_at, now)):
            return
        job.status = "cancelled" if job.cancel_requested_at is not None else (status or result.status)
        job.finished_at = now
        job.lease_expires_at = None
        if result is not None:
            stdout, stdout_cut = _bounded_output(result.stdout)
            stderr, stderr_cut = _bounded_output(result.stderr)
            job.exit_code = result.exit_code
            job.duration_ms = result.duration_ms
            job.stdout = stdout
            job.stderr = stderr
            job.stdout_truncated = result.stdout_truncated or stdout_cut
            job.stderr_truncated = result.stderr_truncated or stderr_cut
        job.error_message = message
        await db.commit()


async def _mark_cleanup_pending(job_id: UUID, worker_id: str) -> None:
    """Keep the active record and make it eligible for recovery immediately."""
    async with SessionLocal() as db:
        job = (await db.execute(select(ProjectTestJob).where(
            ProjectTestJob.id == job_id, ProjectTestJob.worker_id == worker_id,
            ProjectTestJob.status == "running",
        ).with_for_update())).scalar_one_or_none()
        if job is not None:
            job.lease_expires_at = _now() - timedelta(seconds=1)
            job.error_message = "Waiting for verified sandbox cleanup."
            job.cleanup_blocked_at = _now()
            await db.commit()


async def process_once(worker_id: str | None = None) -> bool:
    """Recover one abandoned run or execute one approved job."""
    if await recover_expired():
        return True
    worker_id = worker_id or uuid4().hex
    job_id = await claim_job(worker_id)
    if job_id is None:
        return False
    async with SessionLocal() as db:
        job = (await db.execute(select(ProjectTestJob).where(ProjectTestJob.id == job_id))).scalar_one()
        user_id, project_id = job.user_id, job.project_id
        snapshot_id, sha = job.snapshot_id, job.snapshot_sha256
        runner, timeout = job.runner, job.timeout_seconds
        target, candidate_data = job.execution_target, job.candidate

    try:
        if runner not in settings.project_test_allowed_runners:
            raise ProjectTestConfigurationError("This test runner is unavailable on this worker.")
        async with SessionLocal() as db:
            project = await db.scalar(select(Project.id).where(
                Project.id == project_id, Project.user_id == user_id,
                Project.status == "ready",
            ))
        manifest = await asyncio.to_thread(read_snapshot_manifest, user_id, project_id)
        if project is None or manifest is None or (manifest.snapshot_id, manifest.sha256) != (snapshot_id, sha):
            await _finish(job_id, worker_id, status="stale",
                          message="The approved project snapshot is no longer active.")
            return True

        loop = asyncio.get_running_loop()
        cancelled = False

        def heartbeat() -> None:
            nonlocal cancelled
            cancelled = asyncio.run_coroutine_threadsafe(_tick(job_id, worker_id), loop).result(timeout=10)

        cancelled = await _tick(job_id, worker_id)  # Observe cancellation before staging.
        if cancelled:
            await _finish(job_id, worker_id, status="cancelled")
            return True
        candidate_options = {}
        if target == "proposed_patch":
            identity = CandidateIdentity.model_validate(candidate_data)
            async with SessionLocal() as db:
                candidate = await resolve_candidate(db, user_id, project_id, snapshot_id, identity)
            # The resolution may take time; recheck the lease and cancellation before staging.
            cancelled = await _tick(job_id, worker_id)
            if cancelled:
                await _finish(job_id, worker_id, status="cancelled")
                return True
            candidate_options["candidate"] = candidate
        elif target != "saved_snapshot":
            raise CandidateChanged("Unsupported execution target.")
        result = await asyncio.to_thread(
            execute_project_tests, user_id=user_id, project_id=project_id,
            expected_snapshot_id=snapshot_id, expected_snapshot_sha256=sha,
            runner=runner, timeout_seconds=timeout,
            streamed=True, container_name=_container_name(job_id),
            should_cancel=lambda: cancelled, heartbeat=heartbeat, **candidate_options,
        )
        await _finish(job_id, worker_id, result)
    except CandidateChanged:
        await _finish(job_id, worker_id, status="stale",
                      message="The selected patch or snapshot is no longer eligible or intact.")
    except ProjectSnapshotChanged:
        await _finish(job_id, worker_id, status="stale",
                      message="The approved project snapshot is no longer active.")
    except ProjectTestConfigurationError as exc:
        await _finish(job_id, worker_id, status="error", message=str(exc))
    except ProjectTestCleanupUnverified:
        logger.warning("Cleanup remains unverified for job %s", job_id)
        await _mark_cleanup_pending(job_id, worker_id)
    except ProjectTestUnavailable:
        await _finish(job_id, worker_id, status="error",
                      message="Snapshot storage or the isolated test runtime is unavailable.")
    except Exception:
        logger.exception("Project test job %s failed", job_id)
        await _finish(job_id, worker_id, status="error", message="Test worker failed safely.")
    return True


async def report_availability() -> None:
    while True:
        try:
            async with SessionLocal() as db:
                result = await db.execute(update(TestWorkerSlot).where(TestWorkerSlot.id == 1)
                                          .values(last_heartbeat_at=_now()))
                if result.rowcount != 1:
                    raise RuntimeError("Test Lab worker slot is missing.")
                await db.commit()
        except Exception:
            logger.exception("Could not persist Test Lab heartbeat")
        await asyncio.sleep(HEARTBEAT_SECONDS)


async def _consume() -> None:
    worker_id = uuid4().hex
    while True:
        try:
            if not await process_once(worker_id):
                await asyncio.sleep(POLL_SECONDS)
        except Exception:
            logger.exception("Test worker iteration failed")
            await asyncio.sleep(POLL_SECONDS)


async def run_forever() -> None:
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(report_availability())
        tasks.create_task(_consume())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_forever())
