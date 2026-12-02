"""Queue contracts only: execution belongs to a separate worker, never this router."""
import asyncio
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user
from app.db.session import get_db
from app.models.project import Project
from app.models.project_test_job import ProjectTestJob, TestWorkerSlot
from app.models.user import User
from app.services.project_snapshots import SnapshotConfigurationError, SnapshotValidationError, read_snapshot_manifest

router = APIRouter(prefix="/projects", tags=["Project Test Jobs"])


class SubmitTestJob(BaseModel):
    model_config = ConfigDict(extra="forbid")
    execution_target: Literal["saved_snapshot"] = "saved_snapshot"
    request_id: UUID
    expected_snapshot_id: UUID
    runner: Literal["pytest", "npm", "go"]
    timeout_seconds: int = Field(default=120, ge=1, le=600)
    approval: Literal["run"]


class TestJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    execution_target: Literal["saved_snapshot"] = "saved_snapshot"
    id: UUID
    project_id: UUID
    snapshot_id: UUID
    runner: Literal["pytest", "npm", "go"]
    timeout_seconds: int
    status: Literal["queued", "running", "passed", "failed", "timed_out", "error", "cancelled", "stale"]
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    cancel_requested_at: datetime | None
    exit_code: int | None
    duration_ms: int | None
    stdout: str | None
    stderr: str | None
    stdout_truncated: bool
    stderr_truncated: bool
    error_message: str | None
    phase: Literal["queued", "running", "cancelling", "cleanup_blocked", "awaiting_recovery",
                   "passed", "failed", "timed_out", "error", "cancelled", "stale"]
    queue_wait_ms: int


class WorkerStatus(BaseModel):
    availability: Literal["online", "offline", "unknown"]
    last_heartbeat_at: datetime | None


@router.get("/{project_id}/tests/worker-status", response_model=WorkerStatus)
async def worker_status(project_id: UUID, user: Annotated[User, Depends(get_current_user)],
                        db: Annotated[AsyncSession, Depends(get_db)]):
    await owned_project(db, user.id, project_id)
    last = await db.scalar(select(TestWorkerSlot.last_heartbeat_at).where(TestWorkerSlot.id == 1))
    if last is None:
        return WorkerStatus(availability="unknown", last_heartbeat_at=None)
    last = last if last.tzinfo else last.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - last).total_seconds()
    return WorkerStatus(availability="online" if age < 20 else "offline", last_heartbeat_at=last)


async def owned_project(db, owner, project_id, *, lock=False):
    query = select(Project).where(Project.id == project_id, Project.user_id == owner)
    if lock:
        query = query.with_for_update()
    project = (await db.execute(query)).scalar_one_or_none()
    if project is None:
        raise HTTPException(404, "Project not found.")
    return project


def owned_jobs(owner, project_id):
    return select(ProjectTestJob).where(ProjectTestJob.user_id == owner, ProjectTestJob.project_id == project_id)


async def current_manifest(owner, project_id):
    try:
        return await asyncio.to_thread(read_snapshot_manifest, owner, project_id)
    except (SnapshotConfigurationError, SnapshotValidationError, OSError, ValueError, KeyError):
        raise HTTPException(503, "Private project snapshot storage is unavailable.") from None


@router.post("/{project_id}/tests/jobs", response_model=TestJobResponse, status_code=202)
async def submit_job(project_id: UUID, payload: SubmitTestJob,
                     user: Annotated[User, Depends(get_current_user)],
                     db: Annotated[AsyncSession, Depends(get_db)]):
    # Serialize with snapshot uploads and other submissions for this project.
    project = await owned_project(db, user.id, project_id, lock=True)
    previous = (await db.execute(owned_jobs(user.id, project_id).where(
        ProjectTestJob.request_id == payload.request_id))).scalar_one_or_none()
    if previous is not None:
        if (previous.snapshot_id, previous.runner, previous.timeout_seconds) != (
            payload.expected_snapshot_id, payload.runner, payload.timeout_seconds
        ):
            raise HTTPException(409, "This request ID was already used with different execution settings.")
        return previous
    if project.status != "ready":
        raise HTTPException(409, "Project is not ready for execution.")
    manifest = await current_manifest(user.id, project_id)
    if manifest is None or manifest.snapshot_id != payload.expected_snapshot_id:
        raise HTTPException(409, "Project snapshot changed. Refresh and approve again.")
    active = (await db.execute(owned_jobs(user.id, project_id).where(
        ProjectTestJob.status.in_(["queued", "running"])))).scalar_one_or_none()
    if active is not None:
        if active.status == "queued" and active.snapshot_id != manifest.snapshot_id:
            active.status = "stale"
            active.finished_at = datetime.now(timezone.utc)
            await db.flush()
        else:
            raise HTTPException(409, "This project already has a queued or running test job. Open its history.")
    job = ProjectTestJob(user_id=user.id, project_id=project_id, request_id=payload.request_id,
                         snapshot_id=manifest.snapshot_id, snapshot_sha256=manifest.sha256,
                         runner=payload.runner, timeout_seconds=payload.timeout_seconds)
    db.add(job)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(409, "A test job was submitted concurrently. Refresh the history before retrying.") from None
    await db.refresh(job)
    return job


@router.get("/{project_id}/tests/jobs", response_model=list[TestJobResponse])
async def list_jobs(project_id: UUID, user: Annotated[User, Depends(get_current_user)],
                    db: Annotated[AsyncSession, Depends(get_db)],
                    limit: Annotated[int, Query(ge=1, le=100)] = 25,
                    offset: Annotated[int, Query(ge=0)] = 0):
    await owned_project(db, user.id, project_id)
    return (await db.execute(owned_jobs(user.id, project_id).order_by(
        ProjectTestJob.created_at.desc(), ProjectTestJob.id.desc()).offset(offset).limit(limit))).scalars().all()


@router.get("/{project_id}/tests/jobs/{job_id}", response_model=TestJobResponse)
async def get_job(project_id: UUID, job_id: UUID, user: Annotated[User, Depends(get_current_user)],
                  db: Annotated[AsyncSession, Depends(get_db)]):
    await owned_project(db, user.id, project_id)
    job = (await db.execute(owned_jobs(user.id, project_id).where(ProjectTestJob.id == job_id))).scalar_one_or_none()
    if job is None:
        raise HTTPException(404, "Test job not found.")
    return job


@router.post("/{project_id}/tests/jobs/{job_id}/cancel", response_model=TestJobResponse)
async def cancel_job(project_id: UUID, job_id: UUID, user: Annotated[User, Depends(get_current_user)],
                     db: Annotated[AsyncSession, Depends(get_db)]):
    await owned_project(db, user.id, project_id, lock=True)
    job = (await db.execute(owned_jobs(user.id, project_id).where(
        ProjectTestJob.id == job_id).with_for_update())).scalar_one_or_none()
    if job is None:
        raise HTTPException(404, "Test job not found.")
    if job.status == "cancelled":
        return job
    if job.status == "running":
        if job.cancel_requested_at is None:
            job.cancel_requested_at = datetime.now(timezone.utc)
    elif job.status == "queued":
        job.status = "cancelled"
        job.finished_at = datetime.now(timezone.utc)
    else:
        raise HTTPException(409, "This test job has already finished.")
    await db.commit()
    await db.refresh(job)
    return job
