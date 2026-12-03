"""Queue contracts only: execution belongs to a separate worker, never this router."""
import asyncio
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user, get_current_user_with_usage_context
from app.core.ai_provider import AIProviderError, generate_completion
from app.core.config import settings
from app.core.ai_usage_context import ai_usage_context
from app.services.platform_quota import PlatformQuotaError
from app.services.test_execution.failure_investigation import (
    INSTRUCTIONS as INVESTIGATION_INSTRUCTIONS, InvestigationPreview, InvestigationRequest,
    InvestigationResult, InvestigationSelection, InvestigationUnavailable,
    canonical_context, validate_diagnosis,
)
from app.services.test_execution.investigation_loader import load_investigation
from app.services.test_execution.paid_request_guard import paid_test_ai_request
from app.services.test_execution.repair_contract import RepairRequest
from app.services.test_execution.repair_workflow import save_investigation, get_repair_state, generate_repair
from app.db.session import get_db
from app.models.project import Project
from app.models.project_test_job import ProjectTestJob, TestWorkerSlot
from app.models.user import User
from app.services.project_snapshots import SnapshotConfigurationError, SnapshotValidationError, read_snapshot_manifest

from app.services.test_execution.candidate import CandidateChanged, CandidateIdentity, resolve_candidate
from app.services.test_execution.evidence import PatchEvidence, build_evidence, latest_matching_attempt
from app.services.test_execution.result_analysis import JobAnalysis, build_analysis

router = APIRouter(prefix="/projects", tags=["Project Test Jobs"])


class SubmitTestJob(BaseModel):
    model_config = ConfigDict(extra="forbid")
    execution_target: Literal["saved_snapshot", "proposed_patch"] = "saved_snapshot"
    candidate: CandidateIdentity | None = None
    request_id: UUID
    expected_snapshot_id: UUID
    runner: Literal["pytest", "npm", "go"]
    timeout_seconds: int = Field(default=120, ge=1, le=600)
    approval: Literal["run"]

    @model_validator(mode="after")
    def validate_target(self):
        if (self.execution_target == "proposed_patch") != (self.candidate is not None):
            raise ValueError("Proposed-patch execution requires exactly one candidate identity; snapshot execution forbids it.")
        return self


class TestJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    execution_target: Literal["saved_snapshot", "proposed_patch"] = "saved_snapshot"
    candidate: CandidateIdentity | None = None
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


@router.get("/{project_id}/tests/patch-evidence", response_model=PatchEvidence)
async def get_patch_evidence(
    project_id: UUID, user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)], response: Response,
    snapshot_id: UUID, task_id: UUID,
    relative_path: Annotated[str, Query(min_length=1, max_length=1024)],
    snapshot_sha256: Annotated[str, Query(pattern=r"^[a-f0-9]{64}$")],
    original_sha256: Annotated[str, Query(pattern=r"^[a-f0-9]{64}$")],
    proposed_sha256: Annotated[str, Query(pattern=r"^[a-f0-9]{64}$")],
):
    response.headers["Cache-Control"] = "no-store"
    project = await owned_project(db, user.id, project_id)
    if project.status != "ready":
        raise HTTPException(409, "Project is not ready for candidate evidence.")
    identity = CandidateIdentity(task_id=task_id, relative_path=relative_path,
        snapshot_sha256=snapshot_sha256, original_sha256=original_sha256, proposed_sha256=proposed_sha256)
    # Read only the latest owner-scoped exact attempt; revalidate the currently
    # eligible proposal after reading history so stale identities fail closed.
    attempt = await latest_matching_attempt(db, user.id, project_id, snapshot_id, identity)
    try:
        await resolve_candidate(db, user.id, project_id, snapshot_id, identity)
    except CandidateChanged:
        raise HTTPException(409, "The selected patch or snapshot is no longer eligible or intact. Refresh the proposal.",
                            headers={"Cache-Control": "no-store"}) from None
    return build_evidence(project_id, snapshot_id, identity, attempt)


@router.post("/{project_id}/tests/jobs", response_model=TestJobResponse, status_code=202)
async def submit_job(project_id: UUID, payload: SubmitTestJob,
                     user: Annotated[User, Depends(get_current_user)],
                     db: Annotated[AsyncSession, Depends(get_db)]):
    # Serialize with snapshot uploads and other submissions for this project.
    project = await owned_project(db, user.id, project_id, lock=True)
    previous = (await db.execute(owned_jobs(user.id, project_id).where(
        ProjectTestJob.request_id == payload.request_id))).scalar_one_or_none()
    if previous is not None:
        expected_candidate = payload.candidate.model_dump() if payload.candidate else None
        if (previous.snapshot_id, previous.runner, previous.timeout_seconds, previous.execution_target, previous.candidate) != (
            payload.expected_snapshot_id, payload.runner, payload.timeout_seconds, payload.execution_target, expected_candidate
        ):
            raise HTTPException(409, "This request ID was already used with different execution settings.")
        return previous
    if not settings.project_test_submissions_enabled:
        raise HTTPException(503, "Test Lab execution is unavailable on this deployment.")
    if project.status != "ready":
        raise HTTPException(409, "Project is not ready for execution.")
    manifest = await current_manifest(user.id, project_id)
    if manifest is None or manifest.snapshot_id != payload.expected_snapshot_id:
        raise HTTPException(409, "Project snapshot changed. Refresh and approve again.")
    candidate_fields = {}
    if payload.candidate is not None:
        if manifest.sha256 != payload.candidate.snapshot_sha256:
            raise HTTPException(409, "The selected snapshot changed. Select the candidate again.")
        try:
            await resolve_candidate(db, user.id, project_id, manifest.snapshot_id, payload.candidate)
        except CandidateChanged:
            raise HTTPException(409, "The selected patch is no longer eligible or intact. Refresh and select again.") from None
        candidate_fields = dict(candidate_task_id=payload.candidate.task_id,
                                candidate_relative_path=payload.candidate.relative_path,
                                candidate_original_sha256=payload.candidate.original_sha256,
                                candidate_proposed_sha256=payload.candidate.proposed_sha256)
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
                         runner=payload.runner, timeout_seconds=payload.timeout_seconds,
                         execution_target=payload.execution_target, **candidate_fields)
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


@router.get("/{project_id}/tests/jobs/{job_id}/analysis", response_model=JobAnalysis)
async def get_job_analysis(project_id: UUID, job_id: UUID,
                           user: Annotated[User, Depends(get_current_user)],
                           db: Annotated[AsyncSession, Depends(get_db)], response: Response):
    """Read historical output, never execute or modify a job or proposal."""
    response.headers["Cache-Control"] = "no-store"
    job = await get_job(project_id, job_id, user, db)
    baseline = None
    if job.execution_target == "proposed_patch":
        # Do not substitute a later run, a different proposal, or a prior passing
        # run when the most recent matching prior attempt was inconclusive.
        baseline = (await db.scalars(owned_jobs(user.id, project_id).where(
            ProjectTestJob.execution_target == "saved_snapshot",
            ProjectTestJob.snapshot_id == job.snapshot_id,
            ProjectTestJob.snapshot_sha256 == job.snapshot_sha256,
            ProjectTestJob.runner == job.runner,
            ProjectTestJob.timeout_seconds == job.timeout_seconds,
            ProjectTestJob.created_at < job.created_at,
        ).order_by(ProjectTestJob.created_at.desc(), ProjectTestJob.id.desc()).limit(1))).one_or_none()
    return build_analysis(job, baseline)


@router.post("/{project_id}/tests/jobs/{job_id}/investigation-preview", response_model=InvestigationPreview)
async def preview_test_investigation(project_id: UUID, job_id: UUID, payload: InvestigationSelection,
    user: Annotated[User, Depends(get_current_user)], db: Annotated[AsyncSession, Depends(get_db)], response: Response):
    """Prepare source excerpts for explicit consent; no AI or job changes."""
    response.headers["Cache-Control"] = "no-store"
    return await load_investigation(db, user.id, project_id, job_id, payload)


@router.post("/{project_id}/tests/jobs/{job_id}/investigation", response_model=InvestigationResult)
async def investigate_test_failure(project_id: UUID, job_id: UUID, payload: InvestigationRequest,
    user: Annotated[User, Depends(get_current_user_with_usage_context)],
    db: Annotated[AsyncSession, Depends(get_db)], response: Response):
    """One explicitly authorized AI request; no execution, patch or approval writes."""
    response.headers["Cache-Control"] = "no-store"
    owner = user.id
    await owned_project(db, owner, project_id)
    await db.rollback()
    async with paid_test_ai_request(db, owner, project_id) as verify_claim:
        selection = InvestigationSelection(failure_name=payload.failure_name, additional_paths=payload.additional_paths)
        preview = await load_investigation(db, owner, project_id, job_id, selection)
        if preview.context_sha256 != payload.context_sha256:
            raise HTTPException(409, "Investigation context changed. Preview it again before authorizing AI.")
        # Release the read transaction before waiting for the provider. Preserve only
        # immutable request-scoped data; AI configuration and usage attribution use contextvars.
        await db.rollback()
        await verify_claim()
        try:
            with ai_usage_context(operation="test_failure_investigation"):
                completion = await generate_completion(instructions=INVESTIGATION_INSTRUCTIONS,
                    prompt=canonical_context(preview.context), max_output_tokens=2000)
        except PlatformQuotaError:
            raise
        except AIProviderError:
            raise HTTPException(502, "The configured AI provider could not complete this investigation. No fallback was requested.") from None
        except Exception:
            raise HTTPException(502, "The AI investigation failed. Check provider configuration before authorizing another attempt.") from None
        try:
            diagnosis = validate_diagnosis(completion.text, preview.context)
        except InvestigationUnavailable as exc:
            raise HTTPException(502, str(exc)) from None
        await verify_claim()
        # Re-resolve in a fresh transaction; do not display a result for an obsolete
        # proposal. The provider request may already have consumed quota or incurred charges.
        current = await load_investigation(db, owner, project_id, job_id, selection)
        if current.context_sha256 != preview.context_sha256:
            raise HTTPException(409, "Investigation context changed during AI execution. Preview again; charges may have applied.")
        result = InvestigationResult(context_sha256=preview.context_sha256, project_id=project_id,
            job_id=job_id, snapshot_id=preview.context.snapshot_id, failure_name=payload.failure_name,
            provider=completion.provider, model_id=completion.model_id, api_model=completion.api_model,
            diagnosis=diagnosis)
        # Server-generated diagnosis only. The ready candidate's owner explicitly
        # authorized this request; retain it for a separately authorized repair.
        await verify_claim()
        await save_investigation(db, owner, preview, result)
        return result


@router.get("/{project_id}/tests/jobs/{job_id}/repair-state")
async def read_test_repair_state(project_id: UUID, job_id: UUID,
    user: Annotated[User, Depends(get_current_user)], db: Annotated[AsyncSession, Depends(get_db)], response: Response):
    """Owner-scoped saved investigation, revision history and exact approval evidence."""
    response.headers["Cache-Control"] = "no-store"
    return await get_repair_state(db, user.id, project_id, job_id)


@router.post("/{project_id}/tests/jobs/{job_id}/repair")
async def create_test_repair(project_id: UUID, job_id: UUID, payload: RepairRequest,
    user: Annotated[User, Depends(get_current_user_with_usage_context)], db: Annotated[AsyncSession, Depends(get_db)], response: Response):
    """Explicit provider request. Save an unapproved revision; never execute or apply it."""
    response.headers["Cache-Control"] = "no-store"
    return await generate_repair(db, user.id, project_id, job_id, payload)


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
