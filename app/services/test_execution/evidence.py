"""Read-only evidence for the exact identity of an eligible single-file proposal.

A result is not approval, an attestation about all tests, or proof that a fix
is correct. The latest matching attempt wins, including inconclusive attempts.
"""
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.project_test_job import ProjectTestJob
from app.services.test_execution.candidate import CandidateIdentity

EvidenceState = Literal["not_tested", "pending", "passed", "failed", "inconclusive"]


class EvidenceAttempt(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    runner: Literal["pytest", "npm", "go"]
    timeout_seconds: int
    status: Literal["queued", "running", "passed", "failed", "timed_out", "error", "cancelled", "stale"]
    phase: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    exit_code: int | None
    duration_ms: int | None
    stdout_truncated: bool
    stderr_truncated: bool


class PatchEvidence(BaseModel):
    project_id: UUID
    snapshot_id: UUID
    candidate: CandidateIdentity
    state: EvidenceState
    latest_attempt: EvidenceAttempt | None
    verified_at: datetime


def evidence_state(job: ProjectTestJob | None) -> EvidenceState:
    if job is None:
        return "not_tested"
    if job.status in ("queued", "running"):
        return "pending" if job.phase in ("queued", "running") else "inconclusive"
    if (
        job.status not in ("passed", "failed") or not job.candidate_claimed
        or not job.worker_id or job.started_at is None or job.finished_at is None
        or job.lease_expires_at is not None or job.cleanup_blocked_at is not None
        or job.cancel_requested_at is not None or job.duration_ms is None or job.duration_ms < 0
        or job.exit_code is None or (job.status == "passed") != (job.exit_code == 0)
    ):
        return "inconclusive"
    return "passed" if job.status == "passed" else "failed"


def matching_attempt_query(owner: UUID, project_id: UUID, snapshot_id: UUID,
                           identity: CandidateIdentity):
    job = ProjectTestJob
    return select(job).where(
        job.user_id == owner, job.project_id == project_id,
        job.snapshot_id == snapshot_id, job.snapshot_sha256 == identity.snapshot_sha256,
        job.execution_target == "proposed_patch", job.candidate_task_id == identity.task_id,
        job.candidate_relative_path == identity.relative_path,
        job.candidate_original_sha256 == identity.original_sha256,
        job.candidate_proposed_sha256 == identity.proposed_sha256,
    ).order_by(job.created_at.desc(), job.id.desc()).limit(1)


async def latest_matching_attempt(db: AsyncSession, owner: UUID, project_id: UUID,
                                  snapshot_id: UUID, identity: CandidateIdentity) -> ProjectTestJob | None:
    return (await db.scalars(matching_attempt_query(owner, project_id, snapshot_id, identity))).one_or_none()


async def prior_saved_snapshot_attempt(db: AsyncSession, candidate: ProjectTestJob) -> ProjectTestJob | None:
    job = ProjectTestJob
    return (await db.scalars(select(job).where(
        job.user_id == candidate.user_id, job.project_id == candidate.project_id,
        job.execution_target == "saved_snapshot", job.snapshot_id == candidate.snapshot_id,
        job.snapshot_sha256 == candidate.snapshot_sha256, job.runner == candidate.runner,
        job.timeout_seconds == candidate.timeout_seconds, job.created_at < candidate.created_at,
    ).order_by(job.created_at.desc(), job.id.desc()).limit(1))).one_or_none()


def build_evidence(project_id: UUID, snapshot_id: UUID, identity: CandidateIdentity,
                   job: ProjectTestJob | None) -> PatchEvidence:
    return PatchEvidence(project_id=project_id, snapshot_id=snapshot_id, candidate=identity,
                         state=evidence_state(job),
                         latest_attempt=EvidenceAttempt.model_validate(job) if job is not None else None,
                         verified_at=datetime.now(timezone.utc))
