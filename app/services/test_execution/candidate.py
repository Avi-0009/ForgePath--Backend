"""Resolve a persisted, owner-scoped patch and overlay it only on a test copy."""
from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only

from app.models.project_review import ProjectReview
from app.models.project_review_task import ProjectReviewTask
from app.schemas.task_planning import TaskPlanningResponse
from app.services.code_patch import verified_candidate_patch
from app.services.project_snapshots import (
    SnapshotConfigurationError, SnapshotValidationError, SourceSnapshot,
    prepare_snapshot, read_snapshot_manifest, read_snapshot_sources,
)


class CandidateIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    task_id: UUID
    relative_path: str = Field(min_length=1, max_length=1024)
    snapshot_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    original_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    proposed_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class CandidateChanged(Exception):
    """The explicitly selected candidate is no longer eligible or intact."""


@dataclass(frozen=True, slots=True)
class ResolvedCandidate:
    identity: CandidateIdentity
    proposed_code: str


def overlay_candidate(files: dict[str, str], candidate: ResolvedCandidate) -> dict[str, str]:
    """Return a fresh mapping; never write or mutate the stored snapshot."""
    identity = candidate.identity
    source = files.get(identity.relative_path)
    if (
        source is None
        or hashlib.sha256(source.encode("utf-8")).hexdigest() != identity.original_sha256
        or hashlib.sha256(candidate.proposed_code.encode("utf-8")).hexdigest() != identity.proposed_sha256
        or source == candidate.proposed_code
    ):
        raise CandidateChanged("The selected patch content changed.")
    overlay = {**files, identity.relative_path: candidate.proposed_code}
    # Apply the existing file/path/byte/credential limits to the entire test copy.
    try:
        prepare_snapshot(SourceSnapshot(files=[
            {"relative_path": path, "content": content} for path, content in overlay.items()
        ]))
    except (SnapshotValidationError, ValueError, UnicodeError) as exc:
        raise CandidateChanged("The proposed test copy failed source validation.") from exc
    return overlay


async def resolve_candidate(db: AsyncSession, owner: UUID, project_id: UUID,
                            snapshot_id: UUID, identity: CandidateIdentity) -> ResolvedCandidate:
    """Repeat TL02 eligibility and integrity checks at submission AND claim."""
    task = ProjectReviewTask
    row = (await db.scalars(select(task).options(load_only(task.id, task.path, task.plan, task.patch, raiseload=True))
        .join(ProjectReview, ProjectReview.id == task.review_id).where(
        task.id == identity.task_id, task.user_id == owner,
        task.project_id == project_id, task.snapshot_id == snapshot_id,
        ProjectReview.user_id == owner, ProjectReview.project_id == project_id,
        ProjectReview.snapshot_id == snapshot_id, task.status == "approved",
        task.planning_status == "ready", task.plan_decision == "approved",
        task.patch_status.in_(("ready", "approved")), task.patch_error.is_(None),
        task.patch_token.is_(None), task.applied_snapshot_id.is_(None), task.applied_at.is_(None),
    ))).one_or_none()
    if row is None or row.path != identity.relative_path or not isinstance(row.plan, dict) or not row.plan.get("plan_id"):
        raise CandidateChanged("The selected patch is no longer eligible.")
    try:
        TaskPlanningResponse.model_validate(row.plan)
        manifest = await asyncio.to_thread(read_snapshot_manifest, owner, project_id, read_only=True)
        if manifest is None or (manifest.snapshot_id, manifest.sha256) != (snapshot_id, identity.snapshot_sha256):
            raise CandidateChanged("The selected snapshot changed.")
        sources = await asyncio.to_thread(read_snapshot_sources, owner, project_id, snapshot_id, read_only=True)
        files = dict(sources)
        if not files or len(files) != len(sources) or row.path not in files:
            raise CandidateChanged("The selected source is unavailable.")
        patch = await asyncio.to_thread(verified_candidate_patch, row.path, files[row.path], row.patch)
        if patch is None or (patch.original_sha256, patch.proposed_sha256) != (identity.original_sha256, identity.proposed_sha256):
            raise CandidateChanged("The selected patch content changed.")
        candidate = ResolvedCandidate(identity, patch.proposed_code)
        await asyncio.to_thread(overlay_candidate, files, candidate)
        if await asyncio.to_thread(read_snapshot_manifest, owner, project_id, read_only=True) != manifest:
            raise CandidateChanged("The selected snapshot changed.")
        return candidate
    except (SnapshotConfigurationError, SnapshotValidationError, OSError, ValueError, KeyError) as exc:
        raise CandidateChanged("The selected patch or snapshot could not be verified.") from exc
