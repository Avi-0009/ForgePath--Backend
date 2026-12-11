"""User-scoped read-only initial review jobs for uploaded project snapshots."""
from __future__ import annotations

import asyncio
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user
from app.core.config import settings
from app.db.session import get_db
from app.models.project import Project
from app.models.project_review import ProjectReview
from app.models.user import User
from app.models.user_ai_configuration import UserAIConfiguration
from app.services.auth_rate_limit import RateLimitPolicy, consume_rate_limit
from app.services.project_review_agent import MAX_AI_CALLS, MAX_OUTPUT_TOKENS_PER_CALL
from app.services.project_snapshots import SnapshotConfigurationError, read_snapshot_manifest
from app.services.project_review_jobs import expire_reviews, lock_hosted_review_queue, uses_hosted_review_policy
from app.services.project_review_readiness import hosted_worker_ready


router = APIRouter(prefix="/projects", tags=["Project Reviews"])


def _result(review: ProjectReview) -> dict:
    return {
        "id": str(review.id),
        "project_id": str(review.project_id),
        "snapshot_id": str(review.snapshot_id),
        "status": review.status,
        "files_scanned": review.files_scanned,
        "files_reviewed": review.files_reviewed,
        "ai_calls": review.ai_calls,
        "max_ai_calls": MAX_AI_CALLS,
        "max_output_tokens_per_call": MAX_OUTPUT_TOKENS_PER_CALL,
        "result_text": review.result_text,
        "findings": review.findings or [],
        "error_message": review.error_message,
    }


@router.post("/{project_id}/reviews", status_code=202)
async def start_project_review(
    project_id: UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    """Queue one bounded review per user, reusing same-snapshot results."""
    hosted = uses_hosted_review_policy()
    if hosted:
        await lock_hosted_review_queue(db)
    # Serialize concurrent requests from the same user across projects.
    await db.execute(select(User).where(User.id == user.id).with_for_update())
    result = await db.execute(select(Project).where(Project.id == project_id, Project.user_id == user.id).with_for_update())
    project = result.scalar_one_or_none()
    if project is None or project.status != "ready":
        raise HTTPException(404, "Ready project not found")
    try:
        snapshot = await asyncio.to_thread(read_snapshot_manifest, user.id, project_id)
    except (SnapshotConfigurationError, OSError, ValueError, KeyError):
        raise HTTPException(503, "Project snapshot unavailable") from None
    if snapshot is None:
        raise HTTPException(409, "Upload a source snapshot before reviewing")

    await expire_reviews(db, None if hosted else user.id)

    previous = await db.execute(
        select(ProjectReview)
        .where(ProjectReview.project_id == project_id, ProjectReview.user_id == user.id,
               ProjectReview.snapshot_id == snapshot.snapshot_id)
        .order_by(ProjectReview.created_at.desc())
        .limit(1)
    )
    existing = previous.scalar_one_or_none()
    if existing and existing.status in {"running", "completed", "partial"}:
        await db.commit()
        return _result(existing)

    if not settings.project_review_submissions_enabled:
        raise HTTPException(503, "Initial project reviews are unavailable on this deployment.")
    if existing and existing.status == "queued":
        await db.commit()
        return _result(existing)

    if hosted:
        if not hosted_worker_ready():
            raise HTTPException(503, "The hosted review worker is not ready. Try again shortly.")
        provider = await db.scalar(select(UserAIConfiguration.provider).where(UserAIConfiguration.user_id == user.id))
        if provider != "openai":
            raise HTTPException(409, "Configure a personal OpenAI provider before submitting a hosted review.")

    scope = () if hosted else (ProjectReview.user_id == user.id,)
    other = await db.execute(
        select(ProjectReview.id).where(*scope,
            ProjectReview.status.in_(["queued", "running"])).limit(1)
    )
    if other.scalar_one_or_none() is not None:
        detail = "Another hosted review is already active" if hosted else "Another review is already running for this account"
        raise HTTPException(409, detail)

    if settings.forgepath_public_registration_enabled:
        hourly_limit = settings.forgepath_public_review_hourly_limit
        if hourly_limit is None:
            raise HTTPException(503, "Hosted review request protection is temporarily unavailable.")
        policy = RateLimitPolicy("public_initial_review", hourly_limit, 3600)
        retry_after = await consume_rate_limit(db, policy, str(user.id), commit=False)
        if retry_after is not None:
            raise HTTPException(429, "Review limit reached. Try again later.",
                                headers={"Retry-After": str(retry_after)})

    review = ProjectReview(
        user_id=user.id,
        project_id=project_id,
        snapshot_id=snapshot.snapshot_id,
        status="queued",
        lease_token=None,
        lease_expires_at=None,
    )
    db.add(review)
    await db.commit()
    await db.refresh(review)
    return _result(review)


@router.get("/{project_id}/reviews/latest")
async def latest_project_review(
    project_id: UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict | None :
    owner = await db.execute(select(Project.id).where(Project.id == project_id, Project.user_id == user.id))
    if owner.scalar_one_or_none() is None:
        raise HTTPException(404, "Project not found")
    await expire_reviews(db, user.id)
    await db.commit()
    result = await db.execute(
        select(ProjectReview).where(ProjectReview.project_id == project_id, ProjectReview.user_id == user.id)
        .order_by(ProjectReview.created_at.desc()).limit(1)
    )
    review = result.scalar_one_or_none()

    if review is None:
        return None

    return _result(review)
