"""PostgreSQL queue and leases for bounded project-review attempts."""
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.project import Project
from app.models.project_review import ProjectReview

LEASE_SECONDS = 600
CALL_TIMEOUT_SECONDS = 240
INTERRUPTED_MESSAGE = "Review interrupted. Confirm a new review to retry; additional AI charges may apply."


async def expire_reviews(db: AsyncSession, user_id: UUID) -> None:
    """Release unpaid queued claims and stop expired paid attempts."""
    await db.execute(update(ProjectReview).where(
        ProjectReview.user_id == user_id,
        ProjectReview.status == "queued",
        ProjectReview.lease_token.is_not(None),
        or_(ProjectReview.lease_expires_at.is_(None), ProjectReview.lease_expires_at <= func.now()),
    ).values(lease_token=None, lease_expires_at=None))
    await db.execute(update(ProjectReview).where(
        ProjectReview.user_id == user_id,
        ProjectReview.status == "running",
        or_(ProjectReview.lease_expires_at.is_(None), ProjectReview.lease_expires_at <= func.now()),
    ).values(status="interrupted", lease_expires_at=None, error_message=INTERRUPTED_MESSAGE))


async def claim_next_review(
    db: AsyncSession,
) -> tuple[UUID, UUID, UUID, UUID, UUID] | None:
    """Claim one queued review without allowing two workers to share it."""
    await db.execute(update(ProjectReview).where(
        ProjectReview.status == "queued",
        ProjectReview.lease_token.is_not(None),
        or_(ProjectReview.lease_expires_at.is_(None), ProjectReview.lease_expires_at <= func.now()),
    ).values(lease_token=None, lease_expires_at=None))

    review = (
        await db.execute(
            select(ProjectReview)
            .join(Project, Project.id == ProjectReview.project_id)
            .where(
                ProjectReview.status == "queued",
                ProjectReview.lease_token.is_(None),
                Project.user_id == ProjectReview.user_id,
                Project.status == "ready",
            )
            .order_by(ProjectReview.created_at, ProjectReview.id)
            .with_for_update(skip_locked=True)
            .limit(1)
        )
    ).scalar_one_or_none()
    if review is None:
        await db.commit()
        return None

    token = uuid4()
    review.lease_token = token
    review.lease_expires_at = datetime.now(timezone.utc) + timedelta(seconds=LEASE_SECONDS)
    result = (
        review.id,
        review.user_id,
        review.project_id,
        review.snapshot_id,
        token,
    )
    await db.commit()
    return result


async def write_owned_review(db, review_id, lease_token, *, claim=False, **values) -> bool:
    """Fence delayed/duplicate workers using status, token and database time."""
    terminal = values.get("status") in {"completed", "partial", "failed", "interrupted"}
    result = await db.execute(update(ProjectReview).where(
        ProjectReview.id == review_id,
        ProjectReview.lease_token == lease_token,
        ProjectReview.status == ("queued" if claim else "running"),
        ProjectReview.lease_expires_at > func.now(),
    ).values(**values, lease_expires_at=(None if terminal else func.now() + timedelta(seconds=LEASE_SECONDS))))
    await db.commit()
    return result.rowcount == 1
