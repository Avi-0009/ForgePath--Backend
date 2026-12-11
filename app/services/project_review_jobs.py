"""PostgreSQL queue and leases for bounded project-review attempts."""
from datetime import timedelta
from uuid import UUID, uuid4

from sqlalchemy import func, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.project import Project
from app.models.project_review import ProjectReview
from app.core.config import settings

LEASE_SECONDS = 600
CALL_TIMEOUT_SECONDS = 240
INTERRUPTED_MESSAGE = "Review interrupted. Confirm a new review to retry; additional AI charges may apply."
REVIEW_QUEUE_LOCK = 816572419330508227


def uses_hosted_review_policy() -> bool:
    return settings.forgepath_public_registration_enabled or bool(settings.forgepath_private_beta_emails)


async def lock_hosted_review_queue(db: AsyncSession) -> None:
    """Serialize hosted admission and claims across PostgreSQL processes."""
    await db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": REVIEW_QUEUE_LOCK})


async def expire_reviews(db: AsyncSession, user_id: UUID | None) -> None:
    """Release unpaid queued claims and stop expired paid attempts."""
    scope = () if user_id is None else (ProjectReview.user_id == user_id,)
    await db.execute(update(ProjectReview).where(
        *scope,
        ProjectReview.status == "queued",
        ProjectReview.lease_token.is_not(None),
        or_(ProjectReview.lease_expires_at.is_(None), ProjectReview.lease_expires_at <= func.now()),
    ).values(lease_token=None, lease_expires_at=None))
    await db.execute(update(ProjectReview).where(
        *scope,
        ProjectReview.status == "running",
        or_(ProjectReview.lease_expires_at.is_(None), ProjectReview.lease_expires_at <= func.now()),
    ).values(status="interrupted", lease_expires_at=None, error_message=INTERRUPTED_MESSAGE))


async def claim_next_review(
    db: AsyncSession,
) -> tuple[UUID, UUID, UUID, UUID, UUID] | None:
    """Claim one queued review without allowing two workers to share it."""
    if uses_hosted_review_policy():
        await lock_hosted_review_queue(db)
        await expire_reviews(db, None)
        occupied = await db.scalar(select(ProjectReview.id).where(or_(
            ProjectReview.status == "running",
            (ProjectReview.status == "queued") & ProjectReview.lease_token.is_not(None),
        )).limit(1))
        if occupied is not None:
            await db.commit()
            return None
    else:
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
    review.lease_expires_at = func.now() + timedelta(seconds=LEASE_SECONDS)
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
