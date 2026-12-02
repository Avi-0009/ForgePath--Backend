"""Durable, owner-scoped approvals for snapshot test execution."""
from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, func, text
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


def _aware(value: datetime) -> datetime:
    # SQLite returns naive UTC timestamps; PostgreSQL preserves the offset.
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class TestWorkerSlot(Base):
    """One shared execution slot. Availability describes the worker pool only."""
    __tablename__ = "test_worker_slot"
    __table_args__ = (CheckConstraint("id = 1", name="ck_test_worker_single_slot"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ProjectTestJob(Base):
    __tablename__ = "project_test_jobs"
    __table_args__ = (
        UniqueConstraint("user_id", "project_id", "request_id", name="uq_project_test_job_request"),
        CheckConstraint("runner IN ('pytest','npm','go')", name="ck_project_test_job_runner"),
        CheckConstraint("timeout_seconds BETWEEN 1 AND 600", name="ck_project_test_job_timeout"),
        CheckConstraint("status IN ('queued','running','passed','failed','timed_out','error','cancelled','stale')", name="ck_project_test_job_status"),
        CheckConstraint(
            "(execution_target = 'saved_snapshot' AND candidate_task_id IS NULL "
            "AND candidate_relative_path IS NULL AND candidate_original_sha256 IS NULL "
            "AND candidate_proposed_sha256 IS NULL AND NOT candidate_claimed) OR "
            "(execution_target = 'proposed_patch' AND candidate_task_id IS NOT NULL "
            "AND candidate_relative_path IS NOT NULL AND length(candidate_relative_path) > 0 "
            "AND candidate_original_sha256 IS NOT NULL AND length(candidate_original_sha256) = 64 "
            "AND candidate_proposed_sha256 IS NOT NULL AND length(candidate_proposed_sha256) = 64)",
            name="ck_project_test_job_target_identity",
        ),
        CheckConstraint("execution_target <> 'proposed_patch' OR status <> 'running' OR candidate_claimed",
                        name="ck_project_test_job_candidate_claim"),
        Index("ix_project_test_job_history", "user_id", "project_id", "created_at"),
        Index("ix_project_test_job_lease", "status", "lease_expires_at"),
        Index("uq_project_test_job_active", "project_id", unique=True,
              postgresql_where=text("status IN ('queued','running')"),
              sqlite_where=text("status IN ('queued','running')")),
    )
    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    project_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    request_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    snapshot_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    snapshot_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    execution_target: Mapped[str] = mapped_column(String(16), nullable=False, default="saved_snapshot", server_default="saved_snapshot")
    candidate_task_id: Mapped[UUID | None] = mapped_column(PGUUID(as_uuid=True))
    candidate_relative_path: Mapped[str | None] = mapped_column(String(1024))
    candidate_original_sha256: Mapped[str | None] = mapped_column(String(64))
    candidate_proposed_sha256: Mapped[str | None] = mapped_column(String(64))
    candidate_claimed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    runner: Mapped[str] = mapped_column(String(16), nullable=False)
    timeout_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued", server_default="queued")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    worker_id: Mapped[str | None] = mapped_column(String(64))
    exit_code: Mapped[int | None] = mapped_column(Integer)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    stdout: Mapped[str | None] = mapped_column(Text)
    stderr: Mapped[str | None] = mapped_column(Text)
    stdout_truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    stderr_truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    error_message: Mapped[str | None] = mapped_column(String(240))
    cleanup_blocked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    @property
    def candidate(self) -> dict | None:
        if self.execution_target != "proposed_patch":
            return None
        return {"task_id": self.candidate_task_id, "relative_path": self.candidate_relative_path,
                "snapshot_sha256": self.snapshot_sha256, "original_sha256": self.candidate_original_sha256,
                "proposed_sha256": self.candidate_proposed_sha256}

    @property
    def queue_wait_ms(self) -> int:
        end = self.started_at or self.finished_at or datetime.now(timezone.utc)
        elapsed = _aware(end) - _aware(self.created_at)
        return max(0, int(elapsed.total_seconds() * 1000))

    @property
    def phase(self) -> str:
        if self.status != "running":
            return self.status
        if self.cleanup_blocked_at:
            return "cleanup_blocked"
        if self.cancel_requested_at:
            return "cancelling"
        if not self.lease_expires_at or _aware(self.lease_expires_at) <= datetime.now(timezone.utc):
            return "awaiting_recovery"
        return "running"

