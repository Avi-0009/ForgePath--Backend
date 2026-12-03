"""Immutable snapshot payloads for the PostgreSQL storage backend."""
from uuid import UUID

from sqlalchemy import JSON, CheckConstraint, ForeignKey, Integer, LargeBinary, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class ProjectSnapshot(Base):
    __tablename__ = "project_snapshots"
    __table_args__ = (
        CheckConstraint(
            "stored_bytes = length(payload) AND stored_bytes BETWEEN 1 AND 22000000",
            name="ck_project_snapshots_payload_size",
        ),
    )

    project_id: Mapped[UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True)
    id: Mapped[UUID] = mapped_column(primary_key=True)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest: Mapped[dict] = mapped_column(JSON, nullable=False)
    stored_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    payload: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
