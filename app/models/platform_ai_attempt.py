from datetime import datetime
from uuid import UUID

from sqlalchemy import BigInteger, CheckConstraint, DateTime, Index, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class PlatformAIAttempt(Base):
    __tablename__ = "platform_ai_attempts"
    __table_args__ = (
        CheckConstraint("tokens >= 0 AND kind IN ('completion','embedding')"),
        Index("ix_platform_ai_window", "kind", "admitted_at"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    owner_id: Mapped[UUID]
    kind: Mapped[str] = mapped_column(String(10))
    admitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    tokens: Mapped[int] = mapped_column(BigInteger)
