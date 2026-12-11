"""Schema metadata for the PostgreSQL Investigation history store."""
from sqlalchemy import BigInteger, Column, ForeignKey, Index, Integer, String, Table, Text, UniqueConstraint

from app.db.base import Base


deleted_conversation_projects = Table(
    "forgepath_deleted_conversation_projects", Base.metadata,
    Column("owner_id", String(36), primary_key=True),
    Column("project_id", String(36), primary_key=True),
)

conversation_threads = Table(
    "forgepath_conversation_threads", Base.metadata,
    Column("id", String(36), primary_key=True),
    Column("owner_id", String(36), nullable=False),
    Column("project_id", String(36), nullable=False),
    Column("snapshot_id", String(36), nullable=False),
    Column("snapshot_sha", String(64), nullable=False),
    Column("title", Text, nullable=False),
    Column("created_at", String(32), nullable=False),
    Column("updated_at", String(32), nullable=False),
    Column("revision", Integer, nullable=False, server_default="0"),
    Column("pending_id", String(36)),
    Column("pending_until", BigInteger),
    Index("idx_forgepath_threads_owner_project", "owner_id", "project_id", "updated_at"),
)

conversation_turns = Table(
    "forgepath_conversation_turns", Base.metadata,
    Column("id", String(36), primary_key=True),
    Column("thread_id", String(36), ForeignKey(conversation_threads.c.id, ondelete="CASCADE"), nullable=False),
    Column("ordinal", Integer, nullable=False),
    Column("question", Text, nullable=False),
    Column("report_json", Text, nullable=False),
    Column("created_at", String(32), nullable=False),
    UniqueConstraint("thread_id", "ordinal", name="uq_forgepath_conversation_turn_ordinal"),
)
