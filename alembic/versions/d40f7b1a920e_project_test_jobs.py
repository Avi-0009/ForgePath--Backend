"""Add persistent snapshot test approvals without changing historical runs."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "d40f7b1a920e"
down_revision = "c98bf6d4021a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "project_test_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("projects.id", ondelete="CASCADE"), nullable=False),
        sa.Column("request_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("snapshot_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("snapshot_sha256", sa.String(64), nullable=False),
        sa.Column("runner", sa.String(16), nullable=False),
        sa.Column("timeout_seconds", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="queued"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("user_id", "project_id", "request_id", name="uq_project_test_job_request"),
        sa.CheckConstraint("runner IN ('pytest','npm','go')", name="ck_project_test_job_runner"),
        sa.CheckConstraint("timeout_seconds BETWEEN 1 AND 600", name="ck_project_test_job_timeout"),
        sa.CheckConstraint("status IN ('queued','running','passed','failed','timed_out','error','cancelled','stale')", name="ck_project_test_job_status"),
    )
    op.create_index("ix_project_test_job_history", "project_test_jobs", ["user_id", "project_id", "created_at"])
    op.create_index("uq_project_test_job_active", "project_test_jobs", ["project_id"], unique=True,
                    postgresql_where=sa.text("status IN ('queued','running')"))


def downgrade() -> None:
    op.drop_table("project_test_jobs")
