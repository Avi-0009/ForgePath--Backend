"""Persist project test worker leases, cancellation and bounded results."""
from alembic import op
import sqlalchemy as sa

revision = "6f17a8c2d904"
down_revision = "d40f7b1a920e"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("project_test_jobs", sa.Column("cancel_requested_at", sa.DateTime(timezone=True)))
    op.add_column("project_test_jobs", sa.Column("lease_expires_at", sa.DateTime(timezone=True)))
    op.add_column("project_test_jobs", sa.Column("worker_id", sa.String(64)))
    op.add_column("project_test_jobs", sa.Column("exit_code", sa.Integer()))
    op.add_column("project_test_jobs", sa.Column("duration_ms", sa.Integer()))
    op.add_column("project_test_jobs", sa.Column("stdout", sa.Text()))
    op.add_column("project_test_jobs", sa.Column("stderr", sa.Text()))
    op.add_column("project_test_jobs", sa.Column("stdout_truncated", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("project_test_jobs", sa.Column("stderr_truncated", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("project_test_jobs", sa.Column("error_message", sa.String(240)))
    op.create_index("ix_project_test_job_lease", "project_test_jobs", ["status", "lease_expires_at"])
    # Stage 1 explicitly described these as inert preview approvals. Preserve
    # their history but require new consent before the worker can execute them.
    op.execute(sa.text("""
        UPDATE project_test_jobs
        SET status = 'stale', finished_at = now(),
            error_message = 'Queued before worker deployment. Approve a new run to execute.'
        WHERE status = 'queued'
    """))


def downgrade() -> None:
    op.drop_index("ix_project_test_job_lease", table_name="project_test_jobs")
    for name in ("error_message", "stderr_truncated", "stdout_truncated", "stderr", "stdout", "duration_ms", "exit_code", "worker_id", "lease_expires_at", "cancel_requested_at"):
        op.drop_column("project_test_jobs", name)
