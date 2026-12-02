"""Persist Test Lab availability and unverified cleanup."""
from alembic import op
import sqlalchemy as sa

revision = "c6a802bd9471"
down_revision = "b47e26c193a8"
branch_labels = None
depends_on = None


def upgrade():
    slot = op.create_table(
        "test_worker_slot",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("last_heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("id = 1", name="ck_test_worker_single_slot"),
    )
    op.bulk_insert(slot, [{"id": 1}])
    op.add_column("project_test_jobs", sa.Column("cleanup_blocked_at", sa.DateTime(timezone=True), nullable=True))


def downgrade():
    op.drop_column("project_test_jobs", "cleanup_blocked_at")
    op.drop_table("test_worker_slot")
