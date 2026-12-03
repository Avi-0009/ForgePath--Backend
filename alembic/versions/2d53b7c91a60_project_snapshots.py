"""Add opt-in PostgreSQL source snapshot storage."""
from alembic import op
import sqlalchemy as sa

revision = "2d53b7c91a60"
down_revision = "f07a8b9c2d61"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "project_snapshots",
        sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("manifest", sa.JSON(), nullable=False),
        sa.Column("stored_bytes", sa.Integer(), nullable=False),
        sa.Column("payload", sa.LargeBinary(), nullable=False),
        sa.CheckConstraint(
            "stored_bytes = length(payload) AND stored_bytes BETWEEN 1 AND 22000000",
            name="ck_project_snapshots_payload_size",
        ),
    )


def downgrade():
    if op.get_bind().execute(sa.text("SELECT 1 FROM project_snapshots LIMIT 1")).first():
        raise RuntimeError("Stored source snapshots exist. Export and verify them before downgrading.")
    op.drop_table("project_snapshots")
