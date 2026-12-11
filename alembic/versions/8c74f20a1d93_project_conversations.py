"""Add durable project investigation conversations."""
from alembic import op
import sqlalchemy as sa

revision = "8c74f20a1d93"
down_revision = "2d53b7c91a60"
branch_labels = None
depends_on = None


def upgrade():
    # Keep project tombstones independent of the projects table. Cleanup
    # records the barrier even before the API commits project deletion.
    op.create_table(
        "forgepath_deleted_conversation_projects",
        sa.Column("owner_id", sa.String(36), primary_key=True),
        sa.Column("project_id", sa.String(36), primary_key=True),
    )
    op.create_table(
        "forgepath_conversation_threads",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("owner_id", sa.String(36), nullable=False),
        sa.Column("project_id", sa.String(36), nullable=False),
        sa.Column("snapshot_id", sa.String(36), nullable=False),
        sa.Column("snapshot_sha", sa.String(64), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("created_at", sa.String(32), nullable=False),
        sa.Column("updated_at", sa.String(32), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("pending_id", sa.String(36)),
        sa.Column("pending_until", sa.BigInteger()),
    )
    op.create_index(
        "idx_forgepath_threads_owner_project", "forgepath_conversation_threads",
        ["owner_id", "project_id", "updated_at"],
    )
    op.create_table(
        "forgepath_conversation_turns",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("thread_id", sa.String(36),
                  sa.ForeignKey("forgepath_conversation_threads.id", ondelete="CASCADE"), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("report_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.String(32), nullable=False),
        sa.UniqueConstraint("thread_id", "ordinal", name="uq_forgepath_conversation_turn_ordinal"),
    )


def downgrade():
    conn = op.get_bind()
    if (conn.execute(sa.text("SELECT 1 FROM forgepath_conversation_threads LIMIT 1")).first()
            or conn.execute(sa.text("SELECT 1 FROM forgepath_deleted_conversation_projects LIMIT 1")).first()):
        raise RuntimeError("Conversation history or deletion barriers exist. Preserve the tables and roll back application code instead.")
    op.drop_table("forgepath_conversation_turns")
    op.drop_table("forgepath_conversation_threads")
    op.drop_table("forgepath_deleted_conversation_projects")
