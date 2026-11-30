"""Add shared rate-limit counters for public authentication endpoints."""

from alembic import op
import sqlalchemy as sa


revision = "b7c4e9a12f30"
down_revision = "6f17a8c2d904"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "auth_rate_limits",
        sa.Column("scope", sa.String(32), primary_key=True),
        sa.Column("subject_hash", sa.String(64), primary_key=True),
        sa.Column(
            "window_started_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="1"),
        sa.CheckConstraint(
            "attempts > 0",
            name="ck_auth_rate_limits_attempts",
        ),
    )
    op.create_index(
        "ix_auth_rate_limits_window",
        "auth_rate_limits",
        ["window_started_at"],
    )


def downgrade() -> None:
    op.drop_table("auth_rate_limits")
