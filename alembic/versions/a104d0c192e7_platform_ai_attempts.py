"""Record atomic shared-credential admissions separately from provider usage."""
from alembic import op
import sqlalchemy as sa

revision = "a104d0c192e7"
down_revision = "d91f4a7c2e10"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "platform_ai_attempts",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("owner_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(10), nullable=False),
        sa.Column("admitted_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("tokens", sa.BigInteger(), nullable=False),
        sa.CheckConstraint("tokens >= 0 AND kind IN ('completion','embedding')"),
    )
    op.create_index("ix_platform_ai_window", "platform_ai_attempts", ["kind", "admitted_at"])


def downgrade():
    op.drop_table("platform_ai_attempts")
