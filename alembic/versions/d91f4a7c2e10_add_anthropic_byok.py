"""Allow encrypted personal Anthropic credentials.

Revision ID: d91f4a7c2e10
Revises: b7c4e9a12f30
"""
from alembic import op
import sqlalchemy as sa


revision = "d91f4a7c2e10"
down_revision = "b7c4e9a12f30"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_user_ai_provider", "user_ai_configurations", type_="check")
    op.create_check_constraint(
        "ck_user_ai_provider",
        "user_ai_configurations",
        "provider IN ('nvidia', 'openai', 'anthropic', 'huggingface')",
    )


def downgrade() -> None:
    connection = op.get_bind()
    anthropic_count = connection.execute(
        sa.text(
            "SELECT COUNT(*) FROM user_ai_configurations "
            "WHERE provider = 'anthropic'"
        )
    ).scalar_one()
    if anthropic_count:
        raise RuntimeError(
            "Cannot downgrade while personal Anthropic configurations exist."
        )
    op.drop_constraint("ck_user_ai_provider", "user_ai_configurations", type_="check")
    op.create_check_constraint(
        "ck_user_ai_provider",
        "user_ai_configurations",
        "provider IN ('nvidia', 'openai', 'huggingface')",
    )
