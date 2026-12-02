"""Persist explicit candidate execution identity and protect mixed worker versions."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

revision = "e9b4a2c71360"
down_revision = "c6a802bd9471"
branch_labels = None
depends_on = None

IDENTITY = """(
    execution_target = 'saved_snapshot' AND candidate_task_id IS NULL
    AND candidate_relative_path IS NULL AND candidate_original_sha256 IS NULL
    AND candidate_proposed_sha256 IS NULL AND NOT candidate_claimed
) OR (
    execution_target = 'proposed_patch' AND candidate_task_id IS NOT NULL
    AND candidate_relative_path IS NOT NULL AND length(candidate_relative_path) > 0
    AND candidate_original_sha256 IS NOT NULL AND length(candidate_original_sha256) = 64
    AND candidate_proposed_sha256 IS NOT NULL AND length(candidate_proposed_sha256) = 64
)"""
CLAIM = "execution_target <> 'proposed_patch' OR status <> 'running' OR candidate_claimed"


def upgrade():
    with op.batch_alter_table("project_test_jobs") as batch:
        batch.add_column(sa.Column("execution_target", sa.String(16), nullable=False, server_default="saved_snapshot"))
        batch.add_column(sa.Column("candidate_task_id", UUID(as_uuid=True), nullable=True))
        batch.add_column(sa.Column("candidate_relative_path", sa.String(1024), nullable=True))
        batch.add_column(sa.Column("candidate_original_sha256", sa.String(64), nullable=True))
        batch.add_column(sa.Column("candidate_proposed_sha256", sa.String(64), nullable=True))
        batch.add_column(sa.Column("candidate_claimed", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.create_check_constraint("ck_project_test_job_target_identity", IDENTITY)
        batch.create_check_constraint("ck_project_test_job_candidate_claim", CLAIM)


def downgrade():
    # Never relabel historical candidate execution as a saved-snapshot test.
    if op.get_bind().execute(sa.text("SELECT COUNT(*) FROM project_test_jobs WHERE execution_target = 'proposed_patch'")).scalar_one():
        raise RuntimeError("Cannot downgrade TL03 while candidate test history exists; preserve the evidence.")
    with op.batch_alter_table("project_test_jobs") as batch:
        batch.drop_constraint("ck_project_test_job_candidate_claim", type_="check")
        batch.drop_constraint("ck_project_test_job_target_identity", type_="check")
        for column in ("candidate_claimed", "candidate_proposed_sha256", "candidate_original_sha256",
                       "candidate_relative_path", "candidate_task_id", "execution_target"):
            batch.drop_column(column)
