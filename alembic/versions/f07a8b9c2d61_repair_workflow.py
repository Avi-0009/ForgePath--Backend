"""Persist owner-scoped repair investigation, revisions and test-bound decision.

Existing tasks are unchanged. Refuse destructive downgrade after any history.
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "f07a8b9c2d61"
down_revision = "e9b4a2c71360"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("project_review_tasks", sa.Column("repair_workflow", JSONB(), nullable=True))
    op.create_check_constraint("ck_project_review_tasks_repair_object", "project_review_tasks",
        "repair_workflow IS NULL OR jsonb_typeof(repair_workflow) = 'object'")


def downgrade():
    if op.get_bind().execute(sa.text("SELECT count(*) FROM project_review_tasks WHERE repair_workflow IS NOT NULL")).scalar_one():
        raise RuntimeError("Repair history exists. Preserve it; restore a verified backup instead of downgrading.")
    op.drop_constraint("ck_project_review_tasks_repair_object", "project_review_tasks", type_="check")
    op.drop_column("project_review_tasks", "repair_workflow")
