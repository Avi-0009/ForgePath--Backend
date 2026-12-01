"""Record the database decision for recoverable snapshot publication."""
from alembic import op
import sqlalchemy as sa

revision = "b47e26c193a8"
down_revision = "a104d0c192e7"
branch_labels = None
depends_on = None


def upgrade():
    # NULL means a legacy project has not published through the new protocol.
    # No existing pointer, snapshot, or patch row is rewritten.
    op.add_column("projects", sa.Column("snapshot_publication_id", sa.Uuid(), nullable=True))


def downgrade():
    # Operators must resolve all pending publications before downgrading.
    op.drop_column("projects", "snapshot_publication_id")
