"""Initial FinGuard AI schema (all 13 core tables).

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-23
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create all tables defined in app.models.entities cleanly across PG & SQLite
    from app.database.session import Base
    import app.models.entities  # noqa: F401

    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    from app.database.session import Base
    import app.models.entities  # noqa: F401

    bind = op.get_bind()
    Base.metadata.drop_all(bind=bind)
