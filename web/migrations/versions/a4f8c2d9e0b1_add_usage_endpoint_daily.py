"""Record usage per endpoint so the dashboard can break calls down."""

import sqlalchemy as sa
from alembic import op

revision = "a4f8c2d9e0b1"
down_revision = "9b6d2f4a1c7e"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "usage_endpoint_daily",
        sa.Column(
            "org_id",
            sa.Uuid(),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "api_key_id",
            sa.Uuid(),
            sa.ForeignKey("api_keys.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("day", sa.Date(), primary_key=True),
        sa.Column("endpoint", sa.String(length=120), primary_key=True),
        sa.Column("requests", sa.BigInteger(), nullable=False, server_default="0"),
    )
    op.create_index(
        "ix_usage_endpoint_daily_org_day",
        "usage_endpoint_daily",
        ["org_id", "day"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_usage_endpoint_daily_org_day", table_name="usage_endpoint_daily"
    )
    op.drop_table("usage_endpoint_daily")
