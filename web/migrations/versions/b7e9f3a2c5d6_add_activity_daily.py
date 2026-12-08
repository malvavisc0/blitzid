"""Add dashboard activity aggregates (request and analysis outcomes)."""

import sqlalchemy as sa
from alembic import op

revision = "b7e9f3a2c5d6"
down_revision = "a4f8c2d9e0b1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "api_request_daily",
        sa.Column(
            "org_id",
            sa.Uuid(),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("day", sa.Date(), primary_key=True),
        sa.Column("route_template", sa.String(length=120), primary_key=True),
        sa.Column("success_2xx", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("accepted_202", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("invalid_input", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("rate_limited", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("quota_limited", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column(
            "service_error_5xx", sa.BigInteger(), nullable=False, server_default="0"
        ),
        sa.Column("other", sa.BigInteger(), nullable=False, server_default="0"),
    )
    op.create_index(
        "ix_api_request_daily_org_day", "api_request_daily", ["org_id", "day"]
    )
    op.create_index("ix_api_request_daily_day", "api_request_daily", ["day"])
    op.create_table(
        "analysis_outcome_daily",
        sa.Column(
            "org_id",
            sa.Uuid(),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("day", sa.Date(), primary_key=True),
        sa.Column("route_template", sa.String(length=120), primary_key=True),
        sa.Column("completed", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("partial", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("failed", sa.BigInteger(), nullable=False, server_default="0"),
    )
    op.create_index(
        "ix_analysis_outcome_daily_org_day",
        "analysis_outcome_daily",
        ["org_id", "day"],
    )
    op.create_index("ix_analysis_outcome_daily_day", "analysis_outcome_daily", ["day"])


def downgrade() -> None:
    op.drop_index("ix_analysis_outcome_daily_day", table_name="analysis_outcome_daily")
    op.drop_index(
        "ix_analysis_outcome_daily_org_day", table_name="analysis_outcome_daily"
    )
    op.drop_table("analysis_outcome_daily")
    op.drop_index("ix_api_request_daily_day", table_name="api_request_daily")
    op.drop_index("ix_api_request_daily_org_day", table_name="api_request_daily")
    op.drop_table("api_request_daily")
