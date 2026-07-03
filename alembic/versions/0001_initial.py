"""initial gateway schema — all 7 tables at final schema

Creates the standalone gateway's durable state at its final shape:
runtime_states / runtime_counters (shared-shape tables), the AI generation
metric event + aggregate tables, ai_provider_states (with credential_id),
ai_admin_alerts, and the llm_gateway_consumers registry. No foreign keys; JSON
columns use the postgresql JSONB variant (matching ``JSONB_COMPAT``) and fall
back to JSON on sqlite.

Revision ID: 0001_initial
Revises:
Create Date: 2026-07-02
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "ai_admin_alerts",
        sa.Column("alert_id", sa.String(length=500), nullable=False),
        sa.Column("alert_type", sa.String(length=100), nullable=False),
        sa.Column("provider", sa.String(length=100), nullable=False),
        sa.Column("model", sa.String(length=300), nullable=False),
        sa.Column("error", sa.Text(), nullable=False),
        sa.Column("timestamp", sa.Float(), nullable=False),
        sa.Column("acknowledged", sa.Boolean(), nullable=False),
        sa.Column(
            "payload",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("alert_id"),
    )
    op.create_index(
        "ix_ai_admin_alerts_ack_timestamp",
        "ai_admin_alerts",
        ["acknowledged", sa.literal_column("timestamp DESC")],
        unique=False,
    )
    op.create_index(
        "ix_ai_admin_alerts_provider_timestamp",
        "ai_admin_alerts",
        ["provider", sa.literal_column("timestamp DESC")],
        unique=False,
    )

    op.create_table(
        "ai_generation_metric_aggregates",
        sa.Column("metric_key", sa.String(length=450), nullable=False),
        sa.Column("scope", sa.String(length=50), nullable=False),
        sa.Column("provider", sa.String(length=100), nullable=True),
        sa.Column("model", sa.String(length=300), nullable=True),
        sa.Column("total_requests", sa.Integer(), nullable=False),
        sa.Column("total_successes", sa.Integer(), nullable=False),
        sa.Column("total_failures", sa.Integer(), nullable=False),
        sa.Column("total_duration_ms", sa.Float(), nullable=False),
        sa.Column("last_attempt_at", sa.Float(), nullable=True),
        sa.Column("last_success_at", sa.Float(), nullable=True),
        sa.Column("last_failure_at", sa.Float(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("metric_key"),
    )
    op.create_index(
        "ix_ai_generation_metric_aggregates_scope",
        "ai_generation_metric_aggregates",
        ["scope", "provider", "model"],
        unique=False,
    )

    op.create_table(
        "ai_generation_metric_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("event_at", sa.Float(), nullable=False),
        sa.Column("provider", sa.String(length=100), nullable=False),
        sa.Column("credential_id", sa.String(length=100), nullable=True),
        sa.Column("model", sa.String(length=300), nullable=False),
        sa.Column("schema_name", sa.String(length=200), nullable=True),
        sa.Column("feature_name", sa.String(length=200), nullable=True),
        sa.Column("routing_profile", sa.String(length=200), nullable=True),
        sa.Column(
            "requested_capabilities",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column("structured_output_mode", sa.String(length=100), nullable=True),
        sa.Column("fallback_rank", sa.Integer(), nullable=True),
        sa.Column("failure_kind", sa.String(length=100), nullable=True),
        sa.Column("cooldown_until", sa.Float(), nullable=True),
        sa.Column(
            "quota_headers",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column("success", sa.Boolean(), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column(
            "usage_payload",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_ai_gen_metrics_provider_cred_model_created",
        "ai_generation_metric_events",
        ["provider", "credential_id", "model", sa.literal_column("created_at DESC")],
        unique=False,
    )
    op.create_index(
        "ix_ai_generation_metric_events_created",
        "ai_generation_metric_events",
        [sa.literal_column("created_at DESC")],
        unique=False,
    )
    op.create_index(
        "ix_ai_generation_metric_events_model_created",
        "ai_generation_metric_events",
        ["provider", "model", sa.literal_column("created_at DESC")],
        unique=False,
    )
    op.create_index(
        "ix_ai_generation_metric_events_provider_created",
        "ai_generation_metric_events",
        ["provider", sa.literal_column("created_at DESC")],
        unique=False,
    )

    op.create_table(
        "ai_provider_states",
        sa.Column("state_key", sa.String(length=450), nullable=False),
        sa.Column("provider", sa.String(length=100), nullable=False),
        sa.Column("credential_id", sa.String(length=100), nullable=True),
        sa.Column("model_id", sa.String(length=300), nullable=True),
        sa.Column("availability_status", sa.String(length=50), nullable=False),
        sa.Column("failure_kind", sa.String(length=100), nullable=True),
        sa.Column("failure_count", sa.Integer(), nullable=False),
        sa.Column("cooldown_until", sa.Float(), nullable=True),
        sa.Column("last_success_at", sa.Float(), nullable=True),
        sa.Column("last_failure_at", sa.Float(), nullable=True),
        sa.Column("latency_ewma_ms", sa.Float(), nullable=True),
        sa.Column("success_ewma", sa.Float(), nullable=True),
        sa.Column(
            "quota_headers",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column("manual_disabled_reason", sa.String(length=200), nullable=True),
        sa.Column("probe_status", sa.String(length=50), nullable=True),
        sa.Column("probe_at", sa.Float(), nullable=True),
        sa.Column(
            "schema_mode_success_ewma",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("state_key"),
    )
    op.create_index("ix_ai_provider_states_provider", "ai_provider_states", ["provider"], unique=False)
    op.create_index(
        "ix_ai_provider_states_provider_credential",
        "ai_provider_states",
        ["provider", "credential_id"],
        unique=False,
    )
    op.create_index(
        "ix_ai_provider_states_provider_credential_model",
        "ai_provider_states",
        ["provider", "credential_id", "model_id"],
        unique=False,
    )
    op.create_index(
        "ix_ai_provider_states_provider_model",
        "ai_provider_states",
        ["provider", "model_id"],
        unique=False,
    )

    op.create_table(
        "llm_gateway_consumers",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("key_hash", sa.String(length=64), nullable=False),
        sa.Column("rpm_limit", sa.Integer(), nullable=False),
        sa.Column("rpd_limit", sa.Integer(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("key_hash"),
        sa.UniqueConstraint("name"),
    )

    op.create_table(
        "runtime_counters",
        sa.Column("counter_key", sa.String(length=250), nullable=False),
        sa.Column("value", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("counter_key"),
    )

    op.create_table(
        "runtime_states",
        sa.Column("state_key", sa.String(length=250), nullable=False),
        sa.Column(
            "payload",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("state_key"),
    )
    op.create_index("ix_runtime_states_expires_at", "runtime_states", ["expires_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_runtime_states_expires_at", table_name="runtime_states")
    op.drop_table("runtime_states")
    op.drop_table("runtime_counters")
    op.drop_table("llm_gateway_consumers")
    op.drop_index("ix_ai_provider_states_provider_model", table_name="ai_provider_states")
    op.drop_index("ix_ai_provider_states_provider_credential_model", table_name="ai_provider_states")
    op.drop_index("ix_ai_provider_states_provider_credential", table_name="ai_provider_states")
    op.drop_index("ix_ai_provider_states_provider", table_name="ai_provider_states")
    op.drop_table("ai_provider_states")
    op.drop_index(
        "ix_ai_generation_metric_events_provider_created",
        table_name="ai_generation_metric_events",
    )
    op.drop_index(
        "ix_ai_generation_metric_events_model_created",
        table_name="ai_generation_metric_events",
    )
    op.drop_index(
        "ix_ai_generation_metric_events_created", table_name="ai_generation_metric_events"
    )
    op.drop_index(
        "ix_ai_gen_metrics_provider_cred_model_created",
        table_name="ai_generation_metric_events",
    )
    op.drop_table("ai_generation_metric_events")
    op.drop_index(
        "ix_ai_generation_metric_aggregates_scope",
        table_name="ai_generation_metric_aggregates",
    )
    op.drop_table("ai_generation_metric_aggregates")
    op.drop_index("ix_ai_admin_alerts_provider_timestamp", table_name="ai_admin_alerts")
    op.drop_index("ix_ai_admin_alerts_ack_timestamp", table_name="ai_admin_alerts")
    op.drop_table("ai_admin_alerts")
