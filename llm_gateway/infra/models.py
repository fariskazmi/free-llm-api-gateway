"""Durable runtime, AI state, and consumer-registry models.

Combines the host app's ``models/durable_state.py`` (RuntimeState /
RuntimeCounter / AiGenerationMetricEvent / AiGenerationMetricAggregate /
AiProviderState / AiAdminAlert + the ``JSONB_COMPAT`` helper) and
``models/llm_gateway_consumers.py`` (LlmGatewayConsumer) into one module for the
standalone gateway. Redis remains useful for fast cache/coordinator paths, but
these tables are the database source of truth for state that must survive cache
wipes.
"""

import uuid
from datetime import datetime, timezone

import sqlalchemy as sa
from sqlalchemy import Boolean, DateTime, Float, Index, Integer, JSON, String, Text
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Mapped, mapped_column

from llm_gateway.infra.base import Base, TimestampMixin, generate_uuid


JSONB_COMPAT = JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


class RuntimeState(Base, TimestampMixin):
    """Small durable JSON snapshots that previously lived only in Redis."""

    __tablename__ = "runtime_states"

    state_key: Mapped[str] = mapped_column(String(250), primary_key=True)
    payload: Mapped[dict] = mapped_column(JSONB_COMPAT, default=dict, nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (Index("ix_runtime_states_expires_at", "expires_at"),)

    @property
    def is_expired(self) -> bool:
        return bool(self.expires_at and self.expires_at <= datetime.now(timezone.utc))


class RuntimeCounter(Base, TimestampMixin):
    """Durable numeric counters used to rebuild cache versions after Redis wipes."""

    __tablename__ = "runtime_counters"

    counter_key: Mapped[str] = mapped_column(String(250), primary_key=True)
    value: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class AiGenerationMetricEvent(Base):
    """Individual AI generation attempt event for recent admin/runtime diagnostics."""

    __tablename__ = "ai_generation_metric_events"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=generate_uuid)
    event_at: Mapped[float] = mapped_column(Float, nullable=False)
    provider: Mapped[str] = mapped_column(String(100), nullable=False)
    credential_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    model: Mapped[str] = mapped_column(String(300), nullable=False)
    schema_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    feature_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    routing_profile: Mapped[str | None] = mapped_column(String(200), nullable=True)
    requested_capabilities: Mapped[list] = mapped_column(JSONB_COMPAT, default=list, nullable=False)
    structured_output_mode: Mapped[str | None] = mapped_column(String(100), nullable=True)
    fallback_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    failure_kind: Mapped[str | None] = mapped_column(String(100), nullable=True)
    cooldown_until: Mapped[float | None] = mapped_column(Float, nullable=True)
    quota_headers: Mapped[dict] = mapped_column(JSONB_COMPAT, default=dict, nullable=False)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False)
    duration_ms: Mapped[float] = mapped_column(Float, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    usage_payload: Mapped[dict | None] = mapped_column(JSONB_COMPAT, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("ix_ai_generation_metric_events_created", created_at.desc()),
        Index("ix_ai_generation_metric_events_provider_created", "provider", created_at.desc()),
        Index("ix_ai_generation_metric_events_model_created", "provider", "model", created_at.desc()),
        Index(
            "ix_ai_gen_metrics_provider_cred_model_created",
            "provider",
            "credential_id",
            "model",
            created_at.desc(),
        ),
    )


class AiGenerationMetricAggregate(Base, TimestampMixin):
    """Pre-aggregated AI generation counters for admin dashboards."""

    __tablename__ = "ai_generation_metric_aggregates"

    metric_key: Mapped[str] = mapped_column(String(450), primary_key=True)
    scope: Mapped[str] = mapped_column(String(50), nullable=False)
    provider: Mapped[str | None] = mapped_column(String(100), nullable=True)
    model: Mapped[str | None] = mapped_column(String(300), nullable=True)
    total_requests: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_successes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_failures: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    last_attempt_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_success_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_failure_at: Mapped[float | None] = mapped_column(Float, nullable=True)

    __table_args__ = (
        Index("ix_ai_generation_metric_aggregates_scope", "scope", "provider", "model"),
    )


class AiProviderState(Base, TimestampMixin):
    """Durable provider/model routing state for AI circuit breakers and probes."""

    __tablename__ = "ai_provider_states"

    state_key: Mapped[str] = mapped_column(String(450), primary_key=True)
    provider: Mapped[str] = mapped_column(String(100), nullable=False)
    credential_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    model_id: Mapped[str | None] = mapped_column(String(300), nullable=True)
    availability_status: Mapped[str] = mapped_column(String(50), nullable=False)
    failure_kind: Mapped[str | None] = mapped_column(String(100), nullable=True)
    failure_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cooldown_until: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_success_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_failure_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ewma_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    success_ewma: Mapped[float | None] = mapped_column(Float, nullable=True)
    quota_headers: Mapped[dict] = mapped_column(JSONB_COMPAT, default=dict, nullable=False)
    manual_disabled_reason: Mapped[str | None] = mapped_column(String(200), nullable=True)
    probe_status: Mapped[str | None] = mapped_column(String(50), nullable=True)
    probe_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    schema_mode_success_ewma: Mapped[dict] = mapped_column(
        JSONB_COMPAT, default=dict, nullable=False
    )

    __table_args__ = (
        Index("ix_ai_provider_states_provider", "provider"),
        Index("ix_ai_provider_states_provider_credential", "provider", "credential_id"),
        Index("ix_ai_provider_states_provider_model", "provider", "model_id"),
        Index(
            "ix_ai_provider_states_provider_credential_model",
            "provider",
            "credential_id",
            "model_id",
        ),
    )


class AiAdminAlert(Base, TimestampMixin):
    """Durable AI provider/admin alert state."""

    __tablename__ = "ai_admin_alerts"

    alert_id: Mapped[str] = mapped_column(String(500), primary_key=True)
    alert_type: Mapped[str] = mapped_column(String(100), nullable=False)
    provider: Mapped[str] = mapped_column(String(100), nullable=False)
    model: Mapped[str] = mapped_column(String(300), nullable=False)
    error: Mapped[str] = mapped_column(Text, default="", nullable=False)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    payload: Mapped[dict] = mapped_column(JSONB_COMPAT, default=dict, nullable=False)

    __table_args__ = (
        Index("ix_ai_admin_alerts_ack_timestamp", "acknowledged", timestamp.desc()),
        Index("ix_ai_admin_alerts_provider_timestamp", "provider", timestamp.desc()),
    )


class LlmGatewayConsumer(Base, TimestampMixin):
    """A single authenticated consumer of the llm-gateway service.

    The plaintext bearer key is never stored: only its SHA-256 hex digest lives
    in ``key_hash`` (unique), so a database leak cannot recover callable
    credentials. Per-consumer ``rpm_limit`` / ``rpd_limit`` back the consumer-lane
    admission bucket (``consumer:{id}``) that sits IN FRONT of the global provider
    buckets.
    """

    __tablename__ = "llm_gateway_consumers"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)  # sha256 hex
    rpm_limit: Mapped[int] = mapped_column(Integer, default=30, nullable=False)
    rpd_limit: Mapped[int] = mapped_column(Integer, default=2000, nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
