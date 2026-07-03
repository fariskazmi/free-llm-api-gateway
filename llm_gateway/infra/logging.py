"""Structured logging configuration using structlog."""

import logging
import re
import sys

import structlog

from llm_gateway.settings import gateway_settings as settings

REDACTED = "[redacted]"
SENSITIVE_KEY_PARTS = (
    "authorization",
    "cookie",
    "secret",
    "password",
    "api_key",
    "access_token",
    "refresh_token",
    "csrf_token",
    "reset_token",
    "verification_token",
    "password_reset_token",
)
SENSITIVE_EXACT_KEYS = {"key", "token"}
SENSITIVE_QUERY_PARAM_RE = re.compile(
    r"(?i)([?&](?:access_token|refresh_token|csrf_token|reset_token|verification_token|"
    r"password_reset_token|api_key|key|token|authorization|cookie)=)([^&#\s;]+)"
)
SENSITIVE_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(access_token|refresh_token|csrf_token|reset_token|verification_token|"
    r"password_reset_token|api_key|authorization|cookie|token|key)=([^&;\s]+)"
)
BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
# Credentials embedded in connection URLs, e.g. postgresql://user:password@host
# or redis://:password@host. Common in DB/Redis exception messages.
URL_CREDENTIALS_RE = re.compile(r"(://[^\s:/@]*:)([^\s/@]+)(@)")


def _is_sensitive_key(key: object) -> bool:
    normalized = str(key).replace("-", "_").lower()
    return normalized in SENSITIVE_EXACT_KEYS or any(
        part in normalized for part in SENSITIVE_KEY_PARTS
    )


def _redact_string(value: str) -> str:
    value = URL_CREDENTIALS_RE.sub(r"\1" + REDACTED + "@", value)
    value = SENSITIVE_QUERY_PARAM_RE.sub(r"\1" + REDACTED, value)
    value = SENSITIVE_ASSIGNMENT_RE.sub(r"\1=" + REDACTED, value)
    return BEARER_RE.sub("Bearer " + REDACTED, value)


def redact_sensitive_string(value: str) -> str:
    """Redact secrets from a free-form string before storing or returning it."""
    return _redact_string(value)


def format_exception_for_log(exc: BaseException) -> str:
    """Return a redacted exception string that still has useful type information."""
    message = redact_sensitive_string(str(exc).strip())
    exc_type = type(exc).__name__
    return f"{exc_type}: {message}" if message else exc_type


def _redact(value):
    if isinstance(value, dict):
        return {
            key: REDACTED if _is_sensitive_key(key) else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact(item) for item in value)
    if isinstance(value, str):
        return _redact_string(value)
    return value


def redact_sensitive_values(_logger, _method_name, event_dict):
    """Structlog processor that removes auth secrets from structured events."""
    return _redact(event_dict)


def setup_logging(stream=None) -> None:
    """Configure structlog for the application.

    - Production: JSON output for machine parsing
    - Development: Colored, human-readable console output
    """
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
        redact_sensitive_values,
    ]

    if settings.is_production:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))

    # Quiet noisy libraries
    for name in (
        "uvicorn.access",
        "httpx",
        "httpcore",
        "celery",
        "celery.worker.pidbox",
        "celery.worker.consumer",
        "kombu.pidbox",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)


def setup_worker_logging() -> None:
    """Configure shared logging inside Celery worker processes."""
    setup_logging()


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Get a structured logger instance."""
    return structlog.get_logger(name)
