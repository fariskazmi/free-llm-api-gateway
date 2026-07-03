"""Per-provider RPM/RPD rate-limit registry (P1 Task 5).

Two-stage configuration: `AI_PROVIDER_RATE_LIMITS` publishes each provider's
raw free-tier ceiling as reported by its docs; `effective_limits()` shrinks
that by `AI_RATE_LIMIT_SAFETY_FACTOR` before anything is handed to the
admission primitives (RateBucket in rate_bucket.py). The margin absorbs
published-limit drift and reset-anchor differences (rate_bucket.py's RPD
counter is UTC-day; a provider whose day resets elsewhere gets headroom from
this factor instead of an exact-anchor match).

Pure parsing/arithmetic -- no I/O, no redis -- by design: this is read on
every `effective_limits()` call (e.g. once per admission attempt), so it
must stay cheap and never raise.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_gateway.settings import GatewaySettings

logger = logging.getLogger(__name__)


def parse_provider_rate_limits(raw: str) -> dict[str, tuple[int, int]]:
    """Parse `AI_PROVIDER_RATE_LIMITS`-style config into `{provider: (rpm, rpd)}`.

    Format: comma-separated `name=RPM/RPD` entries; surrounding whitespace
    around commas, `=`, and `/` is tolerated. Malformed entries (no `=`, no
    `/`, empty provider name, or non-integer RPM/RPD) are logged at WARNING
    via the module logger and skipped -- this must never raise, since a
    single typo'd entry in an env var can't be allowed to take the process
    down at settings-load time. Duplicate provider names: the last entry
    wins (later assignment overwrites earlier in the returned dict).
    """
    limits: dict[str, tuple[int, int]] = {}
    for chunk in raw.split(","):
        entry = chunk.strip()
        if not entry:
            continue
        if "=" not in entry:
            logger.warning(
                "skipping malformed AI_PROVIDER_RATE_LIMITS entry (missing '='): %r", entry
            )
            continue
        provider_raw, _, values_raw = entry.partition("=")
        provider = provider_raw.strip()
        values = values_raw.strip()
        if not provider:
            logger.warning(
                "skipping malformed AI_PROVIDER_RATE_LIMITS entry (empty provider name): %r",
                entry,
            )
            continue
        if "/" not in values:
            logger.warning(
                "skipping malformed AI_PROVIDER_RATE_LIMITS entry for %r (missing '/'): %r",
                provider, entry,
            )
            continue
        rpm_raw, _, rpd_raw = values.partition("/")
        try:
            rpm = int(rpm_raw.strip())
            rpd = int(rpd_raw.strip())
        except ValueError:
            logger.warning(
                "skipping malformed AI_PROVIDER_RATE_LIMITS entry for %r "
                "(RPM/RPD must be integers): %r",
                provider, entry,
            )
            continue
        limits[provider] = (rpm, rpd)
    return limits


def effective_limits(provider: str, settings: "GatewaySettings") -> tuple[int, int]:
    """Resolve the (rpm, rpd) admission ceiling for `provider`.

    Looks `provider` up in the parsed `AI_PROVIDER_RATE_LIMITS`; providers
    absent from that registry fall back to
    (`AI_RATE_LIMIT_DEFAULT_RPM`, `AI_RATE_LIMIT_DEFAULT_RPD`). The result is
    then scaled by `AI_RATE_LIMIT_SAFETY_FACTOR` (multiplicatively, then
    floored) so consumers only ever see the already-shrunk numbers. Both
    outputs are clamped to a minimum of 1: a published limit low enough that
    the safety factor floors it to 0 must not permanently starve the lane
    (RateBucket treats rpm<=0 as "deny for a full window" -- see
    rate_bucket.py -- which is a very different, much worse failure mode
    than "rate limited to 1/interval").
    """
    parsed = parse_provider_rate_limits(settings.AI_PROVIDER_RATE_LIMITS)
    rpm, rpd = parsed.get(
        provider, (settings.AI_RATE_LIMIT_DEFAULT_RPM, settings.AI_RATE_LIMIT_DEFAULT_RPD)
    )
    factor = settings.AI_RATE_LIMIT_SAFETY_FACTOR
    safe_rpm = max(1, math.floor(rpm * factor))
    safe_rpd = max(1, math.floor(rpd * factor))
    return safe_rpm, safe_rpd
