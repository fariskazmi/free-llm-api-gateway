"""Async Redis client."""

import redis.asyncio as redis

from llm_gateway.settings import gateway_settings as settings

_redis_client: redis.Redis | None = None


def get_redis_client() -> redis.Redis:
    """Return the shared Redis client, constructing it only when needed."""
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.from_url(
            settings.app_redis_url,
            decode_responses=True,
            max_connections=settings.REDIS_MAX_CONNECTIONS,
            socket_timeout=settings.REDIS_SOCKET_TIMEOUT_SECONDS,
            socket_connect_timeout=settings.REDIS_SOCKET_TIMEOUT_SECONDS,
        )
    return _redis_client


class RedisClientProxy:
    """Compatibility proxy for legacy direct imports."""

    def __getattr__(self, name: str):
        return getattr(get_redis_client(), name)

    async def delete(self, *args, **kwargs):
        return await get_redis_client().delete(*args, **kwargs)

    async def expire(self, *args, **kwargs):
        return await get_redis_client().expire(*args, **kwargs)

    async def get(self, *args, **kwargs):
        return await get_redis_client().get(*args, **kwargs)

    async def llen(self, *args, **kwargs):
        return await get_redis_client().llen(*args, **kwargs)

    async def publish(self, *args, **kwargs):
        return await get_redis_client().publish(*args, **kwargs)

    async def set(self, *args, **kwargs):
        return await get_redis_client().set(*args, **kwargs)


redis_client = RedisClientProxy()
