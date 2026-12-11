"""Shared async Redis client (redis-py ``redis.asyncio``).

One connection pool per process instead of a new client per request. Tests can
inject a fake (e.g. ``fakeredis.FakeAsyncRedis``) with :func:`set_redis_client`.
"""

from __future__ import annotations

import redis.asyncio as redis

from api.config import settings

_client: redis.Redis | None = None


def get_redis() -> redis.Redis:
    """Return the process-wide async Redis client (created lazily, connects on first use)."""
    global _client
    if _client is None:
        _client = redis.from_url(
            settings.redis_dsn,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=10,
            health_check_interval=30,
        )
    return _client


def set_redis_client(client: redis.Redis | None) -> None:
    """Replace the shared client (used by tests and by the worker)."""
    global _client
    _client = client


async def close_redis() -> None:
    """Close the shared client and its pool."""
    global _client
    if _client is not None:
        try:
            await _client.aclose()
        finally:
            _client = None
