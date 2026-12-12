"""Redis cache client wrapper (JSON values, optional TTL)."""

from __future__ import annotations

import json
from typing import Any

import redis.asyncio as redis
import structlog

from core.storage.redis_client import get_redis

logger = structlog.get_logger()


class CacheStore:
    """Thin JSON cache on top of the shared async Redis client."""

    def __init__(self, client: redis.Redis | None = None) -> None:
        self._client = client

    @property
    def client(self) -> redis.Redis:
        return self._client or get_redis()

    async def connect(self) -> None:
        """Kept for backwards compatibility; the shared pool connects lazily."""
        await self.client.ping()

    async def disconnect(self) -> None:
        """No-op: the shared pool is closed on application shutdown."""
        return None

    async def get(self, key: str) -> Any | None:
        try:
            value = await self.client.get(key)
            return json.loads(value) if value else None
        except Exception as e:
            logger.warning("Cache get failed", key=key, error=str(e))
            return None

    async def set(self, key: str, value: Any, ttl: int | None = None) -> bool:
        try:
            serialized = json.dumps(value)
            if ttl:
                await self.client.setex(key, ttl, serialized)
            else:
                await self.client.set(key, serialized)
            return True
        except Exception as e:
            logger.warning("Cache set failed", key=key, error=str(e))
            return False

    async def delete(self, key: str) -> bool:
        try:
            await self.client.delete(key)
            return True
        except Exception as e:
            logger.warning("Cache delete failed", key=key, error=str(e))
            return False

    async def health_check(self) -> bool:
        try:
            return bool(await self.client.ping())
        except Exception:
            return False
