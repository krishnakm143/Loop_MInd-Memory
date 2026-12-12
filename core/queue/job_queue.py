"""Redis-backed job queue for background embedding jobs (async, redis.asyncio).

Jobs are JSON documents pushed to a Redis list. Jobs that fail are moved to a
dead-letter list so they are not silently lost.
"""

from __future__ import annotations

import json
from typing import Any

import structlog

from core.storage.redis_client import get_redis

logger = structlog.get_logger()

QUEUE_NAME = "embedding_jobs"
DEAD_LETTER_QUEUE = "embedding_jobs:dead"


class JobQueue:
    """Async Redis list based FIFO job queue."""

    def __init__(self, queue_name: str = QUEUE_NAME) -> None:
        self.queue_name = queue_name
        self.dead_letter_name = f"{queue_name}:dead"

    @property
    def redis(self):
        return get_redis()

    async def enqueue_embedding_job(
        self,
        memory_id: str,
        tenant_id: str,
        user_id: str,
        content: dict[str, Any],
        memory_type: str,
        chunks: list[str],
    ) -> bool:
        """Enqueue an embedding job. Returns False (never raises) if Redis is unavailable."""
        job = {
            "memory_id": memory_id,
            "tenant_id": tenant_id,
            "user_id": user_id,
            "content": content,
            "memory_type": memory_type,
            "chunks": chunks,
            "job_type": "embedding",
        }
        try:
            await self.redis.lpush(self.queue_name, json.dumps(job))
            logger.info("Embedding job enqueued", memory_id=memory_id, chunk_count=len(chunks))
            return True
        except Exception as e:
            logger.error("Failed to enqueue embedding job", memory_id=memory_id, error=str(e))
            return False

    async def dequeue_embedding_job(self, timeout: int = 0) -> dict[str, Any] | None:
        """Pop the oldest job (blocking up to ``timeout`` seconds when > 0)."""
        try:
            if timeout > 0:
                result = await self.redis.brpop([self.queue_name], timeout=timeout)
                raw = result[1] if result else None
            else:
                raw = await self.redis.rpop(self.queue_name)
        except Exception as e:
            logger.error("Failed to dequeue embedding job", error=str(e))
            return None
        if not raw:
            return None
        try:
            job = json.loads(raw)
        except json.JSONDecodeError:
            logger.error("Dropping malformed job payload", preview=str(raw)[:80])
            await self._dead_letter({"raw": str(raw)[:10_000]}, "malformed JSON")
            return None
        if not isinstance(job, dict):
            await self._dead_letter({"raw": str(raw)[:10_000]}, "job is not an object")
            return None
        return job

    async def mark_failed(self, job: dict[str, Any], error: str) -> None:
        """Move a failed job to the dead-letter list."""
        await self._dead_letter(job, error)

    async def _dead_letter(self, job: dict[str, Any], error: str) -> None:
        try:
            await self.redis.lpush(
                self.dead_letter_name, json.dumps({"job": job, "error": error[:500]})
            )
        except Exception as e:  # pragma: no cover - best effort
            logger.error("Failed to dead-letter job", error=str(e))

    async def get_queue_length(self) -> int:
        try:
            return int(await self.redis.llen(self.queue_name))
        except Exception as e:
            logger.error("Failed to get queue length", error=str(e))
            return 0

    async def health_check(self) -> bool:
        try:
            return bool(await self.redis.ping())
        except Exception as e:
            logger.warning("Redis queue health check failed", error=str(e))
            return False
