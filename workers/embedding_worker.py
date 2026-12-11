"""Embedding worker: pulls jobs from Redis, embeds chunks and stores them in Qdrant.

Run with ``python -m workers.embedding_worker`` (environment variables configure it).
"""

from __future__ import annotations

import argparse
import asyncio
import uuid
from typing import Any

import structlog
from qdrant_client.models import PointStruct
from sqlalchemy import select

from api.config import settings
from core.constants import MemoryType
from core.db.session import AsyncSessionLocal
from core.models.memory import Memory
from core.queue.job_queue import JobQueue
from core.storage.vector import VectorStore, chunk_point_id
from services.embedding_router import get_embeddings_batch

logger = structlog.get_logger()


def _chunk_texts(chunks: list[Any]) -> list[str]:
    texts: list[str] = []
    for chunk in chunks or []:
        text = chunk.get("text", "") if isinstance(chunk, dict) else chunk
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    return texts


async def process_embedding_job(
    job_data: dict[str, Any], vector_store: VectorStore | None = None
) -> dict[str, Any]:
    """Embed one memory's chunks and upsert them into its sector collection.

    Returns a status dict; never raises for expected failures.
    """
    memory_id = job_data.get("memory_id")
    if not memory_id:
        return {"status": "failed", "error": "Missing memory_id"}
    try:
        memory_uuid = uuid.UUID(str(memory_id))
    except ValueError:
        return {"status": "failed", "error": "Invalid memory_id"}

    vector_store = vector_store or VectorStore()

    async with AsyncSessionLocal() as session:
        memory = (
            await session.execute(select(Memory).where(Memory.memory_id == memory_uuid))
        ).scalar_one_or_none()
        if memory is None:
            return {"status": "failed", "error": "Memory not found"}
        if memory.status == "quarantined":
            # Quarantined content must never become retrievable.
            return {"status": "skipped", "reason": "Memory is quarantined"}

        # Trust the database over the job payload for tenant/sector.
        tenant_id = memory.tenant_id
        memory_type = memory.type if memory.type in MemoryType.values() else MemoryType.default()

        chunk_texts = _chunk_texts(job_data.get("chunks", []))
        if not chunk_texts and isinstance(memory.content, dict):
            chunk_texts = _chunk_texts([memory.content.get("normalized_text", "")])
        if not chunk_texts:
            return {"status": "skipped", "reason": "No chunks to embed"}

        embeddings = await get_embeddings_batch(chunk_texts)
        if len(embeddings) != len(chunk_texts):
            return {"status": "failed", "error": "Embedding generation failed"}

        collection_name = f"memories_{memory_type}"
        if not await vector_store.create_collection(collection_name, settings.embedding_dimension):
            return {"status": "failed", "error": "Could not create Qdrant collection"}

        created_at = memory.created_at.isoformat() if memory.created_at else None
        points = [
            PointStruct(
                id=chunk_point_id(str(memory_uuid), i),
                vector=embedding,
                payload={
                    "memory_id": str(memory_uuid),
                    "tenant_id": tenant_id,
                    "user_id": memory.user_id,
                    "chunk_index": i,
                    "chunk_text": text[:500],
                    "memory_type": memory_type,
                    "tags": list(memory.tags or []),
                    "trust_score": float(memory.trust_score),
                    "importance": float(memory.importance),
                    "created_at": created_at,
                },
            )
            for i, (text, embedding) in enumerate(zip(chunk_texts, embeddings, strict=True))
        ]
        if not await vector_store.upsert_points(collection_name, points):
            return {"status": "failed", "error": "Failed to store in Qdrant"}

        memory.status = "processed"
        # Reassign (not .append) so SQLAlchemy notices the JSON change.
        memory.provenance = [
            *(memory.provenance or []),
            {
                "step": "embedding",
                "vector_count": len(points),
                "collection": collection_name,
                "dimension": settings.embedding_dimension,
                "provider": settings.embedding_model,
            },
        ]
        await session.commit()

    logger.info("Embedding job completed", memory_id=str(memory_uuid), vectors=len(points))
    return {
        "status": "completed",
        "memory_id": str(memory_uuid),
        "vector_count": len(points),
        "collection": collection_name,
    }


async def run_worker(worker_id: str = "worker-1", poll_timeout: int = 5) -> None:
    """Consume jobs forever. Failed jobs go to the dead-letter list."""
    queue = JobQueue()
    logger.info("Starting embedding worker", worker_id=worker_id)
    if not await queue.health_check():
        logger.error("Redis queue not available - worker cannot start", worker_id=worker_id)
        return

    while True:
        job = await queue.dequeue_embedding_job(timeout=poll_timeout)
        if job is None:
            continue
        try:
            result = await process_embedding_job(job)
        except Exception as e:  # unexpected: keep the worker alive
            logger.exception("Embedding job crashed", worker_id=worker_id)
            result = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        if result.get("status") == "failed":
            await queue.mark_failed(job, str(result.get("error")))
            logger.warning("Embedding job failed", worker_id=worker_id, result=result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LoopMind embedding worker")
    parser.add_argument("--worker-id", default=f"worker-{uuid.uuid4().hex[:8]}")
    parser.add_argument("--poll-timeout", type=int, default=5, help="BRPOP timeout (s)")
    args = parser.parse_args()
    try:
        asyncio.run(run_worker(worker_id=args.worker_id, poll_timeout=args.poll_timeout))
    except KeyboardInterrupt:
        logger.info("Worker stopped")


if __name__ == "__main__":
    main()
