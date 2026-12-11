"""Vector database wrapper for Qdrant (async client, ``query_points`` API).

``QDRANT_URL=":memory:"`` uses qdrant-client's embedded local engine, so the full
vector path can run offline in tests and demos without a Qdrant server.
"""

from __future__ import annotations

import uuid
from typing import Any

import structlog
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.models import Distance, PointStruct, VectorParams

from api.config import settings

logger = structlog.get_logger()

_client: AsyncQdrantClient | None = None

# Namespace for deterministic chunk point IDs (Qdrant IDs must be uint64 or UUID).
_POINT_NAMESPACE = uuid.UUID("6f1c2b5e-8a59-4c1e-9a52-0c8f3e7d1a42")


def chunk_point_id(memory_id: str, chunk_index: int) -> str:
    """Deterministic, Qdrant-valid point ID for ``(memory_id, chunk_index)``.

    Re-embedding the same memory overwrites its points instead of duplicating them.
    """
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{memory_id}:{chunk_index}"))


def get_qdrant_client() -> AsyncQdrantClient:
    """Process-wide async Qdrant client."""
    global _client
    if _client is None:
        if settings.qdrant_url == ":memory:":
            _client = AsyncQdrantClient(location=":memory:")
        else:
            api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
            _client = AsyncQdrantClient(url=settings.qdrant_url, api_key=api_key, timeout=10)
    return _client


def set_qdrant_client(client: AsyncQdrantClient | None) -> None:
    global _client
    _client = client


async def close_qdrant() -> None:
    global _client
    if _client is not None:
        try:
            await _client.close()
        finally:
            _client = None


def build_filter(spec: dict[str, Any] | models.Filter | None) -> models.Filter | None:
    """Convert ``{"must": [{"key": k, "match": {"value"|"any": v}}]}`` into a Qdrant Filter."""
    if spec is None or isinstance(spec, models.Filter):
        return spec
    conditions: list[models.Condition] = []
    for cond in spec.get("must", []):
        match = cond.get("match", {})
        if "any" in match:
            m: Any = models.MatchAny(any=list(match["any"]))
        else:
            m = models.MatchValue(value=match["value"])
        conditions.append(models.FieldCondition(key=cond["key"], match=m))
    return models.Filter(must=conditions) if conditions else None


class VectorStore:
    """Wrapper for Qdrant vector database operations."""

    def __init__(self, client: AsyncQdrantClient | None = None) -> None:
        self._client = client

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client or get_qdrant_client()

    async def create_collection(
        self, collection_name: str, vector_size: int, distance: Distance = Distance.COSINE
    ) -> bool:
        """Create a collection if it does not exist. Returns False on error."""
        try:
            if await self.client.collection_exists(collection_name):
                return True
            await self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=distance),
            )
            # Tenant filtering happens on every query: index the payload field.
            await self.client.create_payload_index(
                collection_name=collection_name,
                field_name="tenant_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            return True
        except Exception as e:
            if await self._exists_quietly(collection_name):  # lost a creation race
                return True
            logger.warning(
                "Failed to create Qdrant collection", collection_name=collection_name, error=str(e)
            )
            return False

    async def _exists_quietly(self, collection_name: str) -> bool:
        try:
            return await self.client.collection_exists(collection_name)
        except Exception:
            return False

    async def upsert_points(self, collection_name: str, points: list[PointStruct]) -> bool:
        try:
            await self.client.upsert(collection_name=collection_name, points=points, wait=True)
            return True
        except Exception as e:
            logger.error("Error upserting points", collection=collection_name, error=str(e))
            return False

    async def delete_memory(self, collection_name: str, memory_id: str) -> bool:
        """Delete all chunk points of one memory."""
        try:
            await self.client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=build_filter(
                        {"must": [{"key": "memory_id", "match": {"value": memory_id}}]}
                    )
                ),
            )
            return True
        except Exception as e:
            logger.warning("Error deleting points", collection=collection_name, error=str(e))
            return False

    async def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 10,
        filter: dict[str, Any] | models.Filter | None = None,
    ) -> list[dict[str, Any]]:
        """Nearest-neighbour search (``query_points``; ``search`` was removed upstream).

        Returns ``[]`` if the collection does not exist yet or Qdrant is unavailable.
        """
        try:
            response = await self.client.query_points(
                collection_name=collection_name,
                query=query_vector,
                limit=limit,
                query_filter=build_filter(filter),
                with_payload=True,
            )
        except Exception as e:
            logger.warning("Vector search failed", collection=collection_name, error=str(e))
            return []
        return [
            {"id": point.id, "score": point.score, "payload": point.payload or {}}
            for point in response.points
        ]

    async def health_check(self) -> bool:
        try:
            await self.client.get_collections()
            return True
        except Exception:
            return False
