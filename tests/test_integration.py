"""Live-service smoke tests. Skipped unless LOOPMIND_INTEGRATION=1.

Start the services with ``docker compose up -d postgres redis qdrant neo4j`` and export
DATABASE_URL / REDIS_URL / QDRANT_URL / NEO4J_* / GRAPH_BACKEND=neo4j first.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


async def test_postgres_reachable():
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    from api.config import settings

    engine = create_async_engine(settings.database_url)
    try:
        async with engine.connect() as conn:
            assert (await conn.execute(text("SELECT 1"))).scalar() == 1
    finally:
        await engine.dispose()


async def test_redis_reachable():
    import redis.asyncio as redis

    from api.config import settings

    client = redis.from_url(settings.redis_dsn)
    try:
        assert await client.ping()
    finally:
        await client.aclose()


async def test_qdrant_reachable():
    from qdrant_client import AsyncQdrantClient

    from api.config import settings

    client = AsyncQdrantClient(url=settings.qdrant_url)
    try:
        await client.get_collections()
    finally:
        await client.close()


async def test_neo4j_reachable():
    from core.storage.graph import GraphStore

    store = GraphStore()
    try:
        healthy, error = await store.health_check()
        assert healthy, error
    finally:
        await store.close()
