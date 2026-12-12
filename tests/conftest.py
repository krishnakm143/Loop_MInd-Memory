"""Shared fixtures: the whole stack runs offline.

* Postgres  -> SQLite in memory (aiosqlite, one shared connection)
* Redis     -> fakeredis
* Qdrant    -> qdrant-client's embedded ``:memory:`` engine
* Neo4j     -> ``GRAPH_BACKEND=none`` (NullGraphStore)
* Embeddings-> the local deterministic hashing model (no API key, no network)

The environment is set *before* anything imports ``api.config``.
Tests marked ``integration`` need real services and are skipped unless
``LOOPMIND_INTEGRATION=1``.
"""

from __future__ import annotations

import os

_TEST_ENV = {
    "ENVIRONMENT": "test",
    "DATABASE_URL": "sqlite+aiosqlite:///:memory:",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": ":memory:",
    "GRAPH_BACKEND": "none",
    "EMBEDDING_MODEL": "local",
    "EMBEDDING_DIMENSION": "256",
    "JWT_SECRET_KEY": "test-only-secret-key-that-is-long-enough-0123456789",
    "ENABLE_DEV_AUTH": "true",
    "WARMUP_CONNECTIONS": "false",
    "ENABLE_LANGCACHE": "false",
    "OPENAI_API_KEY": "",
}
_INTEGRATION = os.environ.get("LOOPMIND_INTEGRATION") == "1"
for _key, _value in _TEST_ENV.items():
    if _INTEGRATION:
        os.environ.setdefault(_key, _value)  # keep the real service URLs
    else:
        os.environ[_key] = _value

from collections.abc import AsyncIterator, Callable  # noqa: E402

import fakeredis  # noqa: E402
import httpx  # noqa: E402
import pytest  # noqa: E402
from qdrant_client import AsyncQdrantClient  # noqa: E402

import core.storage.graph as graph_module  # noqa: E402
import core.storage.perf_cache as perf_cache_module  # noqa: E402
from api.routes.v1.auth import create_access_token  # noqa: E402
from core.db.session import engine, init_db  # noqa: E402
from core.storage.redis_client import set_redis_client  # noqa: E402
from core.storage.vector import set_qdrant_client  # noqa: E402

# Module-level singletons that may cache a client between tests.
_SINGLETONS = [
    ("services.hybrid_retriever", "_retriever"),
    ("services.smart_updater", "_smart_updater"),
    ("services.turbo_retriever", "_turbo_retriever"),
    ("services.speed_cache", "_speed_cache"),
    ("services.hsg_builder", "_hsg_builder"),
    ("services.context_assembler", "_assembler"),
    ("core.storage.langcache", "_langcache_store"),
    ("core.storage.connections", "_pool_manager"),
]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _INTEGRATION:
        return
    skip = pytest.mark.skip(reason="needs live services; set LOOPMIND_INTEGRATION=1")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


def _reset_singletons() -> None:
    import importlib

    for module_name, attr in _SINGLETONS:
        module = importlib.import_module(module_name)
        setattr(module, attr, None)
    perf_cache_module._perf_cache = None
    graph_module.set_graph_store(None)


@pytest.fixture
def redis_server() -> fakeredis.FakeServer:
    """Set ``redis_server.connected = False`` to simulate a Redis outage."""
    return fakeredis.FakeServer()


@pytest.fixture
async def fake_redis(redis_server) -> AsyncIterator[fakeredis.FakeAsyncRedis]:
    client = fakeredis.FakeAsyncRedis(server=redis_server, decode_responses=True)
    set_redis_client(client)
    yield client
    set_redis_client(None)
    await client.aclose()


@pytest.fixture
async def qdrant() -> AsyncIterator[AsyncQdrantClient]:
    client = AsyncQdrantClient(location=":memory:")
    set_qdrant_client(client)
    yield client
    set_qdrant_client(None)
    await client.close()


@pytest.fixture
async def db() -> AsyncIterator[None]:
    """Fresh in-memory database per test."""
    await init_db()
    yield
    await engine.dispose()  # drops the in-memory database


@pytest.fixture
async def backends(fake_redis, qdrant, db) -> AsyncIterator[None]:
    _reset_singletons()
    yield
    _reset_singletons()


@pytest.fixture
async def client(backends) -> AsyncIterator[httpx.AsyncClient]:
    """HTTP client bound to the ASGI app (no lifespan: fixtures provide the backends)."""
    from api.main import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c


@pytest.fixture
def make_token() -> Callable[..., str]:
    def _make(user_id: str = "alice", tenant_id: str = "tenant-a", **kwargs) -> str:
        return create_access_token(user_id=user_id, tenant_id=tenant_id, **kwargs)

    return _make


@pytest.fixture
def auth_headers(make_token) -> dict[str, str]:
    return {"Authorization": f"Bearer {make_token()}"}
