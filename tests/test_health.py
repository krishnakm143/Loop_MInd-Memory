"""Health endpoints against the offline backends."""

from __future__ import annotations


async def test_root(client):
    r = await client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "running"


async def test_health_check(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "healthy", "service": "LoopMind_Memory-api"}


async def test_health_db(client):
    r = await client.get("/health/db")
    assert r.json()["status"] == "healthy"


async def test_health_redis(client):
    r = await client.get("/health/redis")
    assert r.json() == {"status": "healthy", "service": "redis"}


async def test_health_qdrant(client):
    r = await client.get("/health/qdrant")
    assert r.json() == {"status": "healthy", "service": "qdrant"}


async def test_health_graph_disabled_is_healthy(client):
    r = await client.get("/health/neo4j")
    assert r.json()["status"] == "healthy"


async def test_health_redis_outage_reports_unhealthy_without_details(client, redis_server):
    redis_server.connected = False  # every command now raises ConnectionError
    r = await client.get("/health/redis")
    body = r.json()
    assert r.status_code == 200
    assert body["status"] == "unhealthy"
    assert "localhost" not in str(body)
