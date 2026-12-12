"""End-to-end offline pipeline: ingest -> embedding worker -> Qdrant -> query.

Runs entirely in-process: local hashing embeddings, embedded Qdrant, SQLite, fakeredis.
"""

from __future__ import annotations

import uuid

from sqlalchemy import select, update

from core.constants import MemoryType
from core.db.session import AsyncSessionLocal
from core.models.memory import Memory
from core.queue.job_queue import JobQueue
from workers.embedding_worker import process_embedding_job

ALL_SECTORS = list(MemoryType.values())


def _headers(make_token, user: str, tenant: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {make_token(user, tenant)}"}


async def _ingest(client, headers, content: str, **extra) -> str:
    r = await client.post("/v1/memories", json={"content": content, **extra}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["memory_id"]


async def _drain_queue() -> list[dict]:
    queue = JobQueue()
    results = []
    while (job := await queue.dequeue_embedding_job(timeout=0)) is not None:
        results.append(await process_embedding_job(job))
    return results


async def _query(client, headers, text: str, **extra) -> dict:
    r = await client.post("/v1/query", json={"query_text": text, **extra}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


async def test_ingest_embed_query_roundtrip(client, make_token):
    alice = _headers(make_token, "alice", "tenant-a")
    memory_id = await _ingest(client, alice, "Our production database is PostgreSQL 17 on AWS.")
    results = await _drain_queue()
    assert [r["status"] for r in results] == ["completed"]

    async with AsyncSessionLocal() as session:
        memory = (
            await session.execute(select(Memory).where(Memory.memory_id == uuid.UUID(memory_id)))
        ).scalar_one()
        assert memory.status == "processed"

    body = await _query(client, alice, "Which database runs in production?", sectors=ALL_SECTORS)
    assert memory_id in [r["memory_id"] for r in body["results"]]


async def test_query_never_returns_other_tenants_memories(client, make_token):
    alice = _headers(make_token, "alice", "tenant-a")
    mallory = _headers(make_token, "mallory", "tenant-b")
    secret = "The acquisition of Initech closes on 3 March; keep this confidential."
    alice_id = await _ingest(client, alice, secret)
    mallory_id = await _ingest(client, mallory, "Initech acquisition notes for March.")
    await _drain_queue()


    seen_by_mallory = [r["memory_id"] for r in (await _query(client, mallory, secret, sectors=ALL_SECTORS))["results"]]
    assert alice_id not in seen_by_mallory
    assert mallory_id in seen_by_mallory

    r = await client.post(
        "/v1/query/context",
        json={"query_text": "Initech acquisition March", "sectors": ALL_SECTORS},
        headers=mallory,
    )
    assert r.status_code == 200, r.text
    assert "confidential" not in r.json()["context"]


async def test_quarantined_after_indexing_is_hidden(client, make_token):
    alice = _headers(make_token, "alice", "tenant-a")
    memory_id = await _ingest(client, alice, "The staging server password rotation happens monthly.")
    await _drain_queue()
    async with AsyncSessionLocal() as session:
        await session.execute(
            update(Memory).where(Memory.memory_id == uuid.UUID(memory_id)).values(status="quarantined")
        )
        await session.commit()
    body = await _query(client, alice, "staging server password rotation", sectors=ALL_SECTORS)
    assert memory_id not in [r["memory_id"] for r in body["results"]]


async def test_worker_skips_quarantined_and_bad_jobs(backends):
    assert (await process_embedding_job({}))["status"] == "failed"
    assert (await process_embedding_job({"memory_id": "../../etc"}))["status"] == "failed"
    assert (await process_embedding_job({"memory_id": str(uuid.uuid4())}))["status"] == "failed"

    async with AsyncSessionLocal() as session:
        memory = Memory(
            tenant_id="t", user_id="u", type="semantic", content={"normalized_text": "x"},
            status="quarantined", trust_score=0.0, importance=0.5, version=1, tags=[], provenance=[],
        )
        session.add(memory)
        await session.commit()
        job = {"memory_id": str(memory.memory_id), "chunks": ["x"]}
    assert (await process_embedding_job(job))["status"] == "skipped"


async def test_worker_ignores_tenant_in_job_payload(client, make_token, qdrant):
    alice = _headers(make_token, "alice", "tenant-a")
    memory_id = await _ingest(client, alice, "Quarterly revenue grew twelve percent.")
    job = await JobQueue().dequeue_embedding_job(timeout=0)
    job["tenant_id"] = "tenant-b"  # forged job payload
    assert (await process_embedding_job(job))["status"] == "completed"
    collections = (await qdrant.get_collections()).collections
    for collection in collections:
        points, _ = await qdrant.scroll(collection.name, with_payload=True)
        for point in points:
            if point.payload["memory_id"] == memory_id:
                assert point.payload["tenant_id"] == "tenant-a"


async def test_malformed_job_is_dead_lettered(backends, fake_redis):
    await fake_redis.lpush("embedding_jobs", "{not json")
    assert await JobQueue().dequeue_embedding_job(timeout=0) is None
    assert await fake_redis.llen("embedding_jobs:dead") == 1


async def test_query_validation(client, auth_headers):
    bad = [
        {"query_text": ""},
        {"query_text": "   "},
        {"query_text": "x" * 2001},
        {"query_text": "ok", "limit": 0},
        {"query_text": "ok", "limit": 10_000},
        {"query_text": "ok", "sectors": ["semantic", "DROP TABLE"]},
        {"query_text": "ok", "filters": {"tenant_id": "tenant-b"}},
        {"query_text": "ok", "graph_hops": 5},
    ]
    for payload in bad:
        r = await client.post("/v1/query", json=payload, headers=auth_headers)
        assert r.status_code == 422, payload


async def test_qdrant_outage_degrades_to_empty_results(client, auth_headers, qdrant, monkeypatch):
    async def boom(*args, **kwargs):
        raise ConnectionError("qdrant down")

    monkeypatch.setattr(qdrant, "query_points", boom)
    body = await _query(client, auth_headers, "anything at all")
    assert body["results"] == []


async def test_query_with_redis_down_still_works(client, auth_headers, redis_server):
    redis_server.connected = False
    body = await _query(client, auth_headers, "anything at all")
    assert body["total"] == 0
