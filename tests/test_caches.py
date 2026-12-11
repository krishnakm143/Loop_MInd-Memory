"""Caches: namespacing, outage back-off, LangCache tenant isolation (with a fake SDK)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from api.config import settings
from core.storage import perf_cache
from core.storage.langcache import LangCacheStore, request_fingerprint


def test_embedding_key_is_namespaced(monkeypatch):
    k1 = perf_cache._embedding_key("hello")
    monkeypatch.setattr(settings, "embedding_dimension", settings.embedding_dimension + 1)
    k2 = perf_cache._embedding_key("hello")
    monkeypatch.setattr(settings, "embedding_model", "openai")
    k3 = perf_cache._embedding_key("hello")
    assert len({k1, k2, k3}) == 3


async def test_perf_cache_roundtrip(backends):
    cache = perf_cache.get_perf_cache()
    assert await cache.set_embeddings_batch(["a", "b"], [[1.0, 2.0], [3.0, 4.0]])
    assert await cache.get_embeddings_batch(["b", "missing", "a"]) == {0: [3.0, 4.0], 2: [1.0, 2.0]}


async def test_perf_cache_backs_off_then_recovers(backends, redis_server, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(perf_cache.time, "monotonic", lambda: clock[0])
    cache = perf_cache.PerformanceCache()

    redis_server.connected = False
    assert await cache.get_embeddings_batch(["a"]) == {}  # no exception
    redis_server.connected = True
    assert cache._backing_off()  # still waiting

    clock[0] += 31  # back-off elapsed: Redis is tried again
    assert await cache.set_embeddings_batch(["a"], [[0.5]])
    assert await cache.get_embeddings_batch(["a"]) == {0: [0.5]}


def test_request_fingerprint_separates_tenants_and_requests():
    req = {"query_text": "q", "limit": 5}
    assert request_fingerprint("t1", "u", req) != request_fingerprint("t2", "u", req)
    assert request_fingerprint("t1", "u", req) != request_fingerprint("t1", "u", {**req, "limit": 6})
    assert request_fingerprint("t1", "u", {"limit": 5, "query_text": "q"}) == request_fingerprint("t1", "u", req)


class _FakeLangCache:
    """Behaves like a cache that (wrongly) returns a near-match from another tenant."""

    def __init__(self, entries):
        self.entries = entries

    async def search_async(self, **kwargs):
        return SimpleNamespace(data=self.entries)

    async def set_async(self, **kwargs):
        self.entries.append(
            SimpleNamespace(prompt=kwargs["prompt"], response=kwargs["response"], attributes=kwargs["attributes"])
        )


async def test_langcache_never_serves_other_tenant():
    pytest.importorskip("langcache")
    fp = request_fingerprint("tenant-a", "alice", {"q": 1})
    leaked = SimpleNamespace(prompt=fp, response=json.dumps({"results": ["secret"]}), attributes={"tenant_id": "tenant-b"})
    store = LangCacheStore()
    store.lang_cache, store._connected = _FakeLangCache([leaked]), True
    assert await store.get(fp, "tenant-a", "alice") is None


async def test_langcache_roundtrip_and_garbage():
    pytest.importorskip("langcache")
    store = LangCacheStore()
    store.lang_cache, store._connected = _FakeLangCache([]), True
    fp = request_fingerprint("tenant-a", "alice", {"q": 1})
    assert await store.set(fp, "tenant-a", "alice", {"results": [], "total": 0})
    assert await store.get(fp, "tenant-a", "alice") == {"results": [], "total": 0}

    store.lang_cache.entries[0].response = "not json"
    assert await store.get(fp, "tenant-a", "alice") is None


def test_langcache_disabled_without_credentials(monkeypatch):
    monkeypatch.setattr(settings, "enable_langcache", True)
    monkeypatch.setattr(settings, "langcache_api_key", None)
    assert LangCacheStore().connect() is False
