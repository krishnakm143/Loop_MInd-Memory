"""Optional Redis LangCache wrapper for caching query responses.

Safety notes (the previous version had both problems):
- Entries are looked up with the EXACT strategy on a hash of the full request,
  and scoped with ``tenant_id``/``user_id`` attributes. A purely *semantic* match
  on "tenant:query" text could return another tenant's results.
- Values are stored as JSON and decoded on read (``str(dict)`` was not parseable,
  so the cache never actually hit).

Requires the ``langcache`` extra and ``ENABLE_LANGCACHE=true`` with an API key and
cache id. The LangCache instance must have ``tenant_id`` and ``user_id``
configured as attributes.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import structlog

from api.config import settings

logger = structlog.get_logger()

CACHE_TTL_MS = 5 * 60 * 1000


def request_fingerprint(tenant_id: str, user_id: str, request: dict[str, Any]) -> str:
    """Stable hash of everything that influences a query's results."""
    canonical = json.dumps(
        {"tenant_id": tenant_id, "user_id": user_id, "request": request},
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


class LangCacheStore:
    """Thin async wrapper around the LangCache SDK."""

    def __init__(self) -> None:
        self.lang_cache: Any = None
        self._connected = False

    def connect(self) -> bool:
        if not settings.enable_langcache:
            return False
        api_key = settings.langcache_api_key.get_secret_value() if settings.langcache_api_key else ""
        if not api_key or not settings.langcache_cache_id:
            logger.warning("LangCache enabled but LANGCACHE_API_KEY/LANGCACHE_CACHE_ID missing")
            return False
        try:
            from langcache import LangCache  # optional dependency
        except ImportError:
            logger.warning("LangCache enabled but the 'langcache' package is not installed")
            return False
        try:
            self.lang_cache = LangCache(
                server_url=settings.langcache_server_url,
                cache_id=settings.langcache_cache_id,
                api_key=api_key,
                timeout_ms=2_000,
            )
            self._connected = True
            return True
        except Exception as e:
            logger.error("Failed to initialise LangCache", error=str(e))
            return False

    def disconnect(self) -> None:
        self.lang_cache = None
        self._connected = False

    def health_check(self) -> bool:
        return self._connected and self.lang_cache is not None

    async def get(self, fingerprint: str, tenant_id: str, user_id: str) -> dict[str, Any] | None:
        if not self.health_check():
            return None
        try:
            from langcache.models import SearchStrategy

            response = await self.lang_cache.search_async(
                prompt=fingerprint,
                search_strategies=[SearchStrategy.EXACT],
                attributes={"tenant_id": tenant_id, "user_id": user_id},
                max_results=1,
            )
        except Exception as e:
            logger.warning("LangCache search failed", error=str(e))
            return None
        for entry in getattr(response, "data", None) or []:
            attrs = entry.attributes or {}
            if entry.prompt != fingerprint or attrs.get("tenant_id") != tenant_id:
                continue  # defence in depth: never serve another tenant's entry
            try:
                value = json.loads(entry.response)
            except (TypeError, ValueError):
                return None
            return value if isinstance(value, dict) else None
        return None

    async def set(
        self, fingerprint: str, tenant_id: str, user_id: str, value: dict[str, Any]
    ) -> bool:
        if not self.health_check():
            return False
        try:
            await self.lang_cache.set_async(
                prompt=fingerprint,
                response=json.dumps(value, default=str),
                attributes={"tenant_id": tenant_id, "user_id": user_id},
                ttl_millis=CACHE_TTL_MS,
            )
            return True
        except Exception as e:
            logger.warning("LangCache set failed", error=str(e))
            return False


_langcache_store: LangCacheStore | None = None


def get_langcache_store() -> LangCacheStore:
    global _langcache_store
    if _langcache_store is None:
        _langcache_store = LangCacheStore()
        _langcache_store.connect()
    return _langcache_store
