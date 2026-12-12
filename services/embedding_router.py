"""Embedding router.

Providers:
- ``local``  (default): deterministic feature-hashing embeddings from
  ``services.fast_embeddings``. No network, no key; lexical rather than truly
  semantic, but stable and good enough for offline tests and demos.
- ``openai``: OpenAI ``/v1/embeddings`` (``text-embedding-3-small`` by default).
  Requires ``OPENAI_API_KEY``; failures raise instead of silently returning
  zero vectors (which used to poison the vector index).

Results are cached in Redis via the performance cache (namespaced per model).
"""

from __future__ import annotations

import httpx
import structlog

from api.config import settings
from core.storage.perf_cache import get_perf_cache
from services.fast_embeddings import get_fast_generator

logger = structlog.get_logger()

# OpenAI's embedding endpoint accepts at most 8192 tokens per input; ~4 chars/token.
MAX_INPUT_CHARS = 30_000


class EmbeddingError(RuntimeError):
    """Raised when the configured embedding provider cannot produce vectors."""


def _local_embed(texts: list[str]) -> list[list[float]]:
    # One shared feature space for all sectors so queries match memories of any sector.
    generator = get_fast_generator(settings.embedding_dimension)
    return [generator.generate(t, sector="semantic").astype(float).tolist() for t in texts]


async def _openai_embed(texts: list[str]) -> list[list[float]]:
    if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value():
        raise EmbeddingError("EMBEDDING_MODEL=openai but OPENAI_API_KEY is not set")
    batch_size = min(settings.embedding_batch_size, 2048)
    vectors: list[list[float]] = []
    async with httpx.AsyncClient(
        base_url=settings.openai_base_url, timeout=settings.embedding_timeout_seconds
    ) as client:
        for start in range(0, len(texts), batch_size):
            batch = [t[:MAX_INPUT_CHARS] for t in texts[start : start + batch_size]]
            payload: dict = {"model": settings.openai_embedding_model, "input": batch}
            if settings.openai_embedding_model.startswith("text-embedding-3"):
                payload["dimensions"] = settings.embedding_dimension
            try:
                response = await client.post(
                    "/embeddings",
                    headers={
                        "Authorization": f"Bearer {settings.openai_api_key.get_secret_value()}"
                    },
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()["data"]
            except (httpx.HTTPError, KeyError, ValueError) as e:
                raise EmbeddingError(f"OpenAI embedding request failed: {e}") from e
            data.sort(key=lambda item: item["index"])
            vectors.extend(item["embedding"] for item in data)
    if len(vectors) != len(texts):
        raise EmbeddingError("OpenAI returned a different number of embeddings than inputs")
    return vectors


async def _embed_uncached(texts: list[str]) -> list[list[float]]:
    if settings.embedding_model == "local":
        return _local_embed(texts)
    if settings.embedding_model == "openai":
        return await _openai_embed(texts)
    raise EmbeddingError(f"Embedding provider {settings.embedding_model!r} is not implemented")


async def get_embedding(text: str) -> list[float]:
    """Embed a single text."""
    return (await get_embeddings_batch([text]))[0]


async def get_embeddings_batch(texts: list[str], use_cache: bool = True) -> list[list[float]]:
    """Embed a batch of texts, preserving order.

    Empty / whitespace-only inputs are embedded as the empty string by the local
    provider and rejected for remote providers (they reject empty input anyway).
    """
    if not texts:
        return []
    cleaned = [(t or "").strip() for t in texts]
    if settings.embedding_model != "local" and not all(cleaned):
        raise EmbeddingError("Cannot embed empty text")

    cache = get_perf_cache()
    cached: dict[int, list[float]] = {}
    if use_cache and settings.embedding_model != "local":
        # Local embeddings cost microseconds; a Redis round-trip would be slower.
        cached = await cache.get_embeddings_batch(cleaned)

    missing = [i for i in range(len(cleaned)) if i not in cached]
    fresh: dict[int, list[float]] = {}
    if missing:
        vectors = await _embed_uncached([cleaned[i] for i in missing])
        fresh = dict(zip(missing, vectors, strict=True))
        if use_cache and settings.embedding_model != "local":
            await cache.set_embeddings_batch([cleaned[i] for i in missing], vectors)

    result = [cached.get(i) or fresh[i] for i in range(len(cleaned))]
    for vec in result:
        if len(vec) != settings.embedding_dimension:
            raise EmbeddingError(
                f"Embedding has dimension {len(vec)}, expected {settings.embedding_dimension}"
            )
    return result
