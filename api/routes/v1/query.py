"""Query endpoints for memory retrieval.

Implements the full hybrid retrieval pipeline:
1. Embed query
2. Route to sectors
3. ANN search on Qdrant
4. Graph neighbor expansion
5. Merge and deduplicate
6. Hybrid scoring (vector + graph + recency + trust)
7. Optional GNN reranking
8. Context assembly with waypoint traces
9. Optional semantic caching with LangCache
10. Return results with provenance and explainability
"""

from typing import List, Dict, Any, Optional
import uuid
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from core.db.session import get_async_session
from api.dependencies import get_current_user
from core.constants import MemoryType
from core.models.memory import Memory
from core.storage.langcache import get_langcache_store, request_fingerprint
from services.hybrid_retriever import hybrid_retrieve
from services.context_assembler import assemble_context, generate_waypoint_explanation
from dynamics import gnn_rerank, record_coactivation, boost_memory_strength
from api.config import settings
import structlog

logger = structlog.get_logger()

router = APIRouter(prefix="/v1/query", tags=["query"])

# Memories in these states are never returned to callers or fed to an LLM.
HIDDEN_STATUSES = frozenset({"quarantined", "deleted"})


class QueryFilters(BaseModel):
    """Supported metadata filters (unknown keys are rejected with 422)."""

    model_config = ConfigDict(extra="forbid")

    tags: Optional[List[str]] = Field(default=None, max_length=32)


class QueryRequest(BaseModel):
    """Request model for querying memories."""

    query_text: str = Field(..., description="Query text to search for")
    limit: int = Field(default=10, ge=1, le=100, description="Maximum results to return")
    filters: Optional[QueryFilters] = Field(default=None, description="Metadata filters")
    sectors: Optional[List[str]] = Field(
        default=None,
        max_length=len(MemoryType),
        description="Sectors to search (auto-detected if not specified)"
    )
    include_context: bool = Field(
        default=True,
        description="Include graph context (entities) in results"
    )
    graph_hops: int = Field(
        default=1,
        ge=0,
        le=2,
        description="Graph expansion hops (0=no expansion, 1-2=expand)"
    )
    use_gnn_rerank: bool = Field(
        default=False,
        description="Use GNN message-passing for reranking"
    )
    include_waypoints: bool = Field(
        default=False,
        description="Include waypoint traces explaining WHY each result was retrieved"
    )
    assemble_for_llm: bool = Field(
        default=False,
        description="Assemble results as LLM-optimized context"
    )

    @field_validator("query_text")
    @classmethod
    def _check_query_text(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("query_text cannot be empty")
        if len(v) > settings.max_query_chars:
            raise ValueError(f"query_text exceeds {settings.max_query_chars} characters")
        return v

    @field_validator("sectors")
    @classmethod
    def _check_sectors(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None:
            return v
        allowed = set(MemoryType.values())
        unknown = [s for s in v if s not in allowed]
        if unknown:
            raise ValueError(f"unknown sectors {unknown}; allowed: {sorted(allowed)}")
        return list(dict.fromkeys(v)) or None  # dedupe, empty list -> auto-detect


class WaypointStep(BaseModel):
    """A single step in the retrieval waypoint trace."""
    step_number: int
    step_type: str
    description: str
    contribution: float
    details: Dict[str, Any] = Field(default_factory=dict)


class WaypointTrace(BaseModel):
    """Waypoint trace explaining why a memory was retrieved."""
    memory_id: str
    final_score: float
    explanation: str
    factors: Dict[str, float] = Field(default_factory=dict)
    path: List[WaypointStep] = Field(default_factory=list)


class QueryResultItem(BaseModel):
    """Single query result item."""

    memory_id: str
    score: float
    vector_score: float
    graph_score: float
    recency_score: float
    sector: str
    source: str  # "vector", "graph", or "both"
    entities: List[Dict[str, Any]] = Field(default_factory=list)
    content: Optional[Dict[str, Any]] = None
    waypoint: Optional[WaypointTrace] = None
    gnn_score: Optional[float] = None


class QueryResponse(BaseModel):
    """Response model for query operations."""

    results: List[QueryResultItem]
    total: int
    query_id: str
    query: str
    sectors_searched: List[str]
    cached: bool = False
    assembled_context: Optional[str] = None  # LLM-ready context if requested
    waypoint_summary: Optional[List[Dict[str, Any]]] = None  # Summary of all waypoints


async def load_visible_memories(
    session: AsyncSession, tenant_id: str, memory_ids: List[str]
) -> Dict[str, Memory]:
    """Fetch the tenant's memories for ``memory_ids`` in ONE query.

    Replaces the previous per-result ``SELECT`` (N+1). IDs that are malformed,
    belong to another tenant, or are quarantined/deleted are simply absent from
    the returned mapping, so callers drop them.
    """
    uuids = []
    for memory_id in memory_ids:
        try:
            uuids.append(uuid.UUID(str(memory_id)))
        except ValueError:
            continue
    if not uuids:
        return {}
    rows = await session.execute(
        select(Memory).where(
            Memory.memory_id.in_(uuids),
            Memory.tenant_id == tenant_id,
            Memory.status.not_in(HIDDEN_STATUSES),
        )
    )
    return {str(m.memory_id): m for m in rows.scalars()}


@router.post("", response_model=QueryResponse)
async def query_memories(
    request: QueryRequest,
    session: AsyncSession = Depends(get_async_session),
    user: dict = Depends(get_current_user),
):
    """Query memories using hybrid retrieval.

    Pipeline: embed query -> route to sectors -> ANN search on Qdrant -> graph
    expansion (1-2 hops) -> merge/dedupe -> hybrid scoring (vector + graph +
    recency + trust) -> top-K with provenance. Only the caller's tenant's
    non-quarantined memories are ever returned.
    """
    query_id = str(uuid.uuid4())
    user_id = user["user_id"]
    tenant_id = user["tenant_id"]

    logger.info(
        "Query received",
        query_id=query_id,
        query_length=len(request.query_text),
        tenant_id=tenant_id,
        limit=request.limit,
    )

    langcache = get_langcache_store()
    fingerprint = request_fingerprint(tenant_id, user_id, request.model_dump())
    if langcache.health_check():
        cached_result = await langcache.get(fingerprint, tenant_id, user_id)
        if cached_result:
            try:
                return QueryResponse(
                    **{**cached_result, "query_id": query_id, "cached": True}
                )
            except Exception as e:  # stale/incompatible cache entry
                logger.warning("Ignoring unusable cache entry", error=str(e))

    filters = request.filters.model_dump(exclude_none=True) if request.filters else None

    try:
        retrieval_result = await hybrid_retrieve(
            query=request.query_text,
            tenant_id=tenant_id,
            user_id=user_id,
            sectors=request.sectors,
            filters=filters,
            limit=request.limit,
            graph_hops=request.graph_hops,
            include_context=request.include_context,
        )

        results = retrieval_result.get("results", [])

        if request.use_gnn_rerank and len(results) >= 2:
            try:
                results = await gnn_rerank(results, top_k=request.limit)
            except Exception as e:
                logger.warning("GNN reranking failed, using original order", error=str(e))

        memories = await load_visible_memories(
            session, tenant_id, [r.get("memory_id") for r in results if r.get("memory_id")]
        )

        results_with_content: List[QueryResultItem] = []
        for result in results:
            memory_id = str(result.get("memory_id") or "")
            memory = memories.get(memory_id)
            if memory is None:
                # Not this tenant's, quarantined, or stale index entry: never return it.
                continue

            content = {
                "text": (memory.content or {}).get("normalized_text", "")[:500],
                "tags": memory.tags,
                "importance": memory.importance,
                "trust_score": memory.trust_score,
            }
            try:
                await boost_memory_strength(
                    memory_id=memory_id,
                    current_strength=memory.importance,
                    access_type="retrieve",
                )
            except Exception:
                pass  # Non-critical

            waypoint = None
            if request.include_waypoints:
                try:
                    waypoint_data = await generate_waypoint_explanation(result)
                    waypoint = WaypointTrace(
                        memory_id=waypoint_data.get("memory_id", ""),
                        final_score=waypoint_data.get("final_score", 0.0),
                        explanation=waypoint_data.get("explanation", ""),
                        factors=waypoint_data.get("factors", {}),
                        path=[WaypointStep(**step) for step in waypoint_data.get("path", [])],
                    )
                except Exception as e:
                    logger.warning("Failed to generate waypoint", error=str(e))

            results_with_content.append(QueryResultItem(
                memory_id=memory_id,
                score=result.get("score", 0.0),
                vector_score=result.get("vector_score", 0.0),
                graph_score=result.get("graph_score", 0.0),
                recency_score=result.get("recency_score", 0.0),
                sector=result.get("sector", ""),
                source=result.get("source", "vector"),
                entities=result.get("entities", []),
                content=content,
                waypoint=waypoint,
                gnn_score=result.get("gnn_score"),
            ))

        if len(results_with_content) >= 2:
            try:
                await record_coactivation(
                    memory_ids=[r.memory_id for r in results_with_content[:10]],
                    context="query_retrieval",
                )
            except Exception as e:
                logger.warning("Failed to record coactivation", error=str(e))

        assembled_context = None
        waypoint_summary = None
        if request.assemble_for_llm or request.include_waypoints:
            try:
                memories_for_assembly = [
                    {
                        "memory_id": r.memory_id,
                        "score": r.score,
                        "vector_score": r.vector_score,
                        "graph_score": r.graph_score,
                        "recency_score": r.recency_score,
                        "trust_score": r.content.get("trust_score", 0.5) if r.content else 0.5,
                        "importance": r.content.get("importance", 0.5) if r.content else 0.5,
                        "sector": r.sector,
                        "source": r.source,
                        "content": r.content.get("text", "") if r.content else "",
                        "entities": r.entities,
                    }
                    for r in results_with_content
                ]
                context_result = await assemble_context(
                    memories=memories_for_assembly,
                    query=request.query_text,
                    include_trace=request.include_waypoints,
                    include_provenance=True,
                    format_for_llm=request.assemble_for_llm,
                )
                if request.assemble_for_llm:
                    assembled_context = context_result.get("context", "")
                if request.include_waypoints:
                    waypoint_summary = context_result.get("waypoint_summary", [])
            except Exception as e:
                logger.warning("Context assembly failed", error=str(e))

        response = QueryResponse(
            results=results_with_content,
            total=retrieval_result.get("total", 0),
            query_id=query_id,
            query=request.query_text,
            sectors_searched=retrieval_result.get("sectors_searched", []),
            cached=False,
            assembled_context=assembled_context,
            waypoint_summary=waypoint_summary,
        )

        if langcache.health_check():
            await langcache.set(
                fingerprint,
                tenant_id,
                user_id,
                response.model_dump(exclude={"query_id", "cached"}),
            )

        logger.info(
            "Query completed",
            query_id=query_id,
            result_count=len(results_with_content),
            total_candidates=response.total,
        )
        return response

    except HTTPException:
        raise
    except Exception:
        logger.exception("Query failed", query_id=query_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed (query_id={query_id})",
        )


@router.post("/simple")
async def simple_query(
    query_text: str = Query(..., min_length=1, max_length=2_000),
    limit: int = Query(default=10, ge=1, le=100),
    session: AsyncSession = Depends(get_async_session),
    user: dict = Depends(get_current_user),
):
    """Simple query endpoint for quick searches (no graph expansion).
    
    Args:
        query_text: Query text
        limit: Maximum results
        session: Database session
        user: Current user
        
    Returns:
        Simple query results
    """
    query_id = str(uuid.uuid4())
    tenant_id = user["tenant_id"]

    try:
        retrieval_result = await hybrid_retrieve(
            query=query_text,
            tenant_id=tenant_id,
            user_id=user["user_id"],
            sectors=["semantic", "episodic"],  # Default sectors
            limit=limit,
            graph_hops=0,  # No graph expansion
            include_context=False,
        )
        results = retrieval_result.get("results", [])
        visible = await load_visible_memories(
            session, tenant_id, [r.get("memory_id") for r in results]
        )
        results = [r for r in results if str(r.get("memory_id")) in visible]
        return {"query_id": query_id, "results": results, "total": len(results)}

    except Exception:
        logger.exception("Simple query failed", query_id=query_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed (query_id={query_id})",
        )


@router.post("/context")
async def query_for_context(
    request: QueryRequest,
    session: AsyncSession = Depends(get_async_session),
    user: dict = Depends(get_current_user),
):
    """Query memories and return assembled context for LLM consumption.
    
    This endpoint is optimized for RAG (Retrieval-Augmented Generation):
    - Returns a single assembled context string
    - Formatted for optimal LLM comprehension
    - Includes provenance for attribution
    
    Args:
        request: Query request
        session: Database session
        user: Current user
        
    Returns:
        Assembled context ready for LLM
    """
    query_id = str(uuid.uuid4())
    tenant_id = user["tenant_id"]
    user_id = user["user_id"]

    try:
        retrieval_result = await hybrid_retrieve(
            query=request.query_text,
            tenant_id=tenant_id,
            user_id=user_id,
            sectors=request.sectors,
            filters=request.filters.model_dump(exclude_none=True) if request.filters else None,
            limit=request.limit,
            graph_hops=request.graph_hops,
            include_context=True,
        )

        results = retrieval_result.get("results", [])
        memories = await load_visible_memories(
            session, tenant_id, [r.get("memory_id") for r in results]
        )

        memories_for_assembly = []
        for result in results:
            memory = memories.get(str(result.get("memory_id")))
            if memory is None:
                continue  # other tenant / quarantined / stale index entry
            memories_for_assembly.append({
                "memory_id": str(memory.memory_id),
                "score": result.get("score", 0.0),
                "vector_score": result.get("vector_score", 0.0),
                "graph_score": result.get("graph_score", 0.0),
                "recency_score": result.get("recency_score", 0.0),
                "trust_score": memory.trust_score,
                "importance": memory.importance,
                "sector": result.get("sector", ""),
                "source": result.get("source", "vector"),
                "content": (memory.content or {}).get("normalized_text", ""),
                "entities": result.get("entities", []),
            })

        # Assemble context for LLM
        context_result = await assemble_context(
            memories=memories_for_assembly,
            query=request.query_text,
            include_trace=True,
            include_provenance=True,
            format_for_llm=True,
        )
        
        return {
            "query_id": query_id,
            "query": request.query_text,
            "context": context_result.get("context", ""),
            "memory_count": context_result.get("total_memories", 0),
            "waypoint_summary": context_result.get("waypoint_summary", []),
            "sectors_searched": retrieval_result.get("sectors_searched", []),
        }
        
    except Exception:
        logger.exception("Context query failed", query_id=query_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Context query failed (query_id={query_id})",
        )


@router.get("/explain/{memory_id}")
async def explain_retrieval(
    memory_id: str,
    query_text: str,
    user: dict = Depends(get_current_user),
):
    """Explain why a specific memory would be retrieved for a query.
    
    Returns detailed waypoint trace showing:
    - Vector similarity contribution
    - Graph relationship contribution
    - Recency, trust, and importance factors
    - Human-readable explanation
    
    Args:
        memory_id: Memory ID to explain
        query_text: Query to explain against
        user: Current user
        
    Returns:
        Detailed explanation of retrieval factors
    """
    tenant_id = user.get("tenant_id", user.get("org_id", "default"))
    
    try:
        # Get retrieval score for this specific memory
        from services.embedding_router import get_embeddings_batch
        from core.storage.vector import VectorStore
        
        # Embed query
        embeddings = await get_embeddings_batch([query_text])
        query_embedding = embeddings[0] if embeddings else []
        
        if not query_embedding:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to embed query",
            )
        
        # Search for this specific memory
        vector_store = VectorStore()
        
        # We'd need to search and find this memory
        # For now, create a simulated result
        mock_result = {
            "memory_id": memory_id,
            "score": 0.0,
            "vector_score": 0.0,
            "graph_score": 0.0,
            "recency_score": 0.5,
            "trust_score": 0.5,
            "importance": 0.5,
            "sector": "semantic",
            "source": "vector",
        }
        
        # Generate waypoint explanation
        waypoint = await generate_waypoint_explanation(mock_result)
        
        return {
            "memory_id": memory_id,
            "query": query_text,
            "explanation": waypoint,
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Explain failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to explain retrieval",
        )
