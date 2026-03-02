"""FastAPI routes for the Agentic RAG system.

This module contains the main API routes including the query endpoint
with full orchestration flow: routing, retrieval, reranking, generation,
and reflection with retry loop.
"""

import time
from datetime import datetime
from typing import List, Optional, Union

from fastapi import APIRouter, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST

from src.api.schemas import ErrorResponse, HealthCheckResponse
from src.config import settings
from src.core.bm25_retriever import BM25Retriever
from src.core.embedding_model import EmbeddingModel
from src.core.generator import AnswerGenerator
from src.core.reflection import ReflectionEngine
from src.core.reranker import Reranker
from src.core.retriever import HybridRetriever
from src.core.router import QueryRouter
from src.core.tool_registry import ToolRegistry
from src.models.schemas import QueryRequest, QueryResponse, QueryRoute, RouterOutput, ToolOutput
from src.observability.metrics import metrics
from src.observability.tracer import tracer
from src.storage.cache import Cache
from src.storage.vector_db import ChromaDBStore, InMemoryVectorStore
from src.tools.calculator import CalculatorTool
from src.tools.web_search import WebSearchTool

router = APIRouter(prefix="/api/v1")

# Initialize components (singleton pattern for in-memory components)
# Note: In production, use proper dependency injection
_vector_db: Optional[ChromaDBStore] = None
_embedding_model: Optional[EmbeddingModel] = None
_bm25_retriever: Optional[BM25Retriever] = None
_retriever: Optional[HybridRetriever] = None
_reranker: Optional[Reranker] = None
_generator: Optional[AnswerGenerator] = None
_reflection: Optional[ReflectionEngine] = None
_router: Optional[QueryRouter] = None
_cache: Optional[Cache] = None
_tool_registry: Optional[ToolRegistry] = None


def get_vector_db() -> ChromaDBStore:
    """Get or create vector database instance."""
    global _vector_db
    if _vector_db is None:
        _vector_db = ChromaDBStore(persist_dir=settings.chroma_persist_dir)
    return _vector_db


def get_embedding_model() -> EmbeddingModel:
    """Get or create embedding model instance."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingModel(model_name=settings.embedding_model)
    return _embedding_model


def get_bm25_retriever() -> BM25Retriever:
    """Get or create BM25 retriever instance."""
    global _bm25_retriever
    if _bm25_retriever is None:
        _bm25_retriever = BM25Retriever()
    return _bm25_retriever


def get_retriever() -> HybridRetriever:
    """Get or create hybrid retriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(
            vector_db=get_vector_db(),
            embedding_model=get_embedding_model(),
            bm25_retriever=get_bm25_retriever(),
            alpha=settings.hybrid_alpha,
        )
    return _retriever


def get_reranker() -> Reranker:
    """Get or create reranker instance."""
    global _reranker
    if _reranker is None:
        _reranker = Reranker(model_name=settings.reranker_model)
    return _reranker


def get_generator() -> AnswerGenerator:
    """Get or create answer generator instance."""
    global _generator
    if _generator is None:
        _generator = AnswerGenerator()
    return _generator


def get_reflection() -> ReflectionEngine:
    """Get or create reflection engine instance."""
    global _reflection
    if _reflection is None:
        _reflection = ReflectionEngine()
    return _reflection


def get_router() -> QueryRouter:
    """Get or create query router instance."""
    global _router
    if _router is None:
        _router = QueryRouter()
    return _router


def get_cache() -> Cache:
    """Get or create cache instance."""
    global _cache
    if _cache is None:
        _cache = Cache(redis_url=settings.redis_url)
    return _cache


def get_tool_registry() -> ToolRegistry:
    """Get or create tool registry instance."""
    global _tool_registry
    if _tool_registry is None:
        _tool_registry = ToolRegistry()
        # Register tools
        _tool_registry.register(CalculatorTool())
        _tool_registry.register(WebSearchTool())
    return _tool_registry


@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint.

    Returns the current health status of the API.
    """
    return HealthCheckResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.utcnow().isoformat(),
    )


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process a query through the full RAG pipeline.

    The query goes through the following stages:
    1. Router classification
    2. Document retrieval (hybrid BM25 + Dense)
    3. Cross-encoder reranking
    4. Answer generation with citations
    5. Reflection loop (with up to 2 retries if needed)
    6. Metrics collection and tracing

    Args:
        request: QueryRequest containing the query string and metadata

    Returns:
        QueryResponse with answer, citations, and metadata

    Raises:
        HTTPException: If an error occurs during processing
    """
    start_time = time.time()
    trace_id = tracer.start_trace(request.query)
    tools_used: List[ToolOutput] = []

    try:
        # Get component instances
        router_engine = get_router()
        retriever = get_retriever()
        reranker = get_reranker()
        generator = get_generator()
        reflection = get_reflection()
        tool_registry = get_tool_registry()

        # Step 1: Route the query
        tracer.start_span("router")
        route_start = time.time()
        route_result = await router_engine.route(request.query)
        router_latency = int((time.time() - route_start) * 1000)
        tracer.end_span(
            "router",
            model=router_engine.model,
            token_usage={"input": 50, "output": 20},  # Approximate
            latency_ms=router_latency,
        )

        # Handle TOOL_CALL route
        if route_result.route == QueryRoute.TOOL_CALL:
            for tool_name in route_result.suggested_tools:
                tool = tool_registry.get(tool_name)
                if tool:
                    from src.models.schemas import ToolInput

                    tool_input = ToolInput(
                        tool_name=tool_name,
                        parameters={"expression": request.query},  # Simplified
                    )
                    tool_output = await tool.execute(tool_input)
                    tools_used.append(tool_output)
                    metrics.record_tool_execution(tool_name, tool_output.success)

        # Step 2: Retrieve documents
        tracer.start_span("retrieval")
        retrieval_start = time.time()
        retrieval_results = await retriever.retrieve(request.query, top_k=20)
        retrieval_latency = int((time.time() - retrieval_start) * 1000)
        tracer.end_span(
            "retrieval",
            latency_ms=retrieval_latency,
            dense_results=len(retrieval_results.dense_results),
            bm25_results=len(retrieval_results.bm25_results),
            fusion_results=len(retrieval_results.fused_results),
        )

        # Step 3: Rerank
        tracer.start_span("reranking")
        rerank_start = time.time()
        reranked = reranker.rerank(
            request.query,
            [r.chunk for r in retrieval_results.fused_results[:20]],
            top_k=settings.rerank_top_k,
        )
        rerank_latency = int((time.time() - rerank_start) * 1000)
        tracer.end_span(
            "reranking",
            latency_ms=rerank_latency,
            chunks_reranked=min(20, len(retrieval_results.fused_results)),
            top_k=settings.rerank_top_k,
        )

        # Get chunks for generation
        chunks = [r.chunk for r in reranked[: settings.rerank_top_k]]

        # Step 4: Generate answer
        tracer.start_span("generation")
        generation_start = time.time()
        answer = await generator.generate(request.query, chunks)
        generation_latency = int((time.time() - generation_start) * 1000)
        tracer.end_span(
            "generation",
            model=answer.model_used,
            token_usage=answer.token_usage,
            latency_ms=generation_latency,
        )

        # Step 5: Reflection loop with retry
        tracer.start_span("reflection")
        reflection_start = time.time()
        reflection_result = await reflection.reflect(
            request.query,
            answer,
            chunks,
            retry_count=0,
        )

        retry_count = 0
        while reflection_result.triggered and retry_count < settings.max_reflection_retries:
            retry_count += 1
            metrics.record_reflection_trigger()

            # Re-retrieve with expanded query
            expanded_query = f"{request.query} (detailed explanation)"
            retrieval_results = await retriever.retrieve(expanded_query, top_k=30)

            # Re-rerank with lower threshold
            reranked = reranker.rerank(
                request.query,
                [r.chunk for r in retrieval_results.fused_results[:30]],
                top_k=10,
            )
            chunks = [r.chunk for r in reranked[:10]]

            # Re-generate
            answer = await generator.generate(request.query, chunks)

            # Reflect again
            reflection_result = await reflection.reflect(
                request.query,
                answer,
                chunks,
                retry_count=retry_count,
            )

        reflection_latency = int((time.time() - reflection_start) * 1000)
        tracer.end_span(
            "reflection",
            triggered=reflection_result.triggered,
            faithfulness_score=reflection_result.faithfulness_score,
            citation_coverage=reflection_result.citation_coverage,
            retry_count=retry_count,
            latency_ms=reflection_latency,
        )

        # Calculate total metrics
        total_latency = int((time.time() - start_time) * 1000)

        # End trace and record metrics
        query_trace = tracer.end_trace(total_latency)
        metrics.record_query_latency(total_latency / 1000)
        metrics.record_citation_coverage(reflection_result.citation_coverage)
        metrics.record_query_cost(query_trace.cost_estimate_usd)

        # Build response
        return QueryResponse(
            trace_id=trace_id,
            query=request.query,
            answer=answer.answer,
            citations=answer.citations,
            confidence=answer.confidence,
            route_taken=route_result.route,
            tools_used=tools_used,
            reflection=reflection_result,
            latency_ms=total_latency,
            cost_estimate_usd=query_trace.cost_estimate_usd,
            timestamp=datetime.utcnow(),
        )

    except Exception as e:
        # Log error and end trace
        total_latency = int((time.time() - start_time) * 1000)
        tracer.end_span("error", error=str(e))
        tracer.end_trace(total_latency)

        # Re-raise as HTTP exception
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                error="Query processing failed",
                detail=str(e),
                trace_id=trace_id,
            ).model_dump(),
        )


@router.get("/metrics")
async def get_metrics():
    """Get Prometheus metrics.

    Returns metrics in Prometheus exposition format.
    """
    return Response(
        content=metrics.get_prometheus_metrics(),
        media_type=CONTENT_TYPE_LATEST,
        headers={"Content-Type": CONTENT_TYPE_LATEST},
    )
