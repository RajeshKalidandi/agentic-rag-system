"""Integration tests for the API endpoints.

This module contains integration tests for:
- Health check endpoint
- Query endpoint with mocked dependencies
- Error handling scenarios
"""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.models.schemas import (
    Citation,
    DocumentChunk,
    GeneratedAnswer,
    HybridRetrievalOutput,
    QueryRequest,
    QueryResponse,
    QueryRoute,
    ReflectionResult,
    RerankedResult,
    RetrievalResult,
    RouterOutput,
    ToolOutput,
)


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


@pytest.fixture
def mock_document_chunk():
    """Create a mock document chunk for testing."""
    return DocumentChunk(
        id="test-chunk-id",
        content="This is test content about Python programming.",
        source="test_source",
        section="test_section",
    )


@pytest.fixture
def mock_query_request():
    """Create a mock query request."""
    return QueryRequest(
        query="What is Python?",
        user_id="test_user",
        session_id="test_session",
    )


class TestHealthEndpoint:
    """Test cases for the health check endpoint."""

    def test_health_check_returns_healthy(self, client):
        """Test that health check returns healthy status."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["version"] == "1.0.0"
        assert "timestamp" in data

    def test_health_check_timestamp_is_iso_format(self, client):
        """Test that health check timestamp is in ISO format."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()

        # Verify timestamp can be parsed
        timestamp = datetime.fromisoformat(data["timestamp"])
        assert isinstance(timestamp, datetime)


class TestRootEndpoint:
    """Test cases for the root endpoint."""

    def test_root_returns_api_info(self, client):
        """Test that root endpoint returns API information."""
        response = client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "docs" in data
        assert "health" in data


class TestQueryEndpoint:
    """Test cases for the query endpoint."""

    @pytest.mark.asyncio
    async def test_query_endpoint_with_mocked_dependencies(self, client, mock_document_chunk):
        """Test query endpoint with fully mocked dependencies."""
        # Create mock data
        mock_router_output = RouterOutput(
            route=QueryRoute.RETRIEVAL,
            confidence=0.95,
            reason="Factual query requiring knowledge base lookup",
            suggested_tools=[],
        )

        mock_retrieval_result = RetrievalResult(
            chunk=mock_document_chunk,
            score=0.9,
            rank=1,
        )

        mock_hybrid_output = HybridRetrievalOutput(
            dense_results=[mock_retrieval_result],
            bm25_results=[mock_retrieval_result],
            fused_results=[mock_retrieval_result],
            latency_ms=100,
        )

        mock_reranked_result = RerankedResult(
            chunk=mock_document_chunk,
            original_rank=1,
            rerank_score=0.95,
            final_rank=1,
        )

        mock_citation = Citation(
            chunk_id=mock_document_chunk.id,
            text_snippet=mock_document_chunk.content[:50],
            claim="Python is a programming language",
        )

        mock_answer = GeneratedAnswer(
            answer="Python is a popular programming language [test-chunk-id].",
            citations=[mock_citation],
            confidence=0.95,
            model_used="gpt-4o",
            token_usage={"input": 100, "output": 50},
        )

        mock_reflection_result = ReflectionResult(
            triggered=False,
            faithfulness_score=0.95,
            citation_coverage=1.0,
            confidence_score=0.95,
            issues=[],
            retry_count=0,
        )

        # Create async mocks
        mock_router = AsyncMock()
        mock_router.route = AsyncMock(return_value=mock_router_output)
        mock_router.model = "gpt-4o-mini"

        mock_retriever = AsyncMock()
        mock_retriever.retrieve = AsyncMock(return_value=mock_hybrid_output)

        mock_reranker = MagicMock()
        mock_reranker.rerank = MagicMock(return_value=[mock_reranked_result])
        mock_reranker.model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"

        mock_generator = AsyncMock()
        mock_generator.generate = AsyncMock(return_value=mock_answer)

        mock_reflection = AsyncMock()
        mock_reflection.reflect = AsyncMock(return_value=mock_reflection_result)
        mock_reflection.max_retries = 2
        mock_reflection.faithfulness_threshold = 0.8
        mock_reflection.citation_threshold = 1.0

        # Patch all dependencies
        with (
            patch("src.api.routes.get_router", return_value=mock_router),
            patch("src.api.routes.get_retriever", return_value=mock_retriever),
            patch("src.api.routes.get_reranker", return_value=mock_reranker),
            patch("src.api.routes.get_generator", return_value=mock_generator),
            patch("src.api.routes.get_reflection", return_value=mock_reflection),
            patch("src.api.routes.tracer") as mock_tracer,
            patch("src.api.routes.metrics") as mock_metrics,
        ):
            # Setup tracer mock
            mock_tracer.start_trace = MagicMock(return_value="test-trace-id")
            mock_tracer.start_span = MagicMock()
            mock_tracer.end_span = MagicMock()
            mock_tracer.end_trace = MagicMock(return_value=MagicMock(cost_estimate_usd=0.01))

            # Make the request
            response = client.post(
                "/api/v1/query",
                json={
                    "query": "What is Python?",
                    "user_id": "test_user",
                },
            )

            # Verify response
            assert response.status_code == 200, f"Response: {response.text}"
            data = response.json()

            assert "trace_id" in data
            assert "answer" in data
            assert "citations" in data
            assert "confidence" in data
            assert "route_taken" in data
            assert "latency_ms" in data
            assert "cost_estimate_usd" in data

            # Verify mocks were called
            mock_router.route.assert_called_once()
            mock_retriever.retrieve.assert_called()
            mock_reranker.rerank.assert_called_once()
            mock_generator.generate.assert_called()
            mock_reflection.reflect.assert_called()

            # Verify tracer calls
            assert mock_tracer.start_trace.called
            assert (
                mock_tracer.start_span.call_count >= 5
            )  # router, retrieval, reranking, generation, reflection
            assert mock_tracer.end_span.call_count >= 5
            assert mock_tracer.end_trace.called

    @pytest.mark.asyncio
    async def test_query_endpoint_with_reflection_retry(self, client, mock_document_chunk):
        """Test query endpoint triggers reflection retry when needed."""
        # Create mock data with low faithfulness to trigger retry
        mock_router_output = RouterOutput(
            route=QueryRoute.RETRIEVAL,
            confidence=0.9,
            reason="Factual query",
            suggested_tools=[],
        )

        mock_retrieval_result = RetrievalResult(
            chunk=mock_document_chunk,
            score=0.9,
            rank=1,
        )

        mock_hybrid_output = HybridRetrievalOutput(
            dense_results=[mock_retrieval_result],
            bm25_results=[mock_retrieval_result],
            fused_results=[mock_retrieval_result],
            latency_ms=100,
        )

        mock_reranked_result = RerankedResult(
            chunk=mock_document_chunk,
            original_rank=1,
            rerank_score=0.95,
            final_rank=1,
        )

        mock_citation = Citation(
            chunk_id=mock_document_chunk.id,
            text_snippet=mock_document_chunk.content[:50],
            claim="Python is a programming language",
        )

        mock_answer = GeneratedAnswer(
            answer="Python is a popular programming language [test-chunk-id].",
            citations=[mock_citation],
            confidence=0.95,
            model_used="gpt-4o",
            token_usage={"input": 100, "output": 50},
        )

        # First reflection triggers retry, second does not
        mock_reflection_result_retry = ReflectionResult(
            triggered=True,
            faithfulness_score=0.6,  # Below threshold
            citation_coverage=0.5,
            confidence_score=0.6,
            issues=["Faithfulness score below threshold"],
            retry_count=0,
        )

        mock_reflection_result_final = ReflectionResult(
            triggered=False,
            faithfulness_score=0.95,
            citation_coverage=1.0,
            confidence_score=0.95,
            issues=[],
            retry_count=1,
        )

        # Create async mocks
        mock_router = AsyncMock()
        mock_router.route = AsyncMock(return_value=mock_router_output)
        mock_router.model = "gpt-4o-mini"

        mock_retriever = AsyncMock()
        mock_retriever.retrieve = AsyncMock(return_value=mock_hybrid_output)

        mock_reranker = MagicMock()
        mock_reranker.rerank = MagicMock(return_value=[mock_reranked_result])

        mock_generator = AsyncMock()
        mock_generator.generate = AsyncMock(return_value=mock_answer)

        mock_reflection = AsyncMock()
        # First call triggers retry, second call passes
        mock_reflection.reflect = AsyncMock(
            side_effect=[
                mock_reflection_result_retry,
                mock_reflection_result_final,
            ]
        )
        mock_reflection.max_retries = 2

        # Patch all dependencies
        with (
            patch("src.api.routes.get_router", return_value=mock_router),
            patch("src.api.routes.get_retriever", return_value=mock_retriever),
            patch("src.api.routes.get_reranker", return_value=mock_reranker),
            patch("src.api.routes.get_generator", return_value=mock_generator),
            patch("src.api.routes.get_reflection", return_value=mock_reflection),
            patch("src.api.routes.tracer") as mock_tracer,
            patch("src.api.routes.metrics") as mock_metrics,
        ):
            mock_tracer.start_trace = MagicMock(return_value="test-trace-id")
            mock_tracer.start_span = MagicMock()
            mock_tracer.end_span = MagicMock()
            mock_tracer.end_trace = MagicMock(return_value=MagicMock(cost_estimate_usd=0.02))

            # Make the request
            response = client.post(
                "/api/v1/query",
                json={
                    "query": "What is Python?",
                    "user_id": "test_user",
                },
            )

            # Verify response
            assert response.status_code == 200
            data = response.json()

            assert data["reflection"]["retry_count"] == 1
            assert data["reflection"]["triggered"] == False

            # Verify retrieval and generation were called twice (initial + retry)
            assert mock_retriever.retrieve.call_count == 2
            assert mock_generator.generate.call_count == 2

    def test_query_endpoint_handles_errors(self, client):
        """Test that query endpoint handles errors gracefully."""
        # Patch to simulate an error
        with patch("src.api.routes.get_router") as mock_get_router:
            mock_get_router.side_effect = Exception("Test error")

            with patch("src.api.routes.tracer") as mock_tracer:
                mock_tracer.start_trace = MagicMock(return_value="test-trace-id")
                mock_tracer.end_span = MagicMock()
                mock_tracer.end_trace = MagicMock()

                response = client.post(
                    "/api/v1/query",
                    json={
                        "query": "What is Python?",
                    },
                )

                assert response.status_code == 500
                data = response.json()
                assert "detail" in data

                # Verify trace was ended even on error
                assert mock_tracer.end_trace.called

    def test_query_endpoint_with_tool_call_route(self, client, mock_document_chunk):
        """Test query endpoint with TOOL_CALL route."""
        mock_router_output = RouterOutput(
            route=QueryRoute.TOOL_CALL,
            confidence=0.9,
            reason="Math calculation needed",
            suggested_tools=["calculator"],
        )

        mock_tool_output = ToolOutput(
            tool_name="calculator",
            success=True,
            result=42,
            error=None,
            latency_ms=50,
        )

        mock_retrieval_result = RetrievalResult(
            chunk=mock_document_chunk,
            score=0.9,
            rank=1,
        )

        mock_hybrid_output = HybridRetrievalOutput(
            dense_results=[mock_retrieval_result],
            bm25_results=[mock_retrieval_result],
            fused_results=[mock_retrieval_result],
            latency_ms=100,
        )

        mock_reranked_result = RerankedResult(
            chunk=mock_document_chunk,
            original_rank=1,
            rerank_score=0.95,
            final_rank=1,
        )

        mock_citation = Citation(
            chunk_id=mock_document_chunk.id,
            text_snippet=mock_document_chunk.content[:50],
            claim="Answer to calculation",
        )

        mock_answer = GeneratedAnswer(
            answer="The answer is 42 [test-chunk-id].",
            citations=[mock_citation],
            confidence=0.95,
            model_used="gpt-4o",
            token_usage={"input": 50, "output": 20},
        )

        mock_reflection_result = ReflectionResult(
            triggered=False,
            faithfulness_score=0.95,
            citation_coverage=1.0,
            confidence_score=0.95,
            issues=[],
            retry_count=0,
        )

        # Create mocks
        mock_router = AsyncMock()
        mock_router.route = AsyncMock(return_value=mock_router_output)
        mock_router.model = "gpt-4o-mini"

        mock_tool = AsyncMock()
        mock_tool.execute = AsyncMock(return_value=mock_tool_output)
        mock_tool.name = "calculator"

        mock_tool_registry = MagicMock()
        mock_tool_registry.get = MagicMock(return_value=mock_tool)
        mock_tool_registry.list_tools = MagicMock(
            return_value=[{"name": "calculator", "description": "Math calculator"}]
        )

        mock_retriever = AsyncMock()
        mock_retriever.retrieve = AsyncMock(return_value=mock_hybrid_output)

        mock_reranker = MagicMock()
        mock_reranker.rerank = MagicMock(return_value=[mock_reranked_result])

        mock_generator = AsyncMock()
        mock_generator.generate = AsyncMock(return_value=mock_answer)

        mock_reflection = AsyncMock()
        mock_reflection.reflect = AsyncMock(return_value=mock_reflection_result)

        with (
            patch("src.api.routes.get_router", return_value=mock_router),
            patch("src.api.routes.get_tool_registry", return_value=mock_tool_registry),
            patch("src.api.routes.get_retriever", return_value=mock_retriever),
            patch("src.api.routes.get_reranker", return_value=mock_reranker),
            patch("src.api.routes.get_generator", return_value=mock_generator),
            patch("src.api.routes.get_reflection", return_value=mock_reflection),
            patch("src.api.routes.tracer") as mock_tracer,
            patch("src.api.routes.metrics") as mock_metrics,
        ):
            mock_tracer.start_trace = MagicMock(return_value="test-trace-id")
            mock_tracer.start_span = MagicMock()
            mock_tracer.end_span = MagicMock()
            mock_tracer.end_trace = MagicMock(return_value=MagicMock(cost_estimate_usd=0.01))

            response = client.post(
                "/api/v1/query",
                json={
                    "query": "Calculate 6 * 7",
                },
            )

            assert response.status_code == 200
            data = response.json()

            # Verify tool was called
            mock_tool.execute.assert_called_once()

            # Verify tool output is in response
            assert len(data["tools_used"]) == 1
            assert data["tools_used"][0]["tool_name"] == "calculator"
            assert data["tools_used"][0]["success"] == True


class TestMetricsEndpoint:
    """Test cases for the metrics endpoint."""

    def test_metrics_endpoint_returns_prometheus_format(self, client):
        """Test that metrics endpoint returns Prometheus format."""
        with patch("src.api.routes.metrics") as mock_metrics:
            mock_metrics.get_prometheus_metrics = MagicMock(
                return_value=b"# HELP test metric\n# TYPE test counter\ntest 1\n"
            )

            response = client.get("/api/v1/metrics")

            assert response.status_code == 200
            assert response.headers["content-type"] == CONTENT_TYPE_LATEST
            assert b"test" in response.content


# Import CONTENT_TYPE_LATEST for tests
from prometheus_client import CONTENT_TYPE_LATEST
