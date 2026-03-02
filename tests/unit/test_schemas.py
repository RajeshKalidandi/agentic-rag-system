"""Unit tests for Pydantic models in schemas.py."""

from datetime import datetime
from uuid import UUID

import pytest

from src.models.schemas import (
    Citation,
    Document,
    DocumentChunk,
    EvaluationMetrics,
    EvaluationReport,
    GeneratedAnswer,
    GoldenDataset,
    GoldenQuery,
    HybridRetrievalOutput,
    InsufficientEvidenceResponse,
    QueryRequest,
    QueryResponse,
    QueryRoute,
    QueryTrace,
    ReflectionResult,
    RerankedResult,
    RetrievalResult,
    RouterOutput,
    SpanMetrics,
    ToolInput,
    ToolOutput,
    ToolSpanMetrics,
)


class TestQueryRoute:
    """Test QueryRoute enum."""

    def test_enum_values(self):
        """Test that all enum values exist."""
        assert QueryRoute.RETRIEVAL.value == "RETRIEVAL"
        assert QueryRoute.TOOL_CALL.value == "TOOL_CALL"
        assert QueryRoute.DIRECT_GENERATION.value == "DIRECT_GENERATION"
        assert QueryRoute.MULTI_STEP.value == "MULTI_STEP"


class TestDocumentChunk:
    """Test DocumentChunk model."""

    def test_create_minimal(self):
        """Test creating DocumentChunk with minimal fields."""
        chunk = DocumentChunk(content="Test content", source="test_source")
        assert chunk.content == "Test content"
        assert chunk.source == "test_source"
        assert chunk.section is None
        assert chunk.embedding is None
        assert isinstance(chunk.id, str)
        # Should be valid UUID
        UUID(chunk.id)
        assert isinstance(chunk.created_at, datetime)

    def test_create_full(self):
        """Test creating DocumentChunk with all fields."""
        chunk = DocumentChunk(
            content="Test content",
            source="test_source",
            section="Section 1",
            embedding=[0.1, 0.2, 0.3],
            metadata={"language": "en"},
        )
        assert chunk.section == "Section 1"
        assert chunk.embedding == [0.1, 0.2, 0.3]
        assert chunk.metadata == {"language": "en"}


class TestDocument:
    """Test Document model."""

    def test_create_minimal(self):
        """Test creating Document with minimal fields."""
        doc = Document(source="test.txt", content="Full document content")
        assert doc.source == "test.txt"
        assert doc.content == "Full document content"
        assert doc.chunks == []
        assert isinstance(doc.id, str)
        UUID(doc.id)

    def test_create_with_chunks(self):
        """Test creating Document with chunks."""
        chunk1 = DocumentChunk(content="Chunk 1", source="test.txt")
        chunk2 = DocumentChunk(content="Chunk 2", source="test.txt")
        doc = Document(source="test.txt", content="Full content", chunks=[chunk1, chunk2])
        assert len(doc.chunks) == 2
        assert doc.chunks[0].content == "Chunk 1"


class TestRouterOutput:
    """Test RouterOutput model."""

    def test_create_valid(self):
        """Test creating RouterOutput with valid data."""
        output = RouterOutput(
            route=QueryRoute.RETRIEVAL,
            confidence=0.85,
            reason="Factual query requiring knowledge lookup",
        )
        assert output.route == QueryRoute.RETRIEVAL
        assert output.confidence == 0.85
        assert output.reason == "Factual query requiring knowledge lookup"
        assert output.suggested_tools == []

    def test_confidence_bounds(self):
        """Test that confidence is validated to be 0-1."""
        with pytest.raises(Exception):  # ValueError from Pydantic
            RouterOutput(route=QueryRoute.RETRIEVAL, confidence=1.5, reason="Test")

        with pytest.raises(Exception):
            RouterOutput(route=QueryRoute.RETRIEVAL, confidence=-0.1, reason="Test")

    def test_with_suggested_tools(self):
        """Test RouterOutput with suggested tools."""
        output = RouterOutput(
            route=QueryRoute.TOOL_CALL,
            confidence=0.9,
            reason="Math query",
            suggested_tools=["calculator"],
        )
        assert output.suggested_tools == ["calculator"]


class TestRetrievalResult:
    """Test RetrievalResult model."""

    def test_create(self):
        """Test creating RetrievalResult."""
        chunk = DocumentChunk(content="Test", source="src")
        result = RetrievalResult(chunk=chunk, score=0.95, rank=1)
        assert result.chunk == chunk
        assert result.score == 0.95
        assert result.rank == 1


class TestHybridRetrievalOutput:
    """Test HybridRetrievalOutput model."""

    def test_create(self):
        """Test creating HybridRetrievalOutput."""
        chunk = DocumentChunk(content="Test", source="src")
        result = RetrievalResult(chunk=chunk, score=0.9, rank=1)

        output = HybridRetrievalOutput(
            dense_results=[result],
            bm25_results=[result],
            fused_results=[result],
            latency_ms=150,
        )
        assert len(output.dense_results) == 1
        assert len(output.bm25_results) == 1
        assert len(output.fused_results) == 1
        assert output.latency_ms == 150


class TestRerankedResult:
    """Test RerankedResult model."""

    def test_create(self):
        """Test creating RerankedResult."""
        chunk = DocumentChunk(content="Test", source="src")
        result = RerankedResult(chunk=chunk, original_rank=3, rerank_score=0.92, final_rank=1)
        assert result.chunk == chunk
        assert result.original_rank == 3
        assert result.rerank_score == 0.92
        assert result.final_rank == 1


class TestToolInput:
    """Test ToolInput model."""

    def test_create(self):
        """Test creating ToolInput."""
        tool_input = ToolInput(tool_name="calculator", parameters={"expression": "2 + 2"})
        assert tool_input.tool_name == "calculator"
        assert tool_input.parameters == {"expression": "2 + 2"}


class TestToolOutput:
    """Test ToolOutput model."""

    def test_create_success(self):
        """Test creating ToolOutput with success."""
        output = ToolOutput(tool_name="calculator", success=True, result=4, latency_ms=50)
        assert output.tool_name == "calculator"
        assert output.success is True
        assert output.result == 4
        assert output.error is None
        assert output.latency_ms == 50

    def test_create_failure(self):
        """Test creating ToolOutput with failure."""
        output = ToolOutput(
            tool_name="calculator",
            success=False,
            result=None,
            error="Invalid expression",
            latency_ms=10,
        )
        assert output.success is False
        assert output.error == "Invalid expression"


class TestCitation:
    """Test Citation model."""

    def test_create(self):
        """Test creating Citation."""
        citation = Citation(
            chunk_id="123e4567-e89b-12d3-a456-426614174000",
            text_snippet="The capital is Paris",
            claim="Paris is the capital",
        )
        assert citation.chunk_id == "123e4567-e89b-12d3-a456-426614174000"
        assert citation.text_snippet == "The capital is Paris"
        assert citation.claim == "Paris is the capital"


class TestGeneratedAnswer:
    """Test GeneratedAnswer model."""

    def test_create(self):
        """Test creating GeneratedAnswer."""
        citation = Citation(
            chunk_id="123e4567-e89b-12d3-a456-426614174000",
            text_snippet="The capital is Paris",
            claim="Paris is the capital",
        )
        answer = GeneratedAnswer(
            answer="The capital of France is Paris [123e4567-e89b-12d3-a456-426614174000].",
            citations=[citation],
            confidence=0.9,
            model_used="gpt-4o",
            token_usage={"input": 100, "output": 50},
        )
        assert "Paris" in answer.answer
        assert len(answer.citations) == 1
        assert answer.confidence == 0.9
        assert answer.model_used == "gpt-4o"
        assert answer.token_usage == {"input": 100, "output": 50}

    def test_confidence_bounds(self):
        """Test that confidence is validated."""
        with pytest.raises(Exception):
            GeneratedAnswer(
                answer="Test",
                citations=[],
                confidence=1.5,
                model_used="gpt-4o",
                token_usage={},
            )


class TestReflectionResult:
    """Test ReflectionResult model."""

    def test_create_not_triggered(self):
        """Test creating ReflectionResult not triggered."""
        result = ReflectionResult(
            triggered=False,
            faithfulness_score=0.9,
            citation_coverage=1.0,
            confidence_score=0.85,
            issues=[],
            retry_count=0,
        )
        assert result.triggered is False
        assert result.faithfulness_score == 0.9
        assert result.citation_coverage == 1.0

    def test_create_triggered(self):
        """Test creating ReflectionResult triggered."""
        result = ReflectionResult(
            triggered=True,
            faithfulness_score=0.6,
            citation_coverage=0.5,
            confidence_score=0.5,
            issues=["Low faithfulness", "Citation missing"],
            retry_count=1,
        )
        assert result.triggered is True
        assert len(result.issues) == 2
        assert result.retry_count == 1


class TestQueryRequest:
    """Test QueryRequest model."""

    def test_create_minimal(self):
        """Test creating QueryRequest with minimal fields."""
        request = QueryRequest(query="What is the capital of France?")
        assert request.query == "What is the capital of France?"
        assert request.user_id is None
        assert request.session_id is None
        assert request.metadata == {}

    def test_create_full(self):
        """Test creating QueryRequest with all fields."""
        request = QueryRequest(
            query="What is the capital?",
            user_id="user123",
            session_id="session456",
            metadata={"source": "web"},
        )
        assert request.user_id == "user123"
        assert request.session_id == "session456"
        assert request.metadata == {"source": "web"}


class TestQueryResponse:
    """Test QueryResponse model."""

    def test_create(self):
        """Test creating QueryResponse."""
        citation = Citation(
            chunk_id="123e4567-e89b-12d3-a456-426614174000",
            text_snippet="The capital is Paris",
            claim="Paris is the capital",
        )
        reflection = ReflectionResult(
            triggered=False,
            faithfulness_score=0.9,
            citation_coverage=1.0,
            confidence_score=0.85,
            issues=[],
            retry_count=0,
        )

        response = QueryResponse(
            trace_id="trace123",
            query="What is the capital?",
            answer="Paris is the capital.",
            citations=[citation],
            confidence=0.9,
            route_taken=QueryRoute.RETRIEVAL,
            tools_used=[],
            reflection=reflection,
            latency_ms=1000,
            cost_estimate_usd=0.01,
            timestamp=datetime.utcnow(),
        )
        assert response.trace_id == "trace123"
        assert response.answer == "Paris is the capital."
        assert response.route_taken == QueryRoute.RETRIEVAL
        assert response.latency_ms == 1000


class TestSpanMetrics:
    """Test SpanMetrics model."""

    def test_create(self):
        """Test creating SpanMetrics."""
        start = datetime.utcnow()
        end = datetime.utcnow()
        metrics = SpanMetrics(
            start_time=start,
            end_time=end,
            latency_ms=100,
            model="gpt-4o",
            token_usage={"input": 50, "output": 25},
        )
        assert metrics.start_time == start
        assert metrics.end_time == end
        assert metrics.latency_ms == 100
        assert metrics.model == "gpt-4o"


class TestToolSpanMetrics:
    """Test ToolSpanMetrics model."""

    def test_create(self):
        """Test creating ToolSpanMetrics."""
        start = datetime.utcnow()
        end = datetime.utcnow()
        metrics = ToolSpanMetrics(
            start_time=start,
            end_time=end,
            latency_ms=50,
            tool_name="calculator",
            success=True,
        )
        assert metrics.tool_name == "calculator"
        assert metrics.success is True


class TestQueryTrace:
    """Test QueryTrace model."""

    def test_create(self):
        """Test creating QueryTrace."""
        trace = QueryTrace(
            trace_id="trace123",
            query="What is the capital?",
            timestamp=datetime.utcnow(),
            spans={"router": {"latency_ms": 100}},
            cost_estimate_usd=0.01,
            total_latency_ms=1000,
        )
        assert trace.trace_id == "trace123"
        assert trace.query == "What is the capital?"
        assert trace.cost_estimate_usd == 0.01
        assert trace.total_latency_ms == 1000


class TestGoldenQuery:
    """Test GoldenQuery model."""

    def test_create(self):
        """Test creating GoldenQuery."""
        query = GoldenQuery(
            id="q001",
            query="What is the capital?",
            expected_answer="Paris",
            expected_sources=["source1"],
            tags=["geography", "easy"],
            difficulty="easy",
        )
        assert query.id == "q001"
        assert query.expected_answer == "Paris"
        assert query.difficulty == "easy"

    def test_difficulty_values(self):
        """Test that only valid difficulty values are accepted."""
        # Valid values
        for diff in ["easy", "medium", "hard"]:
            query = GoldenQuery(
                id="q001",
                query="Test",
                expected_answer="Answer",
                expected_sources=[],
                tags=[],
                difficulty=diff,
            )
            assert query.difficulty == diff


class TestGoldenDataset:
    """Test GoldenDataset model."""

    def test_create(self):
        """Test creating GoldenDataset."""
        query1 = GoldenQuery(
            id="q001",
            query="What is the capital?",
            expected_answer="Paris",
            expected_sources=["source1"],
            tags=["geography"],
            difficulty="easy",
        )
        query2 = GoldenQuery(
            id="q002",
            query="What is 2+2?",
            expected_answer="4",
            expected_sources=[],
            tags=["math"],
            difficulty="easy",
        )

        dataset = GoldenDataset(
            dataset_id="golden_v1",
            created_at=datetime.utcnow(),
            queries=[query1, query2],
        )
        assert dataset.dataset_id == "golden_v1"
        assert len(dataset.queries) == 2


class TestEvaluationMetrics:
    """Test EvaluationMetrics model."""

    def test_create(self):
        """Test creating EvaluationMetrics."""
        metrics = EvaluationMetrics(
            faithfulness=0.9,
            answer_relevance=0.85,
            retrieval_precision_at_k=0.8,
            retrieval_recall=0.75,
            avg_cost_usd=0.05,
            p50_latency_ms=800,
            p95_latency_ms=2000,
            hallucination_rate=0.05,
            citation_coverage=0.95,
        )
        assert metrics.faithfulness == 0.9
        assert metrics.hallucination_rate == 0.05
        assert metrics.p50_latency_ms == 800


class TestEvaluationReport:
    """Test EvaluationReport model."""

    def test_create(self):
        """Test creating EvaluationReport."""
        metrics = EvaluationMetrics(
            faithfulness=0.9,
            answer_relevance=0.85,
            retrieval_precision_at_k=0.8,
            retrieval_recall=0.75,
            avg_cost_usd=0.05,
            p50_latency_ms=800,
            p95_latency_ms=2000,
            hallucination_rate=0.05,
            citation_coverage=0.95,
        )

        report = EvaluationReport(
            dataset_id="golden_v1",
            run_timestamp=datetime.utcnow(),
            total_queries=100,
            metrics=metrics,
            results=[{"query_id": "q001", "passed": True}],
        )
        assert report.dataset_id == "golden_v1"
        assert report.total_queries == 100
        assert report.metrics.faithfulness == 0.9


class TestInsufficientEvidenceResponse:
    """Test InsufficientEvidenceResponse model."""

    def test_create(self):
        """Test creating InsufficientEvidenceResponse."""
        response = InsufficientEvidenceResponse(
            answer="INSUFFICIENT EVIDENCE",
            confidence=0.0,
            reason="No reliable sources found",
            suggested_queries=["alternative query 1", "alternative query 2"],
        )
        assert response.answer == "INSUFFICIENT EVIDENCE"
        assert response.confidence == 0.0
        assert response.reason == "No reliable sources found"
        assert len(response.suggested_queries) == 2


class TestModelSerialization:
    """Test model serialization/deserialization."""

    def test_document_chunk_json(self):
        """Test DocumentChunk JSON serialization."""
        chunk = DocumentChunk(content="Test", source="src")
        json_str = chunk.model_dump_json()
        assert "Test" in json_str
        assert "src" in json_str

    def test_query_route_serialization(self):
        """Test QueryRoute serialization."""
        output = RouterOutput(route=QueryRoute.RETRIEVAL, confidence=0.9, reason="Test")
        data = output.model_dump()
        assert data["route"] == "RETRIEVAL"

    def test_nested_models(self):
        """Test nested model serialization."""
        chunk = DocumentChunk(content="Test", source="src")
        result = RetrievalResult(chunk=chunk, score=0.9, rank=1)
        data = result.model_dump()
        assert data["score"] == 0.9
        assert data["chunk"]["content"] == "Test"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
