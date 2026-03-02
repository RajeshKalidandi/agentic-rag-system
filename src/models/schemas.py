import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class QueryRoute(str, Enum):
    """Query routing categories."""

    RETRIEVAL = "RETRIEVAL"
    TOOL_CALL = "TOOL_CALL"
    DIRECT_GENERATION = "DIRECT_GENERATION"
    MULTI_STEP = "MULTI_STEP"


class DocumentChunk(BaseModel):
    """A chunk of a document with embedding."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    source: str
    section: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    """A document with chunks."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source: str
    content: str
    chunks: List[DocumentChunk] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RouterOutput(BaseModel):
    """Output from query router."""

    route: QueryRoute
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str
    suggested_tools: List[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Single retrieval result with score."""

    chunk: DocumentChunk
    score: float
    rank: int


class HybridRetrievalOutput(BaseModel):
    """Output from hybrid retrieval."""

    dense_results: List[RetrievalResult]
    bm25_results: List[RetrievalResult]
    fused_results: List[RetrievalResult]
    latency_ms: int


class RerankedResult(BaseModel):
    """Result after reranking."""

    chunk: DocumentChunk
    original_rank: int
    rerank_score: float
    final_rank: int


class ToolInput(BaseModel):
    """Input to a tool."""

    tool_name: str
    parameters: Dict[str, Any]


class ToolOutput(BaseModel):
    """Output from a tool."""

    tool_name: str
    success: bool
    result: Any
    error: Optional[str] = None
    latency_ms: int


class Citation(BaseModel):
    """Citation for a claim."""

    chunk_id: str
    text_snippet: str
    claim: str


class GeneratedAnswer(BaseModel):
    """Generated answer with citations."""

    answer: str
    citations: List[Citation]
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_used: str
    token_usage: Dict[str, int]


class ReflectionResult(BaseModel):
    """Result from reflection loop."""

    triggered: bool
    faithfulness_score: float
    citation_coverage: float
    confidence_score: float
    issues: List[str]
    retry_count: int = 0


class QueryRequest(BaseModel):
    """Request to query the system."""

    query: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    """Response from query."""

    trace_id: str
    query: str
    answer: str
    citations: List[Citation]
    confidence: float
    route_taken: QueryRoute
    tools_used: List[ToolOutput]
    reflection: Optional[ReflectionResult]
    latency_ms: int
    cost_estimate_usd: float
    timestamp: datetime


class SpanMetrics(BaseModel):
    """Metrics for a single span."""

    start_time: datetime
    end_time: datetime
    latency_ms: int
    model: Optional[str] = None
    token_usage: Optional[Dict[str, int]] = None


class ToolSpanMetrics(SpanMetrics):
    """Metrics for tool execution span."""

    tool_name: str
    success: bool


class QueryTrace(BaseModel):
    """Full trace of a query execution."""

    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    spans: Dict[str, Any] = Field(default_factory=dict)
    cost_estimate_usd: float = 0.0
    total_latency_ms: int = 0


class GoldenQuery(BaseModel):
    """A query in the golden dataset."""

    id: str
    query: str
    expected_answer: str
    expected_sources: List[str]
    tags: List[str]
    difficulty: Literal["easy", "medium", "hard"]


class GoldenDataset(BaseModel):
    """Golden dataset for evaluation."""

    dataset_id: str
    created_at: datetime
    queries: List[GoldenQuery]


class EvaluationMetrics(BaseModel):
    """Evaluation metrics."""

    faithfulness: float
    answer_relevance: float
    retrieval_precision_at_k: float
    retrieval_recall: float
    avg_cost_usd: float
    p50_latency_ms: int
    p95_latency_ms: int
    hallucination_rate: float
    citation_coverage: float


class EvaluationReport(BaseModel):
    """Evaluation report."""

    dataset_id: str
    run_timestamp: datetime
    total_queries: int
    metrics: EvaluationMetrics
    results: List[Dict[str, Any]]


class InsufficientEvidenceResponse(BaseModel):
    """Response when evidence is insufficient."""

    answer: Literal["INSUFFICIENT EVIDENCE"]
    confidence: float = 0.0
    reason: str
    suggested_queries: List[str]


# Export all models
__all__ = [
    "QueryRoute",
    "DocumentChunk",
    "Document",
    "RouterOutput",
    "RetrievalResult",
    "HybridRetrievalOutput",
    "RerankedResult",
    "ToolInput",
    "ToolOutput",
    "Citation",
    "GeneratedAnswer",
    "ReflectionResult",
    "QueryRequest",
    "QueryResponse",
    "SpanMetrics",
    "ToolSpanMetrics",
    "QueryTrace",
    "GoldenQuery",
    "GoldenDataset",
    "EvaluationMetrics",
    "EvaluationReport",
    "InsufficientEvidenceResponse",
]
