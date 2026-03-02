# Agentic RAG System Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a production-grade Agentic RAG system with hybrid retrieval, agent routing, reflection loops, and full observability.

**Architecture:** Hexagonal architecture with FastAPI frontend, modular core components (router, retriever, generator, reflection), ChromaDB for vector storage, Redis for caching, and Langfuse-compatible tracing.

**Tech Stack:** Python 3.11+, FastAPI, Pydantic, ChromaDB, Redis, OpenAI GPT-4o, HuggingFace embeddings, pytest, Docker

---

## Overview

This plan breaks down the RAG system into 10 independent component modules that can be built in parallel by separate agents. Each module has clear boundaries, interfaces, and test requirements.

**Independent Modules:**
1. Project Setup & Configuration
2. Core Models & Schemas
3. Storage Layer (Vector DB + Cache)
4. Retrieval Layer (Hybrid BM25 + Dense)
5. Agent Router & Tools
6. Generation & LLM Integration
7. Reflection & Self-Correction
8. Observability (Tracing & Metrics)
9. API Layer (FastAPI Routes)
10. Evaluation Harness & Docker

---

## Module 1: Project Setup & Configuration

**Scope:** Initialize project structure, dependencies, and configuration

**Files to Create:**
- `pyproject.toml` - Dependencies and project metadata
- `.env.example` - Environment variable template
- `src/config.py` - Pydantic settings
- `src/__init__.py`
- Folder structure creation

**Dependencies:**
```toml
[tool.poetry.dependencies]
python = "^3.11"
fastapi = "^0.104.0"
uvicorn = {extras = ["standard"], version = "^0.24.0"}
pydantic = "^2.5.0"
pydantic-settings = "^2.1.0"
chromadb = "^0.4.18"
redis = "^5.0.0"
openai = "^1.3.0"
sentence-transformers = "^2.2.2"
rank-bm25 = "^0.2.2"
numpy = "^1.24.0"
structlog = "^23.2.0"
python-dotenv = "^1.0.0"

[tool.poetry.group.dev.dependencies]
pytest = "^7.4.0"
pytest-asyncio = "^0.21.0"
pytest-cov = "^4.1.0"
black = "^23.0.0"
isort = "^5.12.0"
mypy = "^1.7.0"
httpx = "^0.25.0"
```

**Config Schema (`src/config.py`):**
```python
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional

class Settings(BaseSettings):
    # API Keys
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(None, env="ANTHROPIC_API_KEY")
    
    # Vector DB
    vector_db_type: str = Field("chroma", env="VECTOR_DB_TYPE")  # chroma | pinecone
    chroma_persist_dir: str = Field("./chroma_db", env="CHROMA_PERSIST_DIR")
    pinecone_api_key: Optional[str] = Field(None, env="PINECONE_API_KEY")
    pinecone_index: Optional[str] = Field(None, env="PINECONE_INDEX")
    
    # Cache
    redis_url: str = Field("redis://localhost:6379/0", env="REDIS_URL")
    cache_ttl_seconds: int = Field(3600, env="CACHE_TTL_SECONDS")
    
    # Models
    embedding_model: str = Field("BAAI/bge-large-en-v1.5", env="EMBEDDING_MODEL")
    reranker_model: str = Field("cross-encoder/ms-marco-MiniLM-L-6-v2", env="RERANKER_MODEL")
    primary_llm: str = Field("gpt-4o", env="PRIMARY_LLM")
    fallback_llm: str = Field("gpt-4o-mini", env="FALLBACK_LLM")
    
    # Observability
    langfuse_public_key: Optional[str] = Field(None, env="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: Optional[str] = Field(None, env="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field("https://cloud.langfuse.com", env="LANGFUSE_HOST")
    
    # Performance
    max_concurrent_requests: int = Field(100, env="MAX_CONCURRENT_REQUESTS")
    request_timeout_seconds: int = Field(60, env="REQUEST_TIMEOUT_SECONDS")
    rate_limit_rpm: int = Field(100, env="RATE_LIMIT_RPM")
    
    # Reflection
    max_reflection_retries: int = Field(2, env="MAX_REFLECTION_RETRIES")
    faithfulness_threshold: float = Field(0.8, env="FAITHFULNESS_THRESHOLD")
    citation_coverage_threshold: float = Field(1.0, env="CITATION_COVERAGE_THRESHOLD")
    
    # Retrieval
    chunk_size: int = Field(512, env="CHUNK_SIZE")
    chunk_overlap: int = Field(128, env="CHUNK_OVERLAP")
    rerank_top_k: int = Field(5, env="RERANK_TOP_K")
    hybrid_alpha: float = Field(0.7, env="HYBRID_ALPHA")  # 0=BM25, 1=Dense
    
    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()
```

**Success Criteria:**
- `poetry install` succeeds
- `python -c "from src.config import settings; print(settings.primary_llm)"` works
- All folder structure created per context.md

---

## Module 2: Core Models & Schemas

**Scope:** Define all Pydantic models for data structures

**Files:**
- Create: `src/models/schemas.py`
- Create: `src/models/__init__.py`

**Models to Implement:**

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Literal
from datetime import datetime
from enum import Enum
import uuid

# Enums
class QueryRoute(str, Enum):
    RETRIEVAL = "RETRIEVAL"
    TOOL_CALL = "TOOL_CALL"
    DIRECT_GENERATION = "DIRECT_GENERATION"
    MULTI_STEP = "MULTI_STEP"

# Document Models
class DocumentChunk(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    source: str
    section: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

class Document(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source: str
    content: str
    chunks: List[DocumentChunk] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

# Router Models
class RouterOutput(BaseModel):
    route: QueryRoute
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str
    suggested_tools: List[str] = Field(default_factory=list)

# Retrieval Models
class RetrievalResult(BaseModel):
    chunk: DocumentChunk
    score: float
    rank: int

class HybridRetrievalOutput(BaseModel):
    dense_results: List[RetrievalResult]
    bm25_results: List[RetrievalResult]
    fused_results: List[RetrievalResult]
    latency_ms: int

class RerankedResult(BaseModel):
    chunk: DocumentChunk
    original_rank: int
    rerank_score: float
    final_rank: int

# Tool Models
class ToolInput(BaseModel):
    tool_name: str
    parameters: Dict[str, Any]

class ToolOutput(BaseModel):
    tool_name: str
    success: bool
    result: Any
    error: Optional[str] = None
    latency_ms: int

# Generation Models
class Citation(BaseModel):
    chunk_id: str
    text_snippet: str
    claim: str

class GeneratedAnswer(BaseModel):
    answer: str
    citations: List[Citation]
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_used: str
    token_usage: Dict[str, int]

# Reflection Models
class ReflectionResult(BaseModel):
    triggered: bool
    faithfulness_score: float
    citation_coverage: float
    confidence_score: float
    issues: List[str]
    retry_count: int = 0

# Query Models
class QueryRequest(BaseModel):
    query: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

class QueryResponse(BaseModel):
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

# Observability Models
class SpanMetrics(BaseModel):
    start_time: datetime
    end_time: datetime
    latency_ms: int
    model: Optional[str] = None
    token_usage: Optional[Dict[str, int]] = None

class ToolSpanMetrics(SpanMetrics):
    tool_name: str
    success: bool

class QueryTrace(BaseModel):
    trace_id: str
    query: str
    timestamp: datetime
    spans: Dict[str, Any]  # router, retrieval, reranking, generation, reflection
    cost_estimate_usd: float
    total_latency_ms: int

# Evaluation Models
class GoldenQuery(BaseModel):
    id: str
    query: str
    expected_answer: str
    expected_sources: List[str]
    tags: List[str]
    difficulty: Literal["easy", "medium", "hard"]

class GoldenDataset(BaseModel):
    dataset_id: str
    created_at: datetime
    queries: List[GoldenQuery]

class EvaluationMetrics(BaseModel):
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
    dataset_id: str
    run_timestamp: datetime
    total_queries: int
    metrics: EvaluationMetrics
    results: List[Dict[str, Any]]
```

**Success Criteria:**
- All models import without errors
- `pytest tests/unit/test_schemas.py` passes validation tests

---

## Module 3: Storage Layer (Vector DB + Cache)

**Scope:** Implement ChromaDB wrapper and Redis cache

**Files:**
- Create: `src/storage/vector_db.py`
- Create: `src/storage/cache.py`
- Create: `src/storage/__init__.py`
- Create: `tests/unit/test_storage.py`

**Vector DB Interface:**
```python
from abc import ABC, abstractmethod
from typing import List, Optional
from src.models.schemas import DocumentChunk
import chromadb
from chromadb.config import Settings as ChromaSettings

class VectorDBInterface(ABC):
    @abstractmethod
    async def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        pass
    
    @abstractmethod
    async def search(self, query_embedding: List[float], top_k: int = 20) -> List[tuple[DocumentChunk, float]]:
        pass
    
    @abstractmethod
    async def delete_by_source(self, source: str) -> None:
        pass

class ChromaDBStore(VectorDBInterface):
    def __init__(self, persist_dir: str = "./chroma_db"):
        self.client = chromadb.Client(
            ChromaSettings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=persist_dir
            )
        )
        self.collection = self.client.get_or_create_collection("rag_documents")
    
    async def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        # Implementation
        pass
    
    async def search(self, query_embedding: List[float], top_k: int = 20) -> List[tuple[DocumentChunk, float]]:
        # Implementation
        pass
```

**Cache Interface:**
```python
import redis.asyncio as redis
from typing import Optional, Any
import json
import hashlib

class Cache:
    def __init__(self, redis_url: str = "redis://localhost:6379/0"):
        self.client = redis.from_url(redis_url)
    
    def _make_key(self, prefix: str, data: str) -> str:
        hash_val = hashlib.md5(data.encode()).hexdigest()
        return f"{prefix}:{hash_val}"
    
    async def get_embedding(self, text: str) -> Optional[List[float]]:
        key = self._make_key("emb", text)
        data = await self.client.get(key)
        if data:
            return json.loads(data)
        return None
    
    async def set_embedding(self, text: str, embedding: List[float], ttl: int = 3600) -> None:
        key = self._make_key("emb", text)
        await self.client.setex(key, ttl, json.dumps(embedding))
    
    async def get_router_decision(self, query: str) -> Optional[dict]:
        # Cache router decisions
        pass
    
    async def get_retrieved_chunks(self, query: str) -> Optional[List[DocumentChunk]]:
        # Cache retrieved chunks
        pass
```

**Success Criteria:**
- Can add/search/delete chunks
- Redis cache works for embeddings
- Tests pass

---

## Module 4: Retrieval Layer (Hybrid BM25 + Dense)

**Scope:** Implement hybrid retrieval with BM25 + dense embeddings + reranking

**Files:**
- Create: `src/core/retriever.py`
- Create: `src/core/reranker.py`
- Create: `src/core/__init__.py`
- Create: `tests/unit/test_retriever.py`

**Dense Embedding Model:**
```python
from sentence_transformers import SentenceTransformer
from typing import List

class EmbeddingModel:
    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5"):
        self.model = SentenceTransformer(model_name)
    
    def encode(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()
```

**BM25 Implementation:**
```python
from rank_bm25 import BM25Okapi
from typing import List
import re

class BM25Retriever:
    def __init__(self):
        self.bm25 = None
        self.corpus = []
        self.tokenized_corpus = []
    
    def _tokenize(self, text: str) -> List[str]:
        # Simple tokenization
        return re.findall(r'\w+', text.lower())
    
    def index(self, chunks: List[DocumentChunk]):
        self.corpus = chunks
        self.tokenized_corpus = [self._tokenize(c.content) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
    
    def search(self, query: str, top_k: int = 20) -> List[tuple[int, float]]:
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        # Return top_k (index, score) pairs
        pass
```

**Hybrid Retriever:**
```python
from src.models.schemas import HybridRetrievalOutput, RetrievalResult, DocumentChunk
from src.storage.vector_db import VectorDBInterface
from typing import List
import numpy as np

class HybridRetriever:
    def __init__(
        self,
        vector_db: VectorDBInterface,
        embedding_model: EmbeddingModel,
        bm25_retriever: BM25Retriever,
        alpha: float = 0.7  # 0 = BM25 only, 1 = Dense only
    ):
        self.vector_db = vector_db
        self.embedding_model = embedding_model
        self.bm25 = bm25_retriever
        self.alpha = alpha
    
    async def retrieve(self, query: str, top_k: int = 20) -> HybridRetrievalOutput:
        # Get dense results
        query_emb = self.embedding_model.encode([query])[0]
        dense_results = await self.vector_db.search(query_emb, top_k)
        
        # Get BM25 results
        bm25_results = self.bm25.search(query, top_k)
        
        # Fuse using Reciprocal Rank Fusion
        fused = self._reciprocal_rank_fusion(dense_results, bm25_results)
        
        return HybridRetrievalOutput(
            dense_results=[...],
            bm25_results=[...],
            fused_results=fused,
            latency_ms=...
        )
    
    def _reciprocal_rank_fusion(
        self,
        dense: List[tuple[DocumentChunk, float]],
        bm25: List[tuple[int, float]],
        k: int = 60
    ) -> List[RetrievalResult]:
        # RRF formula: score = sum(1 / (k + rank))
        pass
```

**Reranker:**
```python
from sentence_transformers import CrossEncoder
from src.models.schemas import RerankedResult

class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)
    
    def rerank(
        self,
        query: str,
        chunks: List[DocumentChunk],
        top_k: int = 5
    ) -> List[RerankedResult]:
        pairs = [[query, chunk.content] for chunk in chunks]
        scores = self.model.predict(pairs)
        
        # Sort by score and return top_k
        pass
```

**Success Criteria:**
- Hybrid retrieval works with RRF fusion
- Reranking improves results
- Tests pass with mocked embeddings

---

## Module 5: Agent Router & Tools

**Scope:** Implement query routing and tool system

**Files:**
- Create: `src/core/router.py`
- Create: `src/tools/base.py`
- Create: `src/tools/calculator.py`
- Create: `src/tools/web_search.py`
- Create: `src/tools/code_interpreter.py`
- Create: `src/tools/__init__.py`
- Create: `tests/unit/test_router.py`
- Create: `tests/unit/test_tools.py`

**Base Tool Interface:**
```python
from abc import ABC, abstractmethod
from src.models.schemas import ToolInput, ToolOutput

class BaseTool(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass
    
    @property
    @abstractmethod
    def description(self) -> str:
        pass
    
    @abstractmethod
    async def execute(self, input: ToolInput) -> ToolOutput:
        pass

class CalculatorTool(BaseTool):
    @property
    def name(self) -> str:
        return "calculator"
    
    @property
    def description(self) -> str:
        return "Perform mathematical calculations"
    
    async def execute(self, input: ToolInput) -> ToolOutput:
        # Safe eval with restricted scope
        pass

class WebSearchTool(BaseTool):
    @property
    def name(self) -> str:
        return "web_search"
    
    async def execute(self, input: ToolInput) -> ToolOutput:
        # Stub implementation
        return ToolOutput(
            tool_name=self.name,
            success=False,
            result=None,
            error="Web search not implemented",
            latency_ms=0
        )
```

**Router:**
```python
import openai
from src.models.schemas import RouterOutput, QueryRoute
from src.config import settings
import json

class QueryRouter:
    def __init__(self):
        self.client = openai.AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.fallback_llm  # Use smaller model for routing
    
    async def route(self, query: str) -> RouterOutput:
        prompt = f"""
        Analyze the following query and classify it into one of these categories:
        - RETRIEVAL: Factual queries requiring knowledge base lookup
        - TOOL_CALL: Queries requiring external tools (calculator, search)
        - DIRECT_GENERATION: Creative/open-ended queries
        - MULTI_STEP: Complex queries requiring planning
        
        Query: {query}
        
        Respond in JSON format:
        {{
            "route": "RETRIEVAL|TOOL_CALL|DIRECT_GENERATION|MULTI_STEP",
            "confidence": 0.0-1.0,
            "reason": "explanation",
            "suggested_tools": ["tool_name"]
        }}
        """
        
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        return RouterOutput(**result)
```

**Tool Registry:**
```python
from typing import Dict, Type

class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
    
    def register(self, tool: BaseTool):
        self._tools[tool.name] = tool
    
    def get(self, name: str) -> BaseTool:
        return self._tools.get(name)
    
    def list_tools(self) -> list:
        return [
            {"name": t.name, "description": t.description}
            for t in self._tools.values()
        ]
```

**Success Criteria:**
- Router correctly classifies queries
- Calculator tool works for math
- Tool registry manages tools

---

## Module 6: Generation & LLM Integration

**Scope:** Implement LLM answer generation with citation enforcement

**Files:**
- Create: `src/core/generator.py`
- Create: `tests/unit/test_generator.py`

**Generator:**
```python
import openai
from src.models.schemas import GeneratedAnswer, DocumentChunk, Citation
from src.config import settings
from typing import List
import json
import re

class AnswerGenerator:
    def __init__(self):
        self.client = openai.AsyncOpenAI(api_key=settings.openai_api_key)
        self.primary_model = settings.primary_llm
        self.fallback_model = settings.fallback_llm
    
    async def generate(
        self,
        query: str,
        chunks: List[DocumentChunk],
        timeout: int = 30
    ) -> GeneratedAnswer:
        context = self._format_context(chunks)
        
        prompt = f"""
        Answer the following question using ONLY the provided context.
        You MUST cite your sources using [chunk_id] format after each claim.
        If you cannot answer from the context, say "INSUFFICIENT EVIDENCE".
        
        Context:
        {context}
        
        Question: {query}
        
        Respond in JSON format:
        {{
            "answer": "your answer with [chunk_id] citations",
            "citations": [
                {{
                    "chunk_id": "id",
                    "text_snippet": "quoted text",
                    "claim": "claim supported by snippet"
                }}
            ],
            "confidence": 0.0-1.0
        }}
        """
        
        try:
            response = await self.client.chat.completions.create(
                model=self.primary_model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                timeout=timeout
            )
        except Exception as e:
            # Fallback to smaller model
            response = await self.client.chat.completions.create(
                model=self.fallback_model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                timeout=timeout
            )
        
        result = json.loads(response.choices[0].message.content)
        
        # Parse citations and validate
        citations = [Citation(**c) for c in result.get("citations", [])]
        
        return GeneratedAnswer(
            answer=result["answer"],
            citations=citations,
            confidence=result.get("confidence", 0.5),
            model_used=response.model,
            token_usage={
                "input": response.usage.prompt_tokens,
                "output": response.usage.completion_tokens
            }
        )
    
    def _format_context(self, chunks: List[DocumentChunk]) -> str:
        formatted = []
        for chunk in chunks:
            formatted.append(f"[{chunk.id}] {chunk.content}")
        return "\n\n".join(formatted)
    
    def validate_citations(
        self,
        answer: GeneratedAnswer,
        available_chunks: List[DocumentChunk]
    ) -> tuple[bool, List[str]]:
        """Validate that all citations map to retrieved chunks"""
        available_ids = {c.id for c in available_chunks}
        issues = []
        
        for citation in answer.citations:
            if citation.chunk_id not in available_ids:
                issues.append(f"Invalid citation: {citation.chunk_id}")
        
        return len(issues) == 0, issues
```

**Success Criteria:**
- Generates structured answers
- Validates citations
- Falls back on timeout/error

---

## Module 7: Reflection & Self-Correction

**Scope:** Implement reflection loop with faithfulness checking

**Files:**
- Create: `src/core/reflection.py`
- Create: `tests/unit/test_reflection.py`

**Reflection Engine:**
```python
from src.models.schemas import ReflectionResult, GeneratedAnswer, DocumentChunk
from src.config import settings
import openai
import json
from typing import List, Tuple

class ReflectionEngine:
    def __init__(self):
        self.client = openai.AsyncOpenAI(api_key=settings.openai_api_key)
        self.max_retries = settings.max_reflection_retries
        self.faithfulness_threshold = settings.faithfulness_threshold
        self.citation_threshold = settings.citation_coverage_threshold
    
    async def reflect(
        self,
        query: str,
        answer: GeneratedAnswer,
        chunks: List[DocumentChunk],
        retry_count: int = 0
    ) -> ReflectionResult:
        """
        Check faithfulness and citation coverage
        """
        faithfulness_score = await self._check_faithfulness(answer, chunks)
        citation_coverage = self._check_citation_coverage(answer)
        confidence_score = answer.confidence
        
        issues = []
        
        if faithfulness_score < self.faithfulness_threshold:
            issues.append(f"Faithfulness score {faithfulness_score:.2f} below threshold")
        
        if citation_coverage < self.citation_threshold:
            issues.append(f"Citation coverage {citation_coverage:.2f} below threshold")
        
        if confidence_score < 0.7:
            issues.append(f"Confidence score {confidence_score:.2f} below threshold")
        
        triggered = len(issues) > 0 and retry_count < self.max_retries
        
        return ReflectionResult(
            triggered=triggered,
            faithfulness_score=faithfulness_score,
            citation_coverage=citation_coverage,
            confidence_score=confidence_score,
            issues=issues,
            retry_count=retry_count
        )
    
    async def _check_faithfulness(
        self,
        answer: GeneratedAnswer,
        chunks: List[DocumentChunk]
    ) -> float:
        """
        Use LLM to judge if claims in answer are supported by context
        """
        context = "\n\n".join([c.content for c in chunks])
        
        prompt = f"""
        Evaluate if the following answer is fully supported by the context.
        For each claim in the answer, check if it can be verified from the context.
        
        Context:
        {context}
        
        Answer:
        {answer.answer}
        
        Rate the faithfulness from 0.0 to 1.0 where:
        - 1.0 = All claims fully supported by context
        - 0.5 = Some claims supported, some unsupported
        - 0.0 = No claims supported or contradicts context
        
        Respond in JSON:
        {{
            "faithfulness_score": 0.0-1.0,
            "unsupported_claims": ["claim1", "claim2"],
            "reason": "explanation"
        }}
        """
        
        response = await self.client.chat.completions.create(
            model=settings.fallback_llm,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        return result.get("faithfulness_score", 0.0)
    
    def _check_citation_coverage(self, answer: GeneratedAnswer) -> float:
        """
        Check if all factual claims have citations
        """
        # Simple heuristic: count citation markers vs sentences
        import re
        sentences = re.split(r'[.!?]+', answer.answer)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        citation_pattern = r'\[\w{8}-\w{4}-\w{4}-\w{4}-\w{12}\]'
        citations_found = len(re.findall(citation_pattern, answer.answer))
        
        if not sentences:
            return 1.0
        
        # Estimate coverage based on sentences with citations
        return min(1.0, citations_found / max(1, len(sentences) * 0.5))

class InsufficientEvidenceHandler:
    @staticmethod
    def create_response(reason: str) -> dict:
        return {
            "answer": "INSUFFICIENT EVIDENCE",
            "confidence": 0.0,
            "reason": reason,
            "suggested_queries": ["alternative search terms"]
        }
```

**Success Criteria:**
- Faithfulness checking works
- Reflection triggers retries appropriately
- Max 2 retries enforced

---

## Module 8: Observability (Tracing & Metrics)

**Scope:** Implement distributed tracing and metrics collection

**Files:**
- Create: `src/observability/tracer.py`
- Create: `src/observability/metrics.py`
- Create: `src/observability/logging_config.py`
- Create: `src/observability/__init__.py`
- Create: `tests/unit/test_observability.py`

**Tracer:**
```python
from contextvars import ContextVar
from datetime import datetime
from typing import Dict, Any, Optional
from src.models.schemas import QueryTrace, SpanMetrics
import uuid
import json
import structlog

logger = structlog.get_logger()

# Context variable for current trace
current_trace_id: ContextVar[str] = ContextVar('trace_id', default='')

class Tracer:
    def __init__(self):
        self.spans: Dict[str, Any] = {}
        self.start_times: Dict[str, datetime] = {}
    
    def start_trace(self, query: str) -> str:
        trace_id = str(uuid.uuid4())
        current_trace_id.set(trace_id)
        self.spans[trace_id] = {
            "trace_id": trace_id,
            "query": query,
            "timestamp": datetime.utcnow().isoformat(),
            "spans": {},
            "cost_estimate_usd": 0.0,
            "total_latency_ms": 0
        }
        return trace_id
    
    def start_span(self, span_name: str) -> None:
        trace_id = current_trace_id.get()
        if not trace_id:
            return
        
        self.start_times[f"{trace_id}:{span_name}"] = datetime.utcnow()
        self.spans[trace_id]["spans"][span_name] = {
            "start_time": datetime.utcnow().isoformat()
        }
    
    def end_span(
        self,
        span_name: str,
        model: Optional[str] = None,
        token_usage: Optional[Dict[str, int]] = None,
        **kwargs
    ) -> None:
        trace_id = current_trace_id.get()
        if not trace_id:
            return
        
        start_key = f"{trace_id}:{span_name}"
        start_time = self.start_times.get(start_key)
        end_time = datetime.utcnow()
        
        if start_time:
            latency_ms = int((end_time - start_time).total_seconds() * 1000)
        else:
            latency_ms = 0
        
        span_data = self.spans[trace_id]["spans"][span_name]
        span_data.update({
            "end_time": end_time.isoformat(),
            "latency_ms": latency_ms,
            **kwargs
        })
        
        if model:
            span_data["model"] = model
        if token_usage:
            span_data["token_usage"] = token_usage
            # Estimate cost (simplified)
            cost = self._estimate_cost(model, token_usage)
            self.spans[trace_id]["cost_estimate_usd"] += cost
    
    def _estimate_cost(self, model: str, token_usage: Dict[str, int]) -> float:
        # Simplified cost model
        costs = {
            "gpt-4o": {"input": 0.005, "output": 0.015},
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006}
        }
        model_costs = costs.get(model, costs["gpt-4o-mini"])
        
        input_tokens = token_usage.get("input", 0)
        output_tokens = token_usage.get("output", 0)
        
        return (input_tokens / 1000 * model_costs["input"] + 
                output_tokens / 1000 * model_costs["output"])
    
    def end_trace(self, total_latency_ms: int) -> QueryTrace:
        trace_id = current_trace_id.get()
        if not trace_id:
            raise ValueError("No active trace")
        
        self.spans[trace_id]["total_latency_ms"] = total_latency_ms
        
        # Log the trace
        logger.info(
            "query_completed",
            trace_id=trace_id,
            query=self.spans[trace_id]["query"],
            total_latency_ms=total_latency_ms,
            cost_usd=self.spans[trace_id]["cost_estimate_usd"]
        )
        
        return QueryTrace(**self.spans[trace_id])

# Global tracer instance
tracer = Tracer()
```

**Metrics:**
```python
from prometheus_client import Counter, Histogram, Gauge
from typing import Dict

class MetricsCollector:
    def __init__(self):
        # Latency metrics
        self.query_latency = Histogram(
            'rag_query_latency_seconds',
            'Query latency in seconds',
            buckets=[0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
        )
        
        # Quality metrics
        self.hallucination_rate = Gauge(
            'rag_hallucination_rate',
            'Percentage of queries with hallucinations'
        )
        self.citation_coverage = Gauge(
            'rag_citation_coverage',
            'Average citation coverage percentage'
        )
        
        # Cost metrics
        self.query_cost = Counter(
            'rag_query_cost_dollars',
            'Total query cost in USD'
        )
        
        # Tool metrics
        self.tool_executions = Counter(
            'rag_tool_executions_total',
            'Total tool executions',
            ['tool_name', 'status']
        )
        
        # Reflection metrics
        self.reflection_triggers = Counter(
            'rag_reflection_triggers_total',
            'Total reflection triggers'
        )
        
        # Cache metrics
        self.cache_hits = Counter(
            'rag_cache_hits_total',
            'Total cache hits',
            ['cache_type']
        )
        self.cache_misses = Counter(
            'rag_cache_misses_total',
            'Total cache misses',
            ['cache_type']
        )
    
    def record_query_latency(self, latency_seconds: float):
        self.query_latency.observe(latency_seconds)
    
    def record_hallucination_rate(self, rate: float):
        self.hallucination_rate.set(rate)
    
    def record_citation_coverage(self, coverage: float):
        self.citation_coverage.set(coverage)
    
    def record_cost(self, cost_usd: float):
        self.query_cost.inc(cost_usd)
    
    def record_tool_execution(self, tool_name: str, success: bool):
        status = "success" if success else "failure"
        self.tool_executions.labels(tool_name=tool_name, status=status).inc()
    
    def record_reflection_trigger(self):
        self.reflection_triggers.inc()
    
    def record_cache_hit(self, cache_type: str):
        self.cache_hits.labels(cache_type=cache_type).inc()
    
    def record_cache_miss(self, cache_type: str):
        self.cache_misses.labels(cache_type=cache_type).inc()

# Global metrics instance
metrics = MetricsCollector()
```

**Logging Config:**
```python
import structlog
import logging
import sys

def configure_logging():
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer()
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=logging.INFO,
    )
```

**Success Criteria:**
- Traces capture all spans
- Metrics export to Prometheus format
- Structured JSON logging works

---

## Module 9: API Layer (FastAPI Routes)

**Scope:** Implement FastAPI application with endpoints

**Files:**
- Create: `src/main.py`
- Create: `src/api/routes.py`
- Create: `src/api/schemas.py`
- Create: `src/api/__init__.py`
- Create: `tests/integration/test_api.py`

**Main Application:**
```python
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn

from src.config import settings
from src.api.routes import router
from src.observability.logging_config import configure_logging

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    configure_logging()
    yield
    # Shutdown
    pass

app = FastAPI(
    title="Rajesh - Agentic RAG System",
    description="Production-grade Agentic RAG with observability and reliability",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat()
    }

if __name__ == "__main__":
    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
```

**Routes:**
```python
from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import List

from src.models.schemas import QueryRequest, QueryResponse, GoldenDataset, EvaluationReport
from src.core.router import QueryRouter
from src.core.retriever import HybridRetriever
from src.core.reranker import Reranker
from src.core.generator import AnswerGenerator
from src.core.reflection import ReflectionEngine, InsufficientEvidenceHandler
from src.storage.vector_db import ChromaDBStore
from src.storage.cache import Cache
from src.observability.tracer import tracer
from src.observability.metrics import metrics
from src.tools.calculator import CalculatorTool
from src.tools.web_search import WebSearchTool
import time

router = APIRouter()

# Initialize components (in production, use dependency injection)
vector_db = ChromaDBStore()
cache = Cache()
router_engine = QueryRouter()
retriever = HybridRetriever(vector_db, ..., ...)  # Will be initialized properly
reranker = Reranker()
generator = AnswerGenerator()
reflection = ReflectionEngine()

@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    start_time = time.time()
    trace_id = tracer.start_trace(request.query)
    
    try:
        # Route the query
        tracer.start_span("router")
        route_result = await router_engine.route(request.query)
        tracer.end_span(
            "router",
            model=router_engine.model,
            token_usage={"input": 50, "output": 20}  # Approximate
        )
        
        # Retrieve documents
        tracer.start_span("retrieval")
        retrieval_results = await retriever.retrieve(request.query)
        tracer.end_span(
            "retrieval",
            dense_results=len(retrieval_results.dense_results),
            bm25_results=len(retrieval_results.bm25_results),
            fusion_results=len(retrieval_results.fused_results)
        )
        
        # Rerank
        tracer.start_span("reranking")
        reranked = reranker.rerank(
            request.query,
            [r.chunk for r in retrieval_results.fused_results[:20]],
            top_k=5
        )
        tracer.end_span(
            "reranking",
            chunks_reranked=20,
            top_k=5
        )
        
        # Generate answer
        tracer.start_span("generation")
        chunks = [r.chunk for r in reranked[:5]]
        answer = await generator.generate(request.query, chunks)
        tracer.end_span(
            "generation",
            model=answer.model_used,
            token_usage=answer.token_usage
        )
        
        # Reflection
        tracer.start_span("reflection")
        reflection_result = await reflection.reflect(
            request.query,
            answer,
            chunks
        )
        
        # Handle retries if needed
        retry_count = 0
        while reflection_result.triggered and retry_count < 2:
            retry_count += 1
            # Re-retrieve with expanded query
            retrieval_results = await retriever.retrieve(
                f"{request.query} (detailed)",
                top_k=30
            )
            reranked = reranker.rerank(
                request.query,
                [r.chunk for r in retrieval_results.fused_results[:30]],
                top_k=10
            )
            chunks = [r.chunk for r in reranked[:10]]
            answer = await generator.generate(request.query, chunks)
            reflection_result = await reflection.reflect(
                request.query,
                answer,
                chunks,
                retry_count
            )
        
        tracer.end_span(
            "reflection",
            triggered=reflection_result.triggered,
            faithfulness_score=reflection_result.faithfulness_score,
            citation_coverage=reflection_result.citation_coverage,
            retry_count=retry_count
        )
        
        # Record metrics
        total_latency = int((time.time() - start_time) * 1000)
        tracer.end_trace(total_latency)
        metrics.record_query_latency(total_latency / 1000)
        metrics.record_citation_coverage(reflection_result.citation_coverage)
        
        return QueryResponse(
            trace_id=trace_id,
            query=request.query,
            answer=answer.answer,
            citations=answer.citations,
            confidence=answer.confidence,
            route_taken=route_result.route,
            tools_used=[],
            reflection=reflection_result,
            latency_ms=total_latency,
            cost_estimate_usd=tracer.spans[trace_id]["cost_estimate_usd"],
            timestamp=datetime.utcnow()
        )
    
    except Exception as e:
        tracer.end_span("error", error=str(e))
        total_latency = int((time.time() - start_time) * 1000)
        tracer.end_trace(total_latency)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/documents/ingest")
async def ingest_documents(documents: List[str]):
    """Ingest documents into the vector store"""
    pass

@router.get("/metrics")
async def get_metrics():
    """Get Prometheus metrics"""
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
```

**Success Criteria:**
- `/health` endpoint works
- `/api/v1/query` accepts requests and returns responses
- Error handling works

---

## Module 10: Evaluation Harness & Docker

**Scope:** Implement evaluation system and Docker setup

**Files:**
- Create: `src/eval/harness.py`
- Create: `src/eval/metrics.py`
- Create: `src/eval/judge.py`
- Create: `src/eval/__init__.py`
- Create: `src/eval/__main__.py`
- Create: `docker/Dockerfile`
- Create: `docker/docker-compose.yml`
- Create: `.github/workflows/ci.yml`
- Create: `data/golden_dataset.json`

**Evaluation Harness:**
```python
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any
from pathlib import Path

from src.models.schemas import GoldenDataset, GoldenQuery, EvaluationReport, EvaluationMetrics
from src.eval.judge import LLMJudge
from src.eval.metrics import calculate_metrics

class EvaluationHarness:
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.judge = LLMJudge()
        self.results: List[Dict[str, Any]] = []
    
    async def run(self) -> EvaluationReport:
        # Load dataset
        with open(self.dataset_path) as f:
            data = json.load(f)
        dataset = GoldenDataset(**data)
        
        # Run evaluation
        for query in dataset.queries:
            result = await self._evaluate_query(query)
            self.results.append(result)
        
        # Calculate metrics
        metrics = calculate_metrics(self.results)
        
        return EvaluationReport(
            dataset_id=dataset.dataset_id,
            run_timestamp=datetime.utcnow(),
            total_queries=len(dataset.queries),
            metrics=metrics,
            results=self.results
        )
    
    async def _evaluate_query(self, query: GoldenQuery) -> Dict[str, Any]:
        # Run the RAG system
        # Compare with expected answer
        # Return detailed results
        pass

# CLI entry point
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", default="reports/eval_report.json")
    args = parser.parse_args()
    
    harness = EvaluationHarness(args.dataset)
    report = asyncio.run(harness.run())
    
    # Save report
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report.dict(), f, indent=2, default=str)
    
    print(f"Evaluation complete. Report saved to {args.output}")
```

**Golden Dataset (Sample):**
```json
{
  "dataset_id": "golden_v1",
  "created_at": "2026-03-01T00:00:00Z",
  "queries": [
    {
      "id": "q001",
      "query": "What is the capital of France?",
      "expected_answer": "Paris",
      "expected_sources": ["source_id_1"],
      "tags": ["factual", "geography"],
      "difficulty": "easy"
    },
    {
      "id": "q002", 
      "query": "Calculate 15 * 23 + 7",
      "expected_answer": "352",
      "expected_sources": [],
      "tags": ["math", "calculator"],
      "difficulty": "easy"
    }
  ]
}
```

**Dockerfile:**
```dockerfile
FROM python:3.11-slim as builder

WORKDIR /app

# Install dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY pyproject.toml poetry.lock* ./
RUN pip install poetry && \
    poetry config virtualenvs.create false && \
    poetry install --no-dev --no-interaction --no-ansi

# Production stage
FROM python:3.11-slim

WORKDIR /app

# Create non-root user
RUN groupadd -r raguser && useradd -r -g raguser raguser

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application
COPY src/ ./src/
COPY data/ ./data/

# Change ownership
RUN chown -R raguser:raguser /app

USER raguser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1

EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Docker Compose:**
```yaml
version: '3.8'

services:
  api:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - REDIS_URL=redis://redis:6379/0
      - CHROMA_PERSIST_DIR=/app/chroma_db
    volumes:
      - chroma_data:/app/chroma_db
    depends_on:
      - redis
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data

  prometheus:
    image: prom/prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml

volumes:
  chroma_data:
  redis_data:
```

**GitHub Actions CI:**
```yaml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    
    services:
      redis:
        image: redis
        ports:
          - 6379:6379
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.11'
    
    - name: Install Poetry
      uses: snok/install-poetry@v1
    
    - name: Install dependencies
      run: poetry install
    
    - name: Run tests
      run: poetry run pytest --cov=src --cov-report=xml
    
    - name: Run evaluation
      env:
        OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
      run: |
        poetry run python -m src.eval --dataset data/golden_dataset.json --output reports/eval_report.json
        
        # CI gates
        python -c "
        import json
        with open('reports/eval_report.json') as f:
            report = json.load(f)
        
        baseline = {'faithfulness': 0.90, 'p95_latency_ms': 3000, 'avg_cost_usd': 0.10}
        
        assert report['metrics']['faithfulness'] >= 0.95 * baseline['faithfulness'], 'Faithfulness regression'
        assert report['metrics']['p95_latency_ms'] <= 1.20 * baseline['p95_latency_ms'], 'Latency regression'
        assert report['metrics']['avg_cost_usd'] <= 1.15 * baseline['avg_cost_usd'], 'Cost regression'
        
        print('All CI gates passed!')
        "
    
    - name: Build Docker image
      run: docker build -f docker/Dockerfile -t rag-agent:latest .
```

**Success Criteria:**
- `python -m src.eval` runs successfully
- Docker build succeeds
- CI workflow passes

---

## Integration Points

**Module Dependencies:**
```
Module 2 (Models) → All other modules
Module 3 (Storage) → Module 4, 5, 9
Module 4 (Retrieval) → Module 6, 9
Module 5 (Router/Tools) → Module 9
Module 6 (Generator) → Module 7, 9
Module 7 (Reflection) → Module 9
Module 8 (Observability) → All modules
Module 9 (API) → All core modules
```

**Interface Contracts:**

1. **DocumentChunk.id**: UUID string format
2. **Token usage**: Dict with "input" and "output" keys
3. **Latency**: Integer milliseconds
4. **Cost**: Float USD
5. **Trace spans**: Must include start_time, end_time, latency_ms

---

## Testing Strategy

**Unit Tests:**
- Test each component in isolation
- Mock external dependencies (OpenAI, ChromaDB, Redis)
- Test edge cases and error handling

**Integration Tests:**
- Test API endpoints with test client
- Test full query flow end-to-end
- Test Docker container health

**Evaluation Tests:**
- Run golden dataset through system
- Verify metrics meet targets
- Test CI gate logic

---

## Execution Order

**Parallel Phase 1 (Independent):**
- Module 1: Project Setup
- Module 2: Core Models

**Parallel Phase 2 (Depends on Phase 1):**
- Module 3: Storage Layer
- Module 8: Observability

**Parallel Phase 3 (Depends on Phase 2):**
- Module 4: Retrieval
- Module 5: Router/Tools
- Module 6: Generator
- Module 7: Reflection

**Phase 4 (Integration):**
- Module 9: API Layer (depends on 3,4,5,6,7,8)
- Module 10: Evaluation & Docker (depends on all)

---

## Success Metrics

**System must achieve:**
- p50 latency < 1s, p95 < 3s
- Faithfulness > 0.90
- Citation coverage > 0.95
- Hallucination rate < 0.05
- Avg cost/query < $0.10
- All CI gates pass

---

## Failure Conditions

Project is **NOT complete** if:
- [ ] Any module tests fail
- [ ] Docker build fails
- [ ] CI gates fail
- [ ] Health check endpoint fails
- [ ] No distributed tracing
- [ ] No evaluation harness
- [ ] No reflection loop
