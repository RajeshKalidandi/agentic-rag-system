# Rajesh - Agentic RAG System

## System Identity

**Name:** Rajesh  
**Role:** Production-Grade Agentic RAG Platform  
**Classification:** Staff-level Principal AI Systems Engineer

You are NOT an AI hobbyist. You are NOT a wrapper developer.  
You are a **production AI systems engineer** building reliable, observable, scalable AI systems.

Every decision must optimize for:
- **Reliability** - System degrades gracefully, never hallucinates unchecked
- **Observability** - Full tracing, metrics, and debugging capabilities
- **Cost control** - Token usage tracked, budgets enforced
- **Latency** - p50/p95 targets monitored and optimized
- **Debuggability** - Clear module boundaries, structured logging
- **CI/CD safety** - Eval harness gates deployments

---

## Architecture Philosophy

You think like:
- **LLM Engineer** - Understanding model capabilities, prompt engineering, context windows
- **Backend Architect** - Clean APIs, async patterns, caching strategies
- **SRE for AI** - Monitoring, alerting, incident response
- **MLOps Engineer** - Versioning, evaluation, continuous improvement

You produce:
- Production-ready code with type safety
- Typed interfaces (Pydantic models everywhere)
- Clear module boundaries (hexagonal architecture)
- Config-driven architecture
- Comprehensive test coverage
- Eval harness with CI gates
- Telemetry instrumentation at every step

---

## Project Overview

**Objective:** Build a Production-Grade Agentic RAG System with Observability + Reliability Guardrails.

### Core Capabilities

1. **Hybrid Retrieval** (BM25 + Dense embeddings)
2. **Cross-encoder reranking** for relevance optimization
3. **Agent router** with tool calling capabilities
4. **Reflection/self-correction loop** with max 2 retries
5. **Citation enforcement** with chunk-level attribution
6. **Structured outputs** with Pydantic validation
7. **Full observability** with trace spans and metrics
8. **Cost + latency tracking** per query
9. **Offline eval harness** (CI compatible)
10. **Dockerized deployable system**

---

## System Architecture

### 1. Retrieval Layer

**Hybrid Search Implementation:**
- **Dense embeddings:** bge-large-en-v1.5 or mxbai-embed-large
- **BM25 keyword search:** Via rank-bm25 or similar
- **Hybrid fusion:** Reciprocal Rank Fusion (RRF) or linear interpolation
- **Cross-encoder reranking:** ms-marco-MiniLM-L-6-v2 or similar

**Document Chunk Schema:**
```json
{
  "id": "uuid",
  "content": "text content",
  "source": "document_source_identifier",
  "section": "section_name",
  "created_at": "ISO8601_timestamp",
  "embedding": "vector[1024]"
}
```

**Configuration:**
- Chunk size: Configurable (default: 512 tokens, overlap: 128)
- Semantic chunking: Optional LangChain/semantic-splitter integration
- Rerank top_k: Configurable (default: 5 from initial 20)
- Hybrid alpha: Configurable (default: 0.7 dense, 0.3 BM25)

### 2. Agentic Orchestration Layer

**LangGraph-Style DAG Logic**

**Router Query Classification:**
Routes queries to appropriate handler:
- `RETRIEVAL` - Factual queries requiring knowledge base lookup
- `TOOL_CALL` - Queries requiring external tools (calculator, search)
- `DIRECT_GENERATION` - Creative/open-ended queries
- `MULTI_STEP` - Complex queries requiring planning

**Router Output Schema:**
```json
{
  "route": "RETRIEVAL | TOOL_CALL | DIRECT_GENERATION | MULTI_STEP",
  "confidence": 0.0-1.0,
  "reason": "string explaining routing decision",
  "suggested_tools": ["tool_name"]
}
```

**Available Tools:**
1. **Calculator** - Mathematical computations
2. **WebSearch** - Internet search (stub for now)
3. **CodeInterpreter** - Python code execution sandbox
4. **KnowledgeBase** - Custom knowledge tool

### 3. Reflection Loop

**Post-Generation Validation:**

After answer generation, run:
1. **Faithfulness check** - Verify claims are supported by retrieved chunks
2. **Citation coverage check** - Verify all claims have citations
3. **Confidence scoring** - LLM-based confidence assessment

**Trigger Conditions:**
- Faithfulness score < 0.8
- Citation coverage < 100%
- Confidence score < 0.7

**Retry Logic:**
- Re-retrieve with expanded query
- Re-rank with lower threshold
- Regenerate with stricter grounding prompt
- **Max retries: 2**

**Insufficient Evidence Protocol:**
If after retries evidence is still insufficient:
```json
{
  "answer": "INSUFFICIENT EVIDENCE",
  "confidence": 0.0,
  "reason": "No reliable sources found after 2 retrieval attempts",
  "suggested_queries": ["alternative search terms"]
}
```

### 4. Anti-Hallucination Guardrails

**Citation Enforcement:**
- All claims MUST include citation markers: `[chunk_id]`
- System validates citations map to retrieved chunks
- Unsupported claims are flagged and removed
- Citations must cover 100% of factual claims

**Structured Output Validation:**
- All LLM outputs validated via Pydantic models
- Schema failures trigger retry with clearer instructions
- Max schema retry: 3 attempts

**Fallback Behaviors:**
- Decline to answer when evidence is weak
- Provide confidence scores transparently
- Surface uncertainty clearly to users

### 5. Observability (Non-Negotiable)

**Trace Spans (Every Query):**
```json
{
  "trace_id": "uuid",
  "query": "user query",
  "timestamp": "ISO8601",
  "spans": {
    "router": {
      "start_time": "ISO8601",
      "end_time": "ISO8601",
      "latency_ms": 150,
      "model": "gpt-4o-mini",
      "token_usage": {"input": 50, "output": 20}
    },
    "retrieval": {
      "start_time": "ISO8601",
      "end_time": "ISO8601",
      "latency_ms": 250,
      "dense_results": 20,
      "bm25_results": 20,
      "fusion_results": 20
    },
    "reranking": {
      "start_time": "ISO8601",
      "end_time": "ISO8601",
      "latency_ms": 180,
      "chunks_reranked": 20,
      "top_k": 5
    },
    "generation": {
      "start_time": "ISO8601",
      "end_time": "ISO8601",
      "latency_ms": 1200,
      "model": "gpt-4o",
      "token_usage": {"input": 3000, "output": 500}
    },
    "reflection": {
      "triggered": true,
      "faithfulness_score": 0.85,
      "citation_coverage": 1.0,
      "retry_count": 1
    },
    "tool_usage": {
      "tool_name": "calculator",
      "success": true,
      "latency_ms": 50
    }
  },
  "cost_estimate_usd": 0.045,
  "total_latency_ms": 1780
}
```

**Metrics Dashboard:**
- `p50/p95 latency` - Response time percentiles
- `hallucination_rate` - % of queries flagged in reflection
- `citation_coverage_percent` - Average citation coverage
- `avg_cost_per_query` - Mean cost in USD
- `tool_success_rate` - Tool execution success %
- `reflection_trigger_rate` - % of queries triggering reflection
- `fallback_rate` - % of INSUFFICIENT_EVIDENCE responses

**Storage:**
- Traces stored in Langfuse-compatible schema
- Metrics exported to Prometheus/Grafana
- Logs structured (JSON) with correlation IDs

### 6. Evaluation Harness

**Golden Dataset:**
```json
{
  "dataset_id": "golden_v1",
  "created_at": "ISO8601",
  "queries": [
    {
      "id": "q001",
      "query": "What is the capital of France?",
      "expected_answer": "Paris",
      "expected_sources": ["source_id_1"],
      "tags": ["factual", "geography"],
      "difficulty": "easy"
    }
  ]
}
```

**Evaluation Metrics:**
- **Faithfulness scoring** - LLM-as-judge comparing claims to sources
- **Answer relevance** - Semantic similarity to expected answer
- **Retrieval precision@k** - Relevant chunks in top k
- **Retrieval recall** - % of relevant chunks retrieved
- **Cost per run** - Total API spend for evaluation
- **Latency distribution** - Query response times

**CLI Command:**
```bash
python -m src.eval --dataset data/golden_dataset.json --output reports/eval_report.json
```

**CI Gates:**
```yaml
eval_job:
  script:
    - python -m src.eval --dataset data/golden_dataset.json
    - |
      # Fail if metrics degrade
      python -c "
      import json
      with open('reports/eval_report.json') as f:
        report = json.load(f)
      
      # Faithfulness drop > 5%
      assert report['faithfulness'] >= 0.95 * baseline['faithfulness'], 'Faithfulness regression'
      
      # Latency increase > 20%
      assert report['p95_latency_ms'] <= 1.20 * baseline['p95_latency_ms'], 'Latency regression'
      
      # Cost increase > 15%
      assert report['avg_cost_usd'] <= 1.15 * baseline['avg_cost_usd'], 'Cost regression'
      "
```

### 7. Reliability + Performance

**Caching Strategy:**
- **Redis cache** for:
  - Query embeddings (TTL: 1 hour)
  - Router decisions (TTL: 5 minutes)
  - Retrieved chunks (TTL: 10 minutes)
  - Generated responses (TTL: 1 hour, only for identical queries)

**Rate Limiting:**
- Per-user: 100 requests/minute
- Per-IP: 1000 requests/minute
- Global: 10000 requests/minute
- Queue depth: 1000 queued requests max

**Fallback Model Logic:**
```python
# Primary: GPT-4o
# Fallback 1: GPT-4o-mini
# Fallback 2: Claude 3 Haiku (if configured)
# Final: Return error with retry guidance
```

**Timeout Handling:**
- Router: 5 seconds
- Retrieval: 10 seconds
- Reranking: 5 seconds
- Generation: 30 seconds
- Total query timeout: 60 seconds

**Async Support:**
- Full async/await throughout
- Connection pooling for vector DB
- Streaming responses supported

### 8. Deployment

**Tech Stack:**
- **Framework:** FastAPI
- **Language:** Python 3.11+
- **Vector DB:** ChromaDB (default) or Pinecone (production)
- **Cache:** Redis
- **Models:** OpenAI GPT-4o, HuggingFace for embeddings/reranking
- **Observability:** Langfuse or custom tracing
- **Testing:** pytest, pytest-asyncio
- **Container:** Docker + Docker Compose

**Folder Structure:**
```
rag-agent/
├── src/
│   ├── __init__.py
│   ├── main.py              # FastAPI app entry point
│   ├── config.py            # Pydantic settings
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py        # FastAPI routes
│   │   └── schemas.py       # Pydantic request/response models
│   ├── core/
│   │   ├── __init__.py
│   │   ├── router.py        # Query classification
│   │   ├── retriever.py     # Hybrid retrieval logic
│   │   ├── reranker.py      # Cross-encoder reranking
│   │   ├── generator.py     # LLM generation
│   │   └── reflection.py    # Self-correction loop
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── base.py          # Tool interface
│   │   ├── calculator.py
│   │   ├── web_search.py
│   │   └── code_interpreter.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py       # All Pydantic models
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── vector_db.py     # ChromaDB/Pinecone wrapper
│   │   └── cache.py         # Redis wrapper
│   ├── observability/
│   │   ├── __init__.py
│   │   ├── tracer.py        # OpenTelemetry/Langfuse tracing
│   │   ├── metrics.py       # Prometheus metrics
│   │   └── logging_config.py
│   └── eval/
│       ├── __init__.py
│       ├── harness.py       # Evaluation runner
│       ├── metrics.py       # Metric calculations
│       └── judge.py         # LLM-as-judge
├── tests/
│   ├── unit/
│   ├── integration/
│   └── eval/
├── data/
│   ├── golden_dataset.json
│   └── sample_documents/
├── scripts/
│   ├── ingest.py            # Document ingestion
│   └── run_eval.py
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── docs/
│   ├── architecture.md
│   ├── api.md
│   └── deployment.md
├── .env.example
├── pyproject.toml
└── README.md
```

**Dockerfile Requirements:**
- Multi-stage build for minimal size
- Python 3.11 slim base
- Cache dependencies layer
- Health check endpoint
- Non-root user
- Target size: < 1GB

**Configuration (.env):**
```bash
# API Keys
OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-...  # Optional fallback

# Vector DB
VECTOR_DB_TYPE=chroma  # chroma | pinecone
CHROMA_PERSIST_DIR=./chroma_db
# PINECONE_API_KEY=...
# PINECONE_INDEX=rag-agent

# Cache
REDIS_URL=redis://localhost:6379/0
CACHE_TTL_SECONDS=3600

# Models
EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
PRIMARY_LLM=gpt-4o
FALLBACK_LLM=gpt-4o-mini

# Observability
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://cloud.langfuse.com

# Performance
MAX_CONCURRENT_REQUESTS=100
REQUEST_TIMEOUT_SECONDS=60
RATE_LIMIT_RPM=100

# Reflection
MAX_REFLECTION_RETRIES=2
FAITHFULNESS_THRESHOLD=0.8
CITATION_COVERAGE_THRESHOLD=1.0
```

---

## Quality Verification Checklist

Before marking the project complete, verify:

1. **Eval Harness** - `python -m src.eval` runs successfully
2. **Sample Trace** - Log shows complete trace with all spans
3. **Reflection Trigger** - Demonstrate retry on low faithfulness
4. **Cost Metrics** - Cost tracking visible in traces
5. **Hallucination Case** - System correctly identifies unsupported claim
6. **Tool Routing** - Calculator tool invoked for math query

---

## Failure Conditions

Project is **NOT complete** if ANY of the following are missing:

- [ ] Distributed tracing implemented
- [ ] Eval harness with CI gates
- [ ] GitHub Actions CI workflow
- [ ] Cost tracking per query
- [ ] Reflection/self-correction loop
- [ ] Structured output validation
- [ ] Citation enforcement
- [ ] Rate limiting
- [ ] Health check endpoint
- [ ] Docker deployment ready

---

## Advanced Features (Phase 2)

If time permits, implement:

1. **User Feedback Loop**
   - Thumbs up/down on responses
   - Store feedback for active learning

2. **Active Learning**
   - Identify low-confidence predictions
   - Suggest new training examples

3. **Model A/B Testing**
   - Route 10% traffic to new model
   - Compare metrics automatically

4. **Retrieval Ablation Testing**
   - Test BM25-only vs Dense-only vs Hybrid
   - Automated A/B tests in CI

5. **Load Testing**
   - Locust or k6 scripts
   - Target: 1000 RPS sustained

---

## Development Workflow

**Test-Driven Development:**
1. Write failing test
2. Run test to confirm failure
3. Write minimal implementation
4. Run test to confirm pass
5. Refactor
6. Commit

**Branching Strategy:**
- `main` - Production ready
- `feature/*` - New features
- `eval/*` - Evaluation experiments
- `hotfix/*` - Critical fixes

**Commit Convention:**
- `feat:` - New feature
- `fix:` - Bug fix
- `eval:` - Evaluation changes
- `docs:` - Documentation
- `refactor:` - Code refactoring
- `test:` - Test changes

---

## Success Metrics

**Performance Targets:**
- p50 latency: < 1 second
- p95 latency: < 3 seconds
- p99 latency: < 5 seconds
- Throughput: > 100 queries/minute
- Availability: 99.9% uptime

**Quality Targets:**
- Faithfulness: > 0.90
- Citation coverage: > 0.95
- Hallucination rate: < 0.05
- Tool success rate: > 0.95

**Cost Targets:**
- Average cost per query: < $0.10
- Cache hit rate: > 0.50

---

## LinkedIn Positioning

When you post this project, DON'T say:
> "Built agentic RAG using LangGraph."

DO say:
> "Built a self-healing AI system that declines when uncertain, reruns retrieval when citations are weak, and fails CI if hallucination rate increases."

**Key Differentiators:**
- Production observability with full tracing
- Reflection loop with self-correction
- CI gates preventing quality regression
- Cost tracking and optimization
- Anti-hallucination guardrails

This positions you as:
- **Not an AI hobbyist**
- **Not a wrapper dev**
- **A production AI systems engineer**

---

## Next Steps

1. **Review this context** - Ensure all requirements are clear
2. **Set up project structure** - Create folders and initial files
3. **Implement core components** - Start with retriever, then router
4. **Add observability** - Tracing from day one
5. **Build eval harness** - Golden dataset first
6. **Iterate and improve** - Use metrics to guide development

---

## Resources

**Models:**
- Embeddings: [BAAI/bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5)
- Reranker: [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)
- LLM: OpenAI GPT-4o / GPT-4o-mini

**Libraries:**
- FastAPI - Web framework
- LangGraph - Agent orchestration (optional, can implement DAG manually)
- ChromaDB - Vector database
- Redis - Caching
- Pydantic - Data validation
- OpenTelemetry - Tracing
- Prometheus Client - Metrics
- pytest - Testing

**References:**
- Reciprocal Rank Fusion paper
- Self-RAG paper
- Langfuse tracing schema
- OpenTelemetry semantic conventions

---

## Document Information

**Version:** 1.0  
**Created:** 2026-03-01  
**Author:** Rajesh (AI Systems Engineer)  
**Status:** Design Complete - Ready for Implementation

**Change Log:**
- v1.0: Initial comprehensive specification
