# Rajesh - Agentic RAG System

A production-grade Agentic RAG (Retrieval-Augmented Generation) system with hybrid retrieval, agent routing, reflection loops, and full observability.

## Features

- **Hybrid Retrieval**: Combines dense embeddings (BGE) with BM25 keyword search using Reciprocal Rank Fusion
- **Cross-Encoder Reranking**: Improves retrieval relevance with ms-marco-MiniLM reranking
- **Agent Router**: Classifies queries into RETRIEVAL, TOOL_CALL, DIRECT_GENERATION, or MULTI_STEP
- **Reflection Loop**: Self-correction with faithfulness checking and up to 2 retries
- **Citation Enforcement**: All claims must include citations with chunk-level attribution
- **Full Observability**: Distributed tracing, Prometheus metrics, and structured logging
- **Cost & Latency Tracking**: Per-query cost estimation and latency monitoring
- **Evaluation Harness**: CI-compatible evaluation with golden dataset and quality gates

## Architecture

```
┌─────────────┐     ┌──────────┐     ┌─────────────┐     ┌──────────┐
│   Query     │────▶│  Router  │────▶│  Retrieval  │────▶│ Reranker │
└─────────────┘     └──────────┘     └─────────────┘     └──────────┘
                                                              │
                                                              ▼
┌─────────────┐     ┌──────────┐     ┌─────────────┐     ┌──────────┐
│   Response  │◀────│  Tracer  │◀────│  Reflection │◀────│ Generator│
└─────────────┘     └──────────┘     └─────────────┘     └──────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- Poetry
- Redis (optional, for caching)
- OpenAI API key

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd rag-agent

# Install dependencies
poetry install

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys
```

### Running the API

```bash
# Start the FastAPI server
poetry run uvicorn src.main:app --reload

# Or with Docker
docker-compose up
```

### Running Tests

```bash
# Run all tests
poetry run pytest

# Run with coverage
poetry run pytest --cov=src

# Run specific test file
poetry run pytest tests/unit/test_schemas.py -v
```

### Running Evaluation

```bash
# Run evaluation harness
poetry run python -m src.eval --dataset data/golden_dataset.json --output reports/eval_report.json

# Run with verbose output
poetry run python -m src.eval --dataset data/golden_dataset.json -v
```

## API Endpoints

- `GET /health` - Health check
- `GET /` - API info
- `POST /api/v1/query` - Main query endpoint
- `GET /api/v1/metrics` - Prometheus metrics

### Example Query

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the capital of France?"}'
```

## Configuration

See `.env.example` for all available configuration options:

- `OPENAI_API_KEY` - OpenAI API key
- `REDIS_URL` - Redis connection URL
- `EMBEDDING_MODEL` - Embedding model name
- `RERANKER_MODEL` - Reranker model name
- `PRIMARY_LLM` - Primary LLM model
- `FALLBACK_LLM` - Fallback LLM model
- `MAX_REFLECTION_RETRIES` - Maximum reflection retries
- `FAITHFULNESS_THRESHOLD` - Faithfulness threshold
- `CHUNK_SIZE` - Document chunk size
- `RERANK_TOP_K` - Number of chunks to rerank

## Project Structure

```
rag-agent/
├── src/
│   ├── main.py              # FastAPI entry point
│   ├── config.py            # Pydantic settings
│   ├── api/                 # API routes and schemas
│   ├── core/                # Core RAG components
│   ├── models/              # Pydantic models
│   ├── storage/             # Vector DB and cache
│   ├── observability/       # Tracing and metrics
│   ├── tools/               # Tool implementations
│   └── eval/                # Evaluation harness
├── tests/
│   ├── unit/                # Unit tests
│   └── integration/         # Integration tests
├── data/                    # Golden dataset
├── docker/                  # Docker configuration
└── docs/                    # Documentation
```

## CI/CD

The project includes GitHub Actions workflows for:

- **Testing**: Run pytest with coverage
- **Evaluation**: Run golden dataset evaluation with CI gates
- **Docker Build**: Build and test Docker image

CI gates ensure:
- Faithfulness doesn't drop > 5%
- Latency doesn't increase > 20%
- Cost doesn't increase > 15%
- Hallucination rate stays < 5%

## License

MIT
