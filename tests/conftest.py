"""Shared pytest fixtures and configuration."""

import os

import pytest

# Set test environment variables before importing app modules
os.environ.setdefault("MOONSHOT_API_KEY", "test-api-key")
os.environ.setdefault("VECTOR_DB_TYPE", "chroma")
os.environ.setdefault("CHROMA_PERSIST_DIR", "./test_chroma_db")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/1")  # Use different DB for tests
os.environ.setdefault("CACHE_TTL_SECONDS", "3600")
os.environ.setdefault("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
os.environ.setdefault("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
os.environ.setdefault("PRIMARY_LLM", "gpt-4o")
os.environ.setdefault("FALLBACK_LLM", "gpt-4o-mini")
os.environ.setdefault("MAX_REFLECTION_RETRIES", "2")
os.environ.setdefault("FAITHFULNESS_THRESHOLD", "0.8")
os.environ.setdefault("CITATION_COVERAGE_THRESHOLD", "1.0")
os.environ.setdefault("CHUNK_SIZE", "512")
os.environ.setdefault("CHUNK_OVERLAP", "128")
os.environ.setdefault("RERANK_TOP_K", "5")
os.environ.setdefault("HYBRID_ALPHA", "0.7")
os.environ.setdefault("MAX_CONCURRENT_REQUESTS", "100")
os.environ.setdefault("REQUEST_TIMEOUT_SECONDS", "60")
os.environ.setdefault("RATE_LIMIT_RPM", "100")


@pytest.fixture(autouse=True)
def reset_state():
    """Reset any shared state between tests."""
    yield
