from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # API Keys
    moonshot_api_key: str = Field(
        default="test-api-key", description="Moonshot API key for Kimi models"
    )
    moonshot_base_url: str = Field(
        "https://api.kimi.com/coding/", description="Kimi Code API base URL"
    )
    openai_api_key: Optional[str] = Field(None, description="Optional OpenAI API key for fallback")
    anthropic_api_key: Optional[str] = Field(
        None, description="Optional Anthropic API key for fallback"
    )

    # Vector DB
    vector_db_type: str = Field("chroma", description="Vector DB type: chroma | pinecone")
    chroma_persist_dir: str = Field("./chroma_db", description="ChromaDB persistence directory")
    pinecone_api_key: Optional[str] = Field(
        None, description="Pinecone API key (if using Pinecone)"
    )
    pinecone_index: Optional[str] = Field(None, description="Pinecone index name")

    # Cache
    redis_url: str = Field("redis://localhost:6379/0", description="Redis connection URL")
    cache_ttl_seconds: int = Field(3600, description="Cache TTL in seconds")

    # Models
    embedding_model: str = Field("BAAI/bge-large-en-v1.5", description="Embedding model name")
    reranker_model: str = Field(
        "cross-encoder/ms-marco-MiniLM-L-6-v2", description="Reranker model name"
    )
    primary_llm: str = Field("kimi-k2-5", description="Primary LLM model (Kimi)")
    fallback_llm: str = Field("kimi-k2-5", description="Fallback LLM model (Kimi)")

    # Observability
    langfuse_public_key: Optional[str] = Field(None, description="Langfuse public key")
    langfuse_secret_key: Optional[str] = Field(None, description="Langfuse secret key")
    langfuse_host: str = Field("https://cloud.langfuse.com", description="Langfuse host URL")

    # Performance
    max_concurrent_requests: int = Field(100, description="Maximum concurrent requests")
    request_timeout_seconds: int = Field(60, description="Request timeout in seconds")
    rate_limit_rpm: int = Field(100, description="Rate limit per minute")

    # Reflection
    max_reflection_retries: int = Field(2, description="Maximum reflection retries")
    faithfulness_threshold: float = Field(0.8, description="Faithfulness threshold")
    citation_coverage_threshold: float = Field(1.0, description="Citation coverage threshold")

    # Retrieval
    chunk_size: int = Field(512, description="Document chunk size")
    chunk_overlap: int = Field(128, description="Chunk overlap size")
    rerank_top_k: int = Field(5, description="Number of chunks to rerank")
    hybrid_alpha: float = Field(0.7, description="Hybrid fusion alpha (0=BM25 only, 1=Dense only)")

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
