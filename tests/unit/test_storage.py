"""Unit tests for storage layer."""

from datetime import datetime
from typing import List
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest

from src.models.schemas import DocumentChunk
from src.storage.cache import Cache, NullCache
from src.storage.vector_db import ChromaDBStore, InMemoryVectorStore, VectorDBInterface


class TestChromaDBStore:
    """Tests for ChromaDBStore."""

    @pytest.fixture
    def mock_chroma_client(self):
        """Mock ChromaDB client."""
        with patch("src.storage.vector_db.chromadb.PersistentClient") as mock_client_class:
            mock_client = Mock()
            mock_collection = Mock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client
            yield mock_client, mock_collection

    @pytest.fixture
    def sample_chunks(self) -> List[DocumentChunk]:
        """Create sample document chunks for testing."""
        return [
            DocumentChunk(
                id="chunk-1",
                content="This is the first test chunk",
                source="doc1.txt",
                section="Section 1",
                embedding=[0.1, 0.2, 0.3, 0.4],
                metadata={"author": "test"},
            ),
            DocumentChunk(
                id="chunk-2",
                content="This is the second test chunk",
                source="doc1.txt",
                section="Section 2",
                embedding=[0.5, 0.6, 0.7, 0.8],
                metadata={"author": "test"},
            ),
        ]

    @pytest.mark.asyncio
    async def test_add_chunks_success(self, mock_chroma_client, sample_chunks):
        """Test successfully adding chunks to ChromaDB."""
        mock_client, mock_collection = mock_chroma_client
        store = ChromaDBStore(persist_dir="./test_db")

        await store.add_chunks(sample_chunks)

        # Verify collection.add was called with correct arguments
        mock_collection.add.assert_called_once()
        call_args = mock_collection.add.call_args[1]

        assert call_args["ids"] == ["chunk-1", "chunk-2"]
        assert call_args["documents"] == [
            "This is the first test chunk",
            "This is the second test chunk",
        ]
        assert call_args["embeddings"] == [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]
        assert len(call_args["metadatas"]) == 2
        assert call_args["metadatas"][0]["source"] == "doc1.txt"

    @pytest.mark.asyncio
    async def test_add_chunks_missing_embedding(self, mock_chroma_client):
        """Test adding chunk without embedding raises error."""
        mock_client, mock_collection = mock_chroma_client
        store = ChromaDBStore(persist_dir="./test_db")

        chunk_without_embedding = DocumentChunk(
            id="chunk-3", content="No embedding here", source="doc3.txt", embedding=None
        )

        with pytest.raises(ValueError, match="missing embedding"):
            await store.add_chunks([chunk_without_embedding])

    @pytest.mark.asyncio
    async def test_add_empty_chunks(self, mock_chroma_client):
        """Test adding empty list of chunks."""
        mock_client, mock_collection = mock_chroma_client
        store = ChromaDBStore(persist_dir="./test_db")

        await store.add_chunks([])

        # Should not call collection.add
        mock_collection.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_success(self, mock_chroma_client):
        """Test successful search."""
        mock_client, mock_collection = mock_chroma_client

        # Setup mock return value
        mock_collection.query.return_value = {
            "ids": [["chunk-1", "chunk-2"]],
            "documents": [["Content 1", "Content 2"]],
            "metadatas": [
                [
                    {"source": "doc1.txt", "section": "Sec1"},
                    {"source": "doc2.txt", "section": "Sec2"},
                ]
            ],
            "distances": [[0.1, 0.2]],
        }

        store = ChromaDBStore(persist_dir="./test_db")
        query_embedding = [0.1, 0.2, 0.3]

        results = await store.search(query_embedding, top_k=2)

        assert len(results) == 2
        assert results[0][0].id == "chunk-1"
        assert results[0][1] == 0.9  # 1 - distance
        assert results[1][0].id == "chunk-2"
        assert results[1][1] == 0.8

        mock_collection.query.assert_called_once_with(
            query_embeddings=[query_embedding],
            n_results=2,
            include=["metadatas", "documents", "distances"],
        )

    @pytest.mark.asyncio
    async def test_search_empty_results(self, mock_chroma_client):
        """Test search with empty results."""
        mock_client, mock_collection = mock_chroma_client

        mock_collection.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

        store = ChromaDBStore(persist_dir="./test_db")
        results = await store.search([0.1, 0.2], top_k=5)

        assert len(results) == 0

    @pytest.mark.asyncio
    async def test_delete_by_source(self, mock_chroma_client):
        """Test deleting chunks by source."""
        mock_client, mock_collection = mock_chroma_client

        mock_collection.get.return_value = {"ids": ["chunk-1", "chunk-2"]}

        store = ChromaDBStore(persist_dir="./test_db")
        await store.delete_by_source("doc1.txt")

        mock_collection.get.assert_called_once_with(where={"source": "doc1.txt"})
        mock_collection.delete.assert_called_once_with(ids=["chunk-1", "chunk-2"])

    @pytest.mark.asyncio
    async def test_delete_by_source_no_matches(self, mock_chroma_client):
        """Test deleting chunks by source when no matches exist."""
        mock_client, mock_collection = mock_chroma_client

        mock_collection.get.return_value = {"ids": []}

        store = ChromaDBStore(persist_dir="./test_db")
        await store.delete_by_source("nonexistent.txt")

        mock_collection.delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_all_chunks(self, mock_chroma_client):
        """Test getting all chunks."""
        mock_client, mock_collection = mock_chroma_client

        mock_collection.get.return_value = {
            "ids": ["chunk-1", "chunk-2"],
            "documents": ["Content 1", "Content 2"],
            "metadatas": [
                {"source": "doc1.txt", "section": "Sec1"},
                {"source": "doc2.txt", "section": "Sec2"},
            ],
        }

        store = ChromaDBStore(persist_dir="./test_db")
        chunks = await store.get_all_chunks()

        assert len(chunks) == 2
        assert chunks[0].id == "chunk-1"
        assert chunks[1].id == "chunk-2"


class TestInMemoryVectorStore:
    """Tests for InMemoryVectorStore."""

    @pytest.fixture
    def sample_chunks(self) -> List[DocumentChunk]:
        """Create sample chunks."""
        return [
            DocumentChunk(
                id="chunk-1",
                content="Test content 1",
                source="doc1.txt",
                embedding=[1.0, 0.0, 0.0],
            ),
            DocumentChunk(
                id="chunk-2",
                content="Test content 2",
                source="doc1.txt",
                embedding=[0.0, 1.0, 0.0],
            ),
            DocumentChunk(
                id="chunk-3",
                content="Test content 3",
                source="doc2.txt",
                embedding=[0.0, 0.0, 1.0],
            ),
        ]

    @pytest.mark.asyncio
    async def test_add_and_search(self, sample_chunks):
        """Test adding chunks and searching."""
        store = InMemoryVectorStore()

        await store.add_chunks(sample_chunks)

        # Search for similar to chunk-1
        results = await store.search([1.0, 0.1, 0.1], top_k=2)

        assert len(results) == 2
        assert results[0][0].id == "chunk-1"  # Most similar
        assert results[0][1] > 0.9  # High similarity

    @pytest.mark.asyncio
    async def test_search_empty_store(self):
        """Test searching empty store."""
        store = InMemoryVectorStore()
        results = await store.search([1.0, 0.0, 0.0], top_k=5)
        assert len(results) == 0

    @pytest.mark.asyncio
    async def test_delete_by_source(self, sample_chunks):
        """Test deleting by source."""
        store = InMemoryVectorStore()
        await store.add_chunks(sample_chunks)

        await store.delete_by_source("doc1.txt")

        remaining = await store.get_all_chunks()
        assert len(remaining) == 1
        assert remaining[0].id == "chunk-3"

    @pytest.mark.asyncio
    async def test_get_all_chunks(self, sample_chunks):
        """Test getting all chunks."""
        store = InMemoryVectorStore()
        await store.add_chunks(sample_chunks)

        chunks = await store.get_all_chunks()
        assert len(chunks) == 3


class TestCache:
    """Tests for Redis Cache."""

    @pytest.fixture
    def mock_redis(self):
        """Mock Redis client."""
        with patch("src.storage.cache.redis.from_url") as mock_from_url:
            mock_client = AsyncMock()
            mock_from_url.return_value = mock_client
            yield mock_client

    @pytest.fixture
    def cache(self, mock_redis):
        """Create cache with mocked Redis."""
        return Cache(redis_url="redis://localhost:6379/0")

    @pytest.mark.asyncio
    async def test_get_embedding_cache_hit(self, mock_redis, cache):
        """Test cache hit for embedding."""
        embedding = [0.1, 0.2, 0.3]
        mock_redis.get.return_value = "[0.1, 0.2, 0.3]"

        result = await cache.get_embedding("test text")

        assert result == embedding
        mock_redis.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_embedding_cache_miss(self, mock_redis, cache):
        """Test cache miss for embedding."""
        mock_redis.get.return_value = None

        result = await cache.get_embedding("test text")

        assert result is None

    @pytest.mark.asyncio
    async def test_set_embedding(self, mock_redis, cache):
        """Test setting embedding in cache."""
        embedding = [0.1, 0.2, 0.3]

        await cache.set_embedding("test text", embedding, ttl=3600)

        mock_redis.setex.assert_called_once()
        call_args = mock_redis.setex.call_args
        assert call_args[0][1] == 3600  # TTL
        assert call_args[0][2] == "[0.1, 0.2, 0.3]"

    @pytest.mark.asyncio
    async def test_get_router_decision_cache_hit(self, mock_redis, cache):
        """Test cache hit for router decision."""
        decision = {"route": "RETRIEVAL", "confidence": 0.95}
        mock_redis.get.return_value = '{"route": "RETRIEVAL", "confidence": 0.95}'

        result = await cache.get_router_decision("test query")

        assert result == decision

    @pytest.mark.asyncio
    async def test_set_router_decision(self, mock_redis, cache):
        """Test setting router decision."""
        decision = {"route": "RETRIEVAL", "confidence": 0.95}

        await cache.set_router_decision("test query", decision, ttl=300)

        mock_redis.setex.assert_called_once()
        call_args = mock_redis.setex.call_args
        assert call_args[0][1] == 300  # TTL

    @pytest.mark.asyncio
    async def test_get_retrieved_chunks_cache_hit(self, mock_redis, cache):
        """Test cache hit for retrieved chunks."""
        chunks_data = [
            {
                "id": "chunk-1",
                "content": "Test content",
                "source": "doc.txt",
                "section": None,
                "created_at": datetime.utcnow().isoformat(),
                "embedding": None,
                "metadata": {},
            }
        ]
        import json

        mock_redis.get.return_value = json.dumps(chunks_data)

        result = await cache.get_retrieved_chunks("test query")

        assert len(result) == 1
        assert result[0].id == "chunk-1"

    @pytest.mark.asyncio
    async def test_set_retrieved_chunks(self, mock_redis, cache):
        """Test setting retrieved chunks."""
        chunks = [DocumentChunk(id="chunk-1", content="Test content", source="doc.txt")]

        await cache.set_retrieved_chunks("test query", chunks, ttl=600)

        mock_redis.setex.assert_called_once()
        call_args = mock_redis.setex.call_args
        assert call_args[0][1] == 600  # TTL

    @pytest.mark.asyncio
    async def test_invalidate_by_prefix(self, mock_redis, cache):
        """Test invalidating by prefix."""

        # Mock scan_iter to return some keys
        async def mock_scan_iter(match):
            keys = ["rag:emb:hash1", "rag:emb:hash2"]
            for key in keys:
                yield key

        mock_redis.scan_iter = mock_scan_iter
        mock_redis.delete = AsyncMock(return_value=2)

        deleted = await cache.invalidate_by_prefix("emb")

        assert deleted == 2
        mock_redis.delete.assert_called_once_with("rag:emb:hash1", "rag:emb:hash2")

    @pytest.mark.asyncio
    async def test_ping_success(self, mock_redis, cache):
        """Test successful ping."""
        mock_redis.ping.return_value = True

        result = await cache.ping()

        assert result is True

    @pytest.mark.asyncio
    async def test_ping_failure(self, mock_redis, cache):
        """Test failed ping."""
        mock_redis.ping.side_effect = Exception("Connection refused")

        result = await cache.ping()

        assert result is False

    @pytest.mark.asyncio
    async def test_close(self, mock_redis, cache):
        """Test closing connection."""
        await cache.close()
        mock_redis.close.assert_called_once()


class TestNullCache:
    """Tests for NullCache."""

    @pytest.fixture
    def null_cache(self):
        """Create NullCache instance."""
        return NullCache()

    @pytest.mark.asyncio
    async def test_get_embedding_returns_none(self, null_cache):
        """Test NullCache always returns None for embedding."""
        result = await null_cache.get_embedding("any text")
        assert result is None

    @pytest.mark.asyncio
    async def test_set_embedding_does_nothing(self, null_cache):
        """Test NullCache set_embedding does nothing."""
        await null_cache.set_embedding("text", [0.1, 0.2])
        # Should not raise or do anything

    @pytest.mark.asyncio
    async def test_get_router_decision_returns_none(self, null_cache):
        """Test NullCache always returns None for router decision."""
        result = await null_cache.get_router_decision("any query")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_retrieved_chunks_returns_none(self, null_cache):
        """Test NullCache always returns None for chunks."""
        result = await null_cache.get_retrieved_chunks("any query")
        assert result is None

    @pytest.mark.asyncio
    async def test_ping_returns_false(self, null_cache):
        """Test NullCache ping returns False."""
        result = await null_cache.ping()
        assert result is False


class TestCacheKeyGeneration:
    """Tests for cache key generation."""

    @pytest.fixture
    def mock_redis(self):
        """Mock Redis client."""
        with patch("src.storage.cache.redis.from_url") as mock_from_url:
            mock_client = AsyncMock()
            mock_from_url.return_value = mock_client
            yield mock_client

    @pytest.fixture
    def cache(self, mock_redis):
        """Create cache with mocked Redis."""
        return Cache(redis_url="redis://localhost:6379/0")

    def test_key_generation_consistency(self, cache):
        """Test that same input generates same key."""
        key1 = cache._make_key("emb", "test text")
        key2 = cache._make_key("emb", "test text")

        assert key1 == key2
        assert key1.startswith("rag:emb:")

    def test_key_generation_different_prefixes(self, cache):
        """Test different prefixes generate different keys."""
        key_emb = cache._make_key("emb", "same text")
        key_router = cache._make_key("router", "same text")

        assert key_emb != key_router
        assert "emb" in key_emb
        assert "router" in key_router

    def test_key_generation_different_texts(self, cache):
        """Test different texts generate different keys."""
        key1 = cache._make_key("emb", "text one")
        key2 = cache._make_key("emb", "text two")

        assert key1 != key2


class TestVectorDBInterface:
    """Tests for VectorDBInterface abstract base class."""

    def test_interface_cannot_be_instantiated(self):
        """Test that VectorDBInterface cannot be instantiated directly."""
        with pytest.raises(TypeError):
            VectorDBInterface()

    def test_interface_requires_implementation(self):
        """Test that subclasses must implement abstract methods."""

        class IncompleteImpl(VectorDBInterface):
            pass

        with pytest.raises(TypeError):
            IncompleteImpl()
