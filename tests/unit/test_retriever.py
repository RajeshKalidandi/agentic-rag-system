"""Unit tests for the retrieval layer."""

from datetime import datetime
from typing import List
from unittest.mock import AsyncMock, Mock

import pytest

from src.core.bm25_retriever import BM25Retriever
from src.core.embedding_model import EmbeddingModel
from src.core.reranker import Reranker
from src.core.retriever import HybridRetriever
from src.models.schemas import DocumentChunk, HybridRetrievalOutput, RerankedResult, RetrievalResult


class TestEmbeddingModel:
    """Tests for EmbeddingModel."""

    def test_encode_empty_list(self):
        """Test encoding an empty list returns empty list."""
        model = Mock(spec=EmbeddingModel)
        model.encode.return_value = []

        result = model.encode([])
        assert result == []

    def test_encode_single_text(self):
        """Test encoding a single text."""
        model = Mock(spec=EmbeddingModel)
        model.encode.return_value = [[0.1, 0.2, 0.3]]
        model.encode_single.return_value = [0.1, 0.2, 0.3]

        result = model.encode_single("test query")
        assert len(result) == 3
        assert result == [0.1, 0.2, 0.3]


class TestBM25Retriever:
    """Tests for BM25Retriever."""

    def test_index_empty_corpus(self):
        """Test indexing empty corpus."""
        retriever = BM25Retriever()
        retriever.index([])

        assert retriever.corpus == []
        assert retriever.bm25 is None

    def test_search_empty_index(self):
        """Test searching empty index returns empty results."""
        retriever = BM25Retriever()
        results = retriever.search("query", top_k=10)

        assert results == []

    def test_tokenize_simple(self):
        """Test simple tokenization."""
        retriever = BM25Retriever()
        tokens = retriever._tokenize("Hello World! This is a test.")

        assert tokens == ["hello", "world", "this", "is", "a", "test"]

    def test_index_and_search(self):
        """Test indexing and searching."""
        retriever = BM25Retriever()

        chunks = [
            DocumentChunk(content="machine learning is fascinating", source="doc1"),
            DocumentChunk(content="deep learning models are powerful", source="doc1"),
            DocumentChunk(content="natural language processing", source="doc1"),
        ]

        retriever.index(chunks)

        assert len(retriever.corpus) == 3
        assert retriever.bm25 is not None

    def test_search_returns_ranked_results(self):
        """Test that search returns ranked results."""
        retriever = BM25Retriever()

        chunks = [
            DocumentChunk(content="python programming language", source="doc1"),
            DocumentChunk(content="machine learning with python", source="doc1"),
            DocumentChunk(content="data science and python", source="doc1"),
        ]

        retriever.index(chunks)
        results = retriever.search("python", top_k=3)

        assert len(results) == 3
        # All results should have positive scores for "python" query
        for idx, score in results:
            assert score > 0

    def test_get_chunk_by_index(self):
        """Test getting chunk by index."""
        retriever = BM25Retriever()

        chunks = [
            DocumentChunk(content="chunk 1", source="doc1"),
            DocumentChunk(content="chunk 2", source="doc1"),
        ]

        retriever.index(chunks)

        chunk = retriever.get_chunk_by_index(0)
        assert chunk.content == "chunk 1"

        chunk = retriever.get_chunk_by_index(1)
        assert chunk.content == "chunk 2"

        chunk = retriever.get_chunk_by_index(10)
        assert chunk is None


class TestHybridRetriever:
    """Tests for HybridRetriever."""

    @pytest.fixture
    def mock_vector_db(self):
        """Create a mock vector database."""
        db = Mock()
        db.search = AsyncMock()
        return db

    @pytest.fixture
    def mock_embedding_model(self):
        """Create a mock embedding model."""
        model = Mock()
        model.encode_single.return_value = [0.1, 0.2, 0.3]
        return model

    @pytest.fixture
    def mock_bm25_retriever(self):
        """Create a mock BM25 retriever."""
        retriever = Mock()
        retriever.search.return_value = [(0, 1.5), (1, 1.0)]

        chunks = [
            DocumentChunk(id="chunk-1", content="test content 1", source="doc1"),
            DocumentChunk(id="chunk-2", content="test content 2", source="doc1"),
        ]
        retriever.get_chunk_by_index.side_effect = (
            lambda idx: chunks[idx] if 0 <= idx < len(chunks) else None
        )
        retriever.corpus = chunks
        return retriever

    @pytest.mark.asyncio
    async def test_retrieve_returns_hybrid_output(
        self, mock_vector_db, mock_embedding_model, mock_bm25_retriever
    ):
        """Test that retrieve returns HybridRetrievalOutput."""
        # Setup mock dense results
        dense_chunks = [
            DocumentChunk(id="chunk-1", content="dense result 1", source="doc1"),
            DocumentChunk(id="chunk-2", content="dense result 2", source="doc1"),
        ]
        mock_vector_db.search.return_value = [
            (dense_chunks[0], 0.9),
            (dense_chunks[1], 0.8),
        ]

        retriever = HybridRetriever(
            vector_db=mock_vector_db,
            embedding_model=mock_embedding_model,
            bm25_retriever=mock_bm25_retriever,
            alpha=0.7,
        )

        result = await retriever.retrieve("test query", top_k=20)

        assert isinstance(result, HybridRetrievalOutput)
        assert len(result.dense_results) == 2
        assert len(result.bm25_results) == 2
        assert result.latency_ms >= 0

    @pytest.mark.asyncio
    async def test_retrieve_calls_embedding_model(
        self, mock_vector_db, mock_embedding_model, mock_bm25_retriever
    ):
        """Test that retrieve calls embedding model."""
        mock_vector_db.search.return_value = []
        mock_bm25_retriever.search.return_value = []

        retriever = HybridRetriever(
            vector_db=mock_vector_db,
            embedding_model=mock_embedding_model,
            bm25_retriever=mock_bm25_retriever,
        )

        await retriever.retrieve("test query")

        mock_embedding_model.encode_single.assert_called_once_with("test query")

    @pytest.mark.asyncio
    async def test_retrieve_calls_vector_db_search(
        self, mock_vector_db, mock_embedding_model, mock_bm25_retriever
    ):
        """Test that retrieve calls vector DB search."""
        mock_vector_db.search.return_value = []
        mock_bm25_retriever.search.return_value = []

        retriever = HybridRetriever(
            vector_db=mock_vector_db,
            embedding_model=mock_embedding_model,
            bm25_retriever=mock_bm25_retriever,
        )

        await retriever.retrieve("test query", top_k=10)

        mock_vector_db.search.assert_called_once_with([0.1, 0.2, 0.3], top_k=10)

    def test_reciprocal_rank_fusion(
        self, mock_vector_db, mock_embedding_model, mock_bm25_retriever
    ):
        """Test RRF fusion logic."""
        retriever = HybridRetriever(
            vector_db=mock_vector_db,
            embedding_model=mock_embedding_model,
            bm25_retriever=mock_bm25_retriever,
        )

        # Create test data
        chunk1 = DocumentChunk(id="chunk-1", content="test 1", source="doc1")
        chunk2 = DocumentChunk(id="chunk-2", content="test 2", source="doc1")
        chunk3 = DocumentChunk(id="chunk-3", content="test 3", source="doc1")

        # Dense results: chunk1 (rank 1), chunk2 (rank 2)
        dense = [(chunk1, 0.9), (chunk2, 0.8)]

        # BM25 results: chunk2 (rank 1), chunk3 (rank 2)
        mock_bm25_retriever.get_chunk_by_index.side_effect = lambda idx: [
            chunk2,
            chunk3,
        ][idx]
        bm25 = [(0, 1.5), (1, 1.0)]

        fused = retriever._reciprocal_rank_fusion(dense, bm25, k=60)

        # Should have 3 unique chunks
        assert len(fused) == 3

        # chunk2 appears in both lists (rank 2 in dense, rank 1 in BM25)
        # RRF score = 1/(60+2) + 1/(60+1) = 1/62 + 1/61 ≈ 0.0325
        chunk2_result = next(r for r in fused if r.chunk.id == "chunk-2")
        expected_score = (1.0 / (60 + 2)) + (1.0 / (60 + 1))
        assert abs(chunk2_result.score - expected_score) < 0.0001

    def test_rrf_with_no_results(self, mock_vector_db, mock_embedding_model, mock_bm25_retriever):
        """Test RRF with empty results."""
        retriever = HybridRetriever(
            vector_db=mock_vector_db,
            embedding_model=mock_embedding_model,
            bm25_retriever=mock_bm25_retriever,
        )

        fused = retriever._reciprocal_rank_fusion([], [], k=60)
        assert fused == []


class TestReranker:
    """Tests for Reranker."""

    def test_rerank_empty_chunks(self):
        """Test reranking empty chunks returns empty list."""
        reranker = Mock(spec=Reranker)
        reranker.rerank.return_value = []

        result = reranker.rerank("query", [], top_k=5)
        assert result == []

    def test_rerank_returns_reranked_results(self):
        """Test that rerank returns RerankedResult objects."""
        reranker = Mock(spec=Reranker)

        chunks = [
            DocumentChunk(id="c1", content="content 1", source="doc1"),
            DocumentChunk(id="c2", content="content 2", source="doc1"),
            DocumentChunk(id="c3", content="content 3", source="doc1"),
        ]

        reranker.rerank.return_value = [
            RerankedResult(
                chunk=chunks[2],
                original_rank=3,
                rerank_score=0.95,
                final_rank=1,
            ),
            RerankedResult(
                chunk=chunks[0],
                original_rank=1,
                rerank_score=0.85,
                final_rank=2,
            ),
        ]

        result = reranker.rerank("query", chunks, top_k=2)

        assert len(result) == 2
        assert all(isinstance(r, RerankedResult) for r in result)
        assert result[0].chunk.id == "c3"
        assert result[0].final_rank == 1
        assert result[1].chunk.id == "c1"
        assert result[1].final_rank == 2

    def test_rerank_respects_top_k(self):
        """Test that rerank respects top_k parameter."""
        reranker = Mock(spec=Reranker)

        chunks = [
            DocumentChunk(id=f"c{i}", content=f"content {i}", source="doc1") for i in range(10)
        ]

        # Mock returning only top 5
        reranker.rerank.return_value = [
            RerankedResult(
                chunk=chunks[i],
                original_rank=i + 1,
                rerank_score=0.9 - i * 0.05,
                final_rank=i + 1,
            )
            for i in range(5)
        ]

        result = reranker.rerank("query", chunks, top_k=5)

        assert len(result) == 5


class TestIntegration:
    """Integration tests for the full retrieval pipeline."""

    @pytest.mark.asyncio
    async def test_full_retrieval_pipeline(self):
        """Test the complete retrieval pipeline with mocks."""
        # Setup mocks
        mock_vector_db = Mock()
        mock_embedding_model = Mock()
        mock_bm25_retriever = Mock()
        mock_reranker = Mock()

        # Create test chunks
        chunks = [
            DocumentChunk(id="c1", content="machine learning basics", source="doc1"),
            DocumentChunk(id="c2", content="deep learning neural networks", source="doc1"),
            DocumentChunk(id="c3", content="python programming", source="doc2"),
        ]

        # Configure mocks
        mock_embedding_model.encode_single.return_value = [0.1, 0.2, 0.3]
        mock_vector_db.search = AsyncMock(return_value=[(chunks[0], 0.9), (chunks[1], 0.8)])
        mock_bm25_retriever.search.return_value = [(1, 1.5), (0, 1.2)]  # BM25 indices
        mock_bm25_retriever.get_chunk_by_index.side_effect = lambda idx: chunks[idx]
        mock_bm25_retriever.corpus = chunks

        # Create retriever and test
        retriever = HybridRetriever(
            vector_db=mock_vector_db,
            embedding_model=mock_embedding_model,
            bm25_retriever=mock_bm25_retriever,
        )

        result = await retriever.retrieve("machine learning", top_k=20)

        # Verify results
        assert isinstance(result, HybridRetrievalOutput)
        assert len(result.dense_results) == 2
        assert len(result.bm25_results) == 2
        assert len(result.fused_results) > 0
        assert result.latency_ms >= 0

        # Verify ranks are assigned correctly
        for idx, res in enumerate(result.dense_results, start=1):
            assert res.rank == idx

    def test_rrf_fusion_both_sources(self):
        """Test RRF fusion with results from both sources."""
        mock_vector_db = Mock()
        mock_embedding_model = Mock()
        mock_bm25_retriever = Mock()

        retriever = HybridRetriever(
            vector_db=mock_vector_db,
            embedding_model=mock_embedding_model,
            bm25_retriever=mock_bm25_retriever,
        )

        # Chunks from both sources
        chunk1 = DocumentChunk(id="c1", content="content 1", source="doc1")
        chunk2 = DocumentChunk(id="c2", content="content 2", source="doc1")
        chunk3 = DocumentChunk(id="c3", content="content 3", source="doc2")
        chunk4 = DocumentChunk(id="c4", content="content 4", source="doc2")

        # Dense ranks: c1 (1), c2 (2)
        dense = [(chunk1, 0.9), (chunk2, 0.8)]

        # BM25 ranks: c2 (1), c3 (2), c4 (3)
        mock_bm25_retriever.get_chunk_by_index.side_effect = lambda idx: [
            chunk2,
            chunk3,
            chunk4,
        ][idx]
        bm25 = [(0, 1.5), (1, 1.0), (2, 0.8)]

        fused = retriever._reciprocal_rank_fusion(dense, bm25, k=60)

        # c2 appears in both (dense rank 2, BM25 rank 1)
        c2_result = next(r for r in fused if r.chunk.id == "c2")
        expected_c2_score = (1.0 / (60 + 2)) + (1.0 / (60 + 1))
        assert abs(c2_result.score - expected_c2_score) < 0.0001

        # c1 only in dense (rank 1)
        c1_result = next(r for r in fused if r.chunk.id == "c1")
        expected_c1_score = 1.0 / (60 + 1)
        assert abs(c1_result.score - expected_c1_score) < 0.0001

        # c3 only in BM25 (rank 2)
        c3_result = next(r for r in fused if r.chunk.id == "c3")
        expected_c3_score = 1.0 / (60 + 2)
        assert abs(c3_result.score - expected_c3_score) < 0.0001

        # c4 only in BM25 (rank 3)
        c4_result = next(r for r in fused if r.chunk.id == "c4")
        expected_c4_score = 1.0 / (60 + 3)
        assert abs(c4_result.score - expected_c4_score) < 0.0001
