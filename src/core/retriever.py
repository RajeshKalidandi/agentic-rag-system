"""Hybrid retriever combining dense and BM25 search with RRF fusion."""

import time
from typing import List, Tuple

from src.core.bm25_retriever import BM25Retriever
from src.core.embedding_model import EmbeddingModel
from src.models.schemas import DocumentChunk, HybridRetrievalOutput, RetrievalResult
from src.storage.vector_db import VectorDBInterface


class HybridRetriever:
    """Hybrid retriever combining dense embeddings and BM25 with RRF fusion."""

    def __init__(
        self,
        vector_db: VectorDBInterface,
        embedding_model: EmbeddingModel,
        bm25_retriever: BM25Retriever,
        alpha: float = 0.7,
    ):
        """Initialize the hybrid retriever.

        Args:
            vector_db: Vector database interface for dense search
            embedding_model: Embedding model for encoding queries
            bm25_retriever: BM25 retriever for keyword search
            alpha: Weight for dense vs BM25 (0=BM25 only, 1=Dense only)
        """
        self.vector_db = vector_db
        self.embedding_model = embedding_model
        self.bm25 = bm25_retriever
        self.alpha = alpha

    async def retrieve(self, query: str, top_k: int = 20) -> HybridRetrievalOutput:
        """Retrieve relevant chunks using hybrid search.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            HybridRetrievalOutput with dense, BM25, and fused results
        """
        start_time = time.time()

        # Get dense results from vector DB
        query_emb = self.embedding_model.encode_single(query)
        dense_results_raw = await self.vector_db.search(query_emb, top_k=top_k)

        # Convert to RetrievalResult objects
        dense_results = [
            RetrievalResult(chunk=chunk, score=score, rank=idx + 1)
            for idx, (chunk, score) in enumerate(dense_results_raw)
        ]

        # Get BM25 results
        bm25_results_raw = self.bm25.search(query, top_k=top_k)

        # Convert to RetrievalResult objects
        bm25_results = []
        for rank, (idx, score) in enumerate(bm25_results_raw, start=1):
            chunk = self.bm25.get_chunk_by_index(idx)
            if chunk:
                bm25_results.append(RetrievalResult(chunk=chunk, score=score, rank=rank))

        # Fuse results using Reciprocal Rank Fusion
        fused_results = self._reciprocal_rank_fusion(dense_results_raw, bm25_results_raw, k=60)

        # Sort fused results by score and assign ranks
        fused_results.sort(key=lambda x: x.score, reverse=True)
        for idx, result in enumerate(fused_results, start=1):
            result.rank = idx

        latency_ms = int((time.time() - start_time) * 1000)

        return HybridRetrievalOutput(
            dense_results=dense_results,
            bm25_results=bm25_results,
            fused_results=fused_results,
            latency_ms=latency_ms,
        )

    def _reciprocal_rank_fusion(
        self,
        dense: List[Tuple[DocumentChunk, float]],
        bm25: List[Tuple[int, float]],
        k: int = 60,
    ) -> List[RetrievalResult]:
        """Fuse dense and BM25 results using Reciprocal Rank Fusion.

        RRF formula: score = sum(1 / (k + rank))

        Args:
            dense: List of (chunk, score) tuples from dense search
            bm25: List of (index, score) tuples from BM25 search
            k: Constant for RRF (default: 60)

        Returns:
            List of fused RetrievalResult objects
        """
        # Build a map of chunk_id -> RRF score
        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, DocumentChunk] = {}

        # Add dense results to RRF scores
        for rank, (chunk, _) in enumerate(dense, start=1):
            chunk_id = chunk.id
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            chunk_map[chunk_id] = chunk

        # Add BM25 results to RRF scores
        for rank, (idx, _) in enumerate(bm25, start=1):
            chunk = self.bm25.get_chunk_by_index(idx)
            if chunk:
                chunk_id = chunk.id
                rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
                chunk_map[chunk_id] = chunk

        # Create RetrievalResult objects from RRF scores
        results = []
        for chunk_id, score in rrf_scores.items():
            chunk = chunk_map[chunk_id]
            results.append(RetrievalResult(chunk=chunk, score=score, rank=0))

        return results
