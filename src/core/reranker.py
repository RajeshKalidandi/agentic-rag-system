"""Reranker using cross-encoder models."""

from typing import List

from sentence_transformers import CrossEncoder

from src.models.schemas import DocumentChunk, RerankedResult


class Reranker:
    """Cross-encoder reranker for improving retrieval results."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """Initialize the reranker.

        Args:
            model_name: Name of the cross-encoder model to use
        """
        self.model = CrossEncoder(model_name)
        self.model_name = model_name

    def rerank(
        self, query: str, chunks: List[DocumentChunk], top_k: int = 5
    ) -> List[RerankedResult]:
        """Rerank chunks based on relevance to query.

        Args:
            query: The search query
            chunks: List of chunks to rerank
            top_k: Number of top results to return

        Returns:
            List of RerankedResult objects ordered by rerank score
        """
        if not chunks:
            return []

        # Create query-chunk pairs
        pairs = [[query, chunk.content] for chunk in chunks]

        # Get scores from cross-encoder
        scores = self.model.predict(pairs)

        # Create reranked results with original ranks
        results = []
        for original_rank, (chunk, score) in enumerate(zip(chunks, scores), start=1):
            results.append(
                RerankedResult(
                    chunk=chunk,
                    original_rank=original_rank,
                    rerank_score=float(score),
                    final_rank=0,  # Will be set after sorting
                )
            )

        # Sort by rerank score (descending) and assign final ranks
        results.sort(key=lambda x: x.rerank_score, reverse=True)

        # Take top_k and assign final ranks
        top_results = results[:top_k]
        for final_rank, result in enumerate(top_results, start=1):
            result.final_rank = final_rank

        return top_results
