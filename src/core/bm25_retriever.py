"""BM25 retriever using rank-bm25."""

import re
from typing import List, Optional, Tuple

from rank_bm25 import BM25Okapi

from src.models.schemas import DocumentChunk


class BM25Retriever:
    """BM25 retriever for keyword-based search."""

    def __init__(self):
        """Initialize the BM25 retriever."""
        self.bm25: Optional[BM25Okapi] = None
        self.corpus: List[DocumentChunk] = []
        self.tokenized_corpus: List[List[str]] = []

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text using simple whitespace/punctuation splitting.

        Args:
            text: Text to tokenize

        Returns:
            List of tokens
        """
        # Simple tokenization: extract alphanumeric words and convert to lowercase
        tokens = re.findall(r"\w+", text.lower())
        return tokens

    def index(self, chunks: List[DocumentChunk]) -> None:
        """Index the document chunks for BM25 search.

        Args:
            chunks: List of document chunks to index
        """
        self.corpus = chunks
        self.tokenized_corpus = [self._tokenize(c.content) for c in chunks]

        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        else:
            self.bm25 = None

    def search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        """Search for relevant chunks using BM25.

        Args:
            query: Search query
            top_k: Number of top results to return

        Returns:
            List of (index, score) tuples ordered by score
        """
        if self.bm25 is None or not self.corpus:
            return []

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Get top_k indices by score
        indexed_scores = [(idx, score) for idx, score in enumerate(scores)]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        return indexed_scores[:top_k]

    def get_chunk_by_index(self, index: int) -> Optional[DocumentChunk]:
        """Get a chunk by its index in the corpus.

        Args:
            index: Index of the chunk

        Returns:
            DocumentChunk if index is valid, None otherwise
        """
        if 0 <= index < len(self.corpus):
            return self.corpus[index]
        return None
