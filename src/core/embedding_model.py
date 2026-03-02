"""Embedding model using sentence-transformers."""

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Embedding model wrapper using sentence-transformers."""

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5"):
        """Initialize the embedding model.

        Args:
            model_name: Name of the sentence-transformers model to use
        """
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name

    def encode(self, texts: List[str]) -> List[List[float]]:
        """Encode texts to embeddings.

        Args:
            texts: List of texts to encode

        Returns:
            List of embedding vectors (normalized)
        """
        if not texts:
            return []

        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def encode_single(self, text: str) -> List[float]:
        """Encode a single text to embedding.

        Args:
            text: Text to encode

        Returns:
            Embedding vector (normalized)
        """
        embeddings = self.encode([text])
        return embeddings[0] if embeddings else []
