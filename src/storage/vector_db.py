"""Vector database interface and ChromaDB implementation."""

import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Optional, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.models.schemas import DocumentChunk

logger = logging.getLogger(__name__)


class VectorDBInterface(ABC):
    """Abstract base class for vector database implementations."""

    @abstractmethod
    async def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        """Add document chunks to the vector database.

        Args:
            chunks: List of DocumentChunk objects to add
        """
        pass

    @abstractmethod
    async def search(
        self, query_embedding: List[float], top_k: int = 20
    ) -> List[Tuple[DocumentChunk, float]]:
        """Search for similar chunks using embedding.

        Args:
            query_embedding: The query embedding vector
            top_k: Number of results to return

        Returns:
            List of (DocumentChunk, score) tuples
        """
        pass

    @abstractmethod
    async def delete_by_source(self, source: str) -> None:
        """Delete all chunks from a specific source.

        Args:
            source: Source identifier to delete
        """
        pass

    @abstractmethod
    async def get_all_chunks(self) -> List[DocumentChunk]:
        """Get all chunks from the database (useful for BM25 indexing).

        Returns:
            List of all DocumentChunk objects
        """
        pass


class ChromaDBStore(VectorDBInterface):
    """ChromaDB implementation of the VectorDBInterface."""

    def __init__(self, persist_dir: str = "./chroma_db"):
        """Initialize ChromaDB store.

        Args:
            persist_dir: Directory to persist ChromaDB data
        """
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="rag_documents", metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"Initialized ChromaDB at {persist_dir}")

    async def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        """Add document chunks to ChromaDB.

        Args:
            chunks: List of DocumentChunk objects to add

        Raises:
            ValueError: If chunk is missing embedding
        """
        if not chunks:
            logger.warning("No chunks to add")
            return

        try:
            ids = []
            embeddings = []
            documents = []
            metadatas = []

            for chunk in chunks:
                if chunk.embedding is None:
                    raise ValueError(f"Chunk {chunk.id} is missing embedding")

                ids.append(chunk.id)
                embeddings.append(chunk.embedding)
                documents.append(chunk.content)
                metadatas.append(
                    {
                        "source": chunk.source,
                        "section": chunk.section or "",
                        "created_at": chunk.created_at.isoformat(),
                        **chunk.metadata,
                    }
                )

            self.collection.add(
                ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
            )
            logger.info(f"Added {len(chunks)} chunks to ChromaDB")

        except Exception as e:
            logger.error(f"Error adding chunks to ChromaDB: {e}")
            raise

    async def search(
        self, query_embedding: List[float], top_k: int = 20
    ) -> List[Tuple[DocumentChunk, float]]:
        """Search for similar chunks using embedding.

        Args:
            query_embedding: The query embedding vector
            top_k: Number of results to return

        Returns:
            List of (DocumentChunk, score) tuples ordered by similarity
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["metadatas", "documents", "distances"],
            )

            chunks_with_scores = []

            for idx in range(len(results["ids"][0])):
                chunk_id = results["ids"][0][idx]
                document = results["documents"][0][idx]
                metadata = results["metadatas"][0][idx]
                distance = results["distances"][0][idx]

                # Convert distance to similarity score (1 - distance for cosine)
                score = 1.0 - distance

                # Parse created_at from ISO format string if present
                created_at = metadata.get("created_at")
                chunk_kwargs = {
                    "id": chunk_id,
                    "content": document,
                    "source": metadata.get("source", ""),
                    "section": metadata.get("section") or None,
                    "embedding": None,  # Don't return embedding to save memory
                    "metadata": {
                        k: v
                        for k, v in metadata.items()
                        if k not in ["source", "section", "created_at"]
                    },
                }

                if created_at and isinstance(created_at, str):
                    try:
                        chunk_kwargs["created_at"] = datetime.fromisoformat(created_at)
                    except ValueError:
                        pass  # Will use default_factory

                chunk = DocumentChunk(**chunk_kwargs)

                chunks_with_scores.append((chunk, score))

            logger.debug(f"Found {len(chunks_with_scores)} results from ChromaDB")
            return chunks_with_scores

        except Exception as e:
            logger.error(f"Error searching ChromaDB: {e}")
            raise

    async def delete_by_source(self, source: str) -> None:
        """Delete all chunks from a specific source.

        Args:
            source: Source identifier to delete
        """
        try:
            # Get all documents with this source
            results = self.collection.get(where={"source": source})

            if results["ids"]:
                self.collection.delete(ids=results["ids"])
                logger.info(f"Deleted {len(results['ids'])} chunks from source: {source}")
            else:
                logger.warning(f"No chunks found for source: {source}")

        except Exception as e:
            logger.error(f"Error deleting chunks from source {source}: {e}")
            raise

    async def get_all_chunks(self) -> List[DocumentChunk]:
        """Get all chunks from the database.

        Returns:
            List of all DocumentChunk objects
        """
        try:
            results = self.collection.get(include=["metadatas", "documents"])

            chunks = []
            for idx in range(len(results["ids"])):
                chunk_id = results["ids"][idx]
                document = results["documents"][idx]
                metadata = results["metadatas"][idx]

                # Parse created_at from ISO format string if present
                created_at = metadata.get("created_at")
                chunk_kwargs = {
                    "id": chunk_id,
                    "content": document,
                    "source": metadata.get("source", ""),
                    "section": metadata.get("section") or None,
                    "embedding": None,
                    "metadata": {
                        k: v
                        for k, v in metadata.items()
                        if k not in ["source", "section", "created_at"]
                    },
                }

                if created_at and isinstance(created_at, str):
                    try:
                        chunk_kwargs["created_at"] = datetime.fromisoformat(created_at)
                    except ValueError:
                        pass  # Will use default_factory

                chunk = DocumentChunk(**chunk_kwargs)
                chunks.append(chunk)

            return chunks

        except Exception as e:
            logger.error(f"Error getting all chunks from ChromaDB: {e}")
            raise


class InMemoryVectorStore(VectorDBInterface):
    """In-memory vector store for testing purposes."""

    def __init__(self):
        """Initialize in-memory store."""
        self.chunks: dict[str, DocumentChunk] = {}

    async def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        """Add chunks to in-memory store."""
        for chunk in chunks:
            self.chunks[chunk.id] = chunk

    async def search(
        self, query_embedding: List[float], top_k: int = 20
    ) -> List[Tuple[DocumentChunk, float]]:
        """Simple cosine similarity search."""
        import numpy as np

        if not self.chunks:
            return []

        query_np = np.array(query_embedding)
        query_norm = np.linalg.norm(query_np)

        scores = []
        for chunk in self.chunks.values():
            if chunk.embedding is not None:
                chunk_np = np.array(chunk.embedding)
                chunk_norm = np.linalg.norm(chunk_np)

                if chunk_norm > 0 and query_norm > 0:
                    cosine_sim = np.dot(query_np, chunk_np) / (query_norm * chunk_norm)
                    scores.append((chunk, float(cosine_sim)))

        # Sort by score and return top_k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    async def delete_by_source(self, source: str) -> None:
        """Delete chunks by source."""
        to_delete = [chunk_id for chunk_id, chunk in self.chunks.items() if chunk.source == source]
        for chunk_id in to_delete:
            del self.chunks[chunk_id]

    async def get_all_chunks(self) -> List[DocumentChunk]:
        """Get all chunks."""
        return list(self.chunks.values())
