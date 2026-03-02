"""Redis cache implementation for the RAG system."""

import hashlib
import json
import logging
from datetime import datetime
from typing import Any, List, Optional

import redis.asyncio as redis

from src.models.schemas import DocumentChunk

logger = logging.getLogger(__name__)


class DateTimeEncoder(json.JSONEncoder):
    """Custom JSON encoder for datetime objects."""

    def default(self, o: Any) -> Any:
        if isinstance(o, datetime):
            return o.isoformat()
        return super().default(o)


class Cache:
    """Redis-based cache for embeddings, router decisions, and retrieved chunks."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0"):
        """Initialize Redis cache.

        Args:
            redis_url: Redis connection URL
        """
        self.client = redis.from_url(redis_url, decode_responses=True)
        logger.info(f"Initialized Redis cache at {redis_url}")

    def _make_key(self, prefix: str, data: str) -> str:
        """Generate cache key using MD5 hash.

        Args:
            prefix: Key prefix (e.g., 'emb', 'router', 'chunks')
            data: Data to hash

        Returns:
            Cache key string
        """
        hash_val = hashlib.md5(data.encode()).hexdigest()
        return f"rag:{prefix}:{hash_val}"

    async def get_embedding(self, text: str) -> Optional[List[float]]:
        """Get cached embedding for text.

        Args:
            text: The text to get embedding for

        Returns:
            Cached embedding vector or None
        """
        try:
            key = self._make_key("emb", text)
            data = await self.client.get(key)

            if data:
                logger.debug(f"Cache hit for embedding: {text[:50]}...")
                return json.loads(data)

            logger.debug(f"Cache miss for embedding: {text[:50]}...")
            return None

        except Exception as e:
            logger.error(f"Error getting embedding from cache: {e}")
            return None

    async def set_embedding(self, text: str, embedding: List[float], ttl: int = 3600) -> None:
        """Cache embedding for text.

        Args:
            text: The text that was embedded
            embedding: The embedding vector
            ttl: Time-to-live in seconds (default: 1 hour)
        """
        try:
            key = self._make_key("emb", text)
            await self.client.setex(key, ttl, json.dumps(embedding))
            logger.debug(f"Cached embedding for: {text[:50]}...")

        except Exception as e:
            logger.error(f"Error setting embedding in cache: {e}")

    async def get_router_decision(self, query: str) -> Optional[dict]:
        """Get cached router decision for query.

        Args:
            query: The query to get decision for

        Returns:
            Cached router decision dict or None
        """
        try:
            key = self._make_key("router", query)
            data = await self.client.get(key)

            if data:
                logger.debug(f"Cache hit for router decision: {query[:50]}...")
                return json.loads(data)

            logger.debug(f"Cache miss for router decision: {query[:50]}...")
            return None

        except Exception as e:
            logger.error(f"Error getting router decision from cache: {e}")
            return None

    async def set_router_decision(self, query: str, decision: dict, ttl: int = 300) -> None:
        """Cache router decision for query.

        Args:
            query: The query that was routed
            decision: The router decision dict
            ttl: Time-to-live in seconds (default: 5 minutes)
        """
        try:
            key = self._make_key("router", query)
            await self.client.setex(key, ttl, json.dumps(decision))
            logger.debug(f"Cached router decision for: {query[:50]}...")

        except Exception as e:
            logger.error(f"Error setting router decision in cache: {e}")

    async def get_retrieved_chunks(self, query: str) -> Optional[List[DocumentChunk]]:
        """Get cached retrieved chunks for query.

        Args:
            query: The query to get chunks for

        Returns:
            List of DocumentChunk objects or None
        """
        try:
            key = self._make_key("chunks", query)
            data = await self.client.get(key)

            if data:
                logger.debug(f"Cache hit for retrieved chunks: {query[:50]}...")
                chunks_data = json.loads(data)
                return [DocumentChunk(**chunk_data) for chunk_data in chunks_data]

            logger.debug(f"Cache miss for retrieved chunks: {query[:50]}...")
            return None

        except Exception as e:
            logger.error(f"Error getting retrieved chunks from cache: {e}")
            return None

    async def set_retrieved_chunks(
        self, query: str, chunks: List[DocumentChunk], ttl: int = 600
    ) -> None:
        """Cache retrieved chunks for query.

        Args:
            query: The query that retrieved the chunks
            chunks: List of DocumentChunk objects
            ttl: Time-to-live in seconds (default: 10 minutes)
        """
        try:
            key = self._make_key("chunks", query)
            chunks_data = [chunk.model_dump(mode="json") for chunk in chunks]
            await self.client.setex(key, ttl, json.dumps(chunks_data))
            logger.debug(f"Cached {len(chunks)} chunks for: {query[:50]}...")

        except Exception as e:
            logger.error(f"Error setting retrieved chunks in cache: {e}")

    async def invalidate_by_prefix(self, prefix: str) -> int:
        """Invalidate all keys with a given prefix.

        Args:
            prefix: Key prefix to invalidate

        Returns:
            Number of keys deleted
        """
        try:
            pattern = f"rag:{prefix}:*"
            keys = []
            async for key in self.client.scan_iter(match=pattern):
                keys.append(key)

            if keys:
                deleted = await self.client.delete(*keys)
                logger.info(f"Invalidated {deleted} keys with prefix: {prefix}")
                return deleted

            return 0

        except Exception as e:
            logger.error(f"Error invalidating cache by prefix {prefix}: {e}")
            return 0

    async def get_stats(self) -> dict:
        """Get cache statistics.

        Returns:
            Dictionary with cache stats
        """
        try:
            info = await self.client.info()
            # Count keys by iterating async generator
            key_count = 0
            async for _ in self.client.scan_iter(match="rag:*"):
                key_count += 1

            return {
                "connected_clients": info.get("connected_clients", 0),
                "used_memory_human": info.get("used_memory_human", "N/A"),
                "total_keys": key_count,
                "keyspace_hits": info.get("keyspace_hits", 0),
                "keyspace_misses": info.get("keyspace_misses", 0),
            }
        except Exception as e:
            logger.error(f"Error getting cache stats: {e}")
            return {"error": str(e)}

    async def ping(self) -> bool:
        """Check if Redis is reachable.

        Returns:
            True if Redis is reachable, False otherwise
        """
        try:
            result = await self.client.ping()
            return result
        except Exception as e:
            logger.error(f"Redis ping failed: {e}")
            return False

    async def close(self) -> None:
        """Close Redis connection."""
        try:
            await self.client.close()
            logger.info("Redis connection closed")
        except Exception as e:
            logger.error(f"Error closing Redis connection: {e}")


class NullCache(Cache):
    """Null object pattern for cache - used when Redis is not available."""

    def __init__(self):
        """Initialize null cache."""
        logger.warning("Using NullCache - no caching will occur")

    async def get_embedding(self, text: str) -> Optional[List[float]]:
        """Always returns None."""
        return None

    async def set_embedding(self, text: str, embedding: List[float], ttl: int = 3600) -> None:
        """Does nothing."""
        pass

    async def get_router_decision(self, query: str) -> Optional[dict]:
        """Always returns None."""
        return None

    async def set_router_decision(self, query: str, decision: dict, ttl: int = 300) -> None:
        """Does nothing."""
        pass

    async def get_retrieved_chunks(self, query: str) -> Optional[List[DocumentChunk]]:
        """Always returns None."""
        return None

    async def set_retrieved_chunks(
        self, query: str, chunks: List[DocumentChunk], ttl: int = 600
    ) -> None:
        """Does nothing."""
        pass

    async def invalidate_by_prefix(self, prefix: str) -> int:
        """Always returns 0."""
        return 0

    async def get_stats(self) -> dict:
        """Returns empty stats."""
        return {"status": "disabled"}

    async def ping(self) -> bool:
        """Always returns False."""
        return False

    async def close(self) -> None:
        """Does nothing."""
        pass
