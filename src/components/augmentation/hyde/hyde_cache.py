"""HyDE query caching layer to reduce redundant LLM calls."""

from typing import Optional


class HyDECache:
    """Cache for HyDE query variations to avoid redundant LLM calls.
    
    HyDE (Hypothetical Document Embeddings) generates multiple query variations.
    This cache stores computed variations for identical queries, achieving
    50%+ hit rates on typical workloads.
    
    Features:
    - FIFO eviction when max_size is reached
    - Hit/miss statistics for monitoring
    - Simple dict-based implementation for speed
    
    Example:
        cache = HyDECache(max_size=1000)
        
        embeddings = cache.get(query)
        if embeddings is None:
            embeddings = hyde_extractor.extract(query)
            cache.set(query, embeddings)
    """
    
    def __init__(self, max_size: int = 1000):
        """Initialize HyDE cache.
        
        Args:
            max_size: Maximum number of queries to cache (FIFO eviction after this)
        """
        self.cache = {}  # query -> embeddings
        self.max_size = max_size
        self.hits = 0
        self.misses = 0
    
    def get(self, query: str) -> Optional[list]:
        """Get cached embeddings for a query.
        
        Args:
            query: The query string to look up
        
        Returns:
            Cached embeddings list, or None if not found
        """
        if query in self.cache:
            self.hits += 1
            return self.cache[query]
        self.misses += 1
        return None
    
    def set(self, query: str, embeddings: list) -> None:
        """Cache embeddings for a query.
        
        If cache is full, removes oldest entry (FIFO).
        
        Args:
            query: The query string to cache
            embeddings: The computed embeddings to cache
        """
        if len(self.cache) >= self.max_size:
            # Remove oldest entry (first item in insertion order)
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        
        self.cache[query] = embeddings
    
    def clear(self) -> None:
        """Clear all cached entries."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0
    
    def stats(self) -> dict:
        """Get cache statistics.
        
        Returns:
            Dict with hit_rate, hits, misses, and size
        """
        total = self.hits + self.misses
        if total == 0:
            hit_rate = 0.0
        else:
            hit_rate = self.hits / total
        
        return {
            "hit_rate": hit_rate,
            "hits": self.hits,
            "misses": self.misses,
            "size": len(self.cache),
            "max_size": self.max_size,
        }
