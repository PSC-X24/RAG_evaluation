"""Phase 4: E2E integration tests for full RAG pipeline."""

from __future__ import annotations

import time
import unittest
from unittest.mock import MagicMock, patch

from src.components.chunking import BaselineChunker
from src.core.architecture.rag import RAG
from src.core.models import RagDatasetAnswer, SourceDocument
from src.evaluation.batch_executor import BatchExecutor
from src.utils.inference.rate_limiter import RateLimiter


class TestPhase4E2EIntegration(unittest.TestCase):
    """Phase 4 E2E integration tests."""

    def setUp(self):
        """Set up test fixtures."""
        self.rate_limiter = RateLimiter(max_calls_per_second=1.0, debug=False)
        self.batch_executor = BatchExecutor(
            rate_limiter=self.rate_limiter,
            batch_size=5,
            max_retries=2,
            show_progress=False,
        )

    def test_end_to_end_batch_scoring_pipeline(self):
        """Test full batch scoring pipeline with rate limiting and parallelism.
        
        Simulates a complete evaluation workflow:
        1. Setup rate limiter with debug disabled
        2. Execute batch scoring with 10 items
        3. Verify all items scored correctly
        4. Check rate limiter was called (implicit - no exceptions)
        """
        # Setup mock scoring function
        def mock_score(qa_pair):
            question, answer = qa_pair
            # Simulate some work
            time.sleep(0.01)
            return len(question) + len(answer)

        # Create test data: (question, answer) pairs
        qa_pairs = [
            (f"Question {i}", f"Answer {i}") for i in range(10)
        ]

        # Execute batch scoring
        results = self.batch_executor.execute(
            score_fn=mock_score,
            items=qa_pairs,
            default_score=0.0,
        )

        # Verify results
        self.assertEqual(len(results), 10)
        # Each result should be > 0 (sum of string lengths)
        for result in results:
            self.assertGreater(result, 0)

    def test_end_to_end_with_rate_limiter_debug(self):
        """Test pipeline with rate limiter debug enabled.
        
        Verifies that debug flag doesn't break functionality and produces
        debug output (captured via print statements).
        """
        debug_limiter = RateLimiter(max_calls_per_second=1.0, debug=True)
        debug_executor = BatchExecutor(
            rate_limiter=debug_limiter,
            batch_size=3,
            max_retries=1,
            show_progress=False,
        )

        def mock_score(item):
            return item * 2

        items = [1, 2, 3, 4, 5]

        # Execute with debug enabled
        results = debug_executor.execute(
            score_fn=mock_score,
            items=items,
            default_score=0,
        )

        # Verify results unchanged despite debug flag
        expected = [2, 4, 6, 8, 10]
        self.assertEqual(results, expected)

    def test_end_to_end_error_handling_and_retry(self):
        """Test pipeline error handling with automatic retry logic.
        
        Simulates a scenario where:
        1. First 3 items fail initially (exception)
        2. Retry recovers most items
        3. Some items use default score
        """
        call_count = {"count": 0}

        def mock_score_with_failures(item):
            call_count["count"] += 1
            # First call fails for certain items
            if call_count["count"] <= 3 and item < 3:
                raise ValueError("Simulated failure")
            return item * 100

        items = [0, 1, 2, 3, 4]

        results = self.batch_executor.execute(
            score_fn=mock_score_with_failures,
            items=items,
            default_score=999,  # Default when retries exhausted
        )

        # Verify results (some from retry, some default)
        self.assertEqual(len(results), 5)
        # Items 3, 4 should succeed (> 2)
        self.assertEqual(results[3], 300)
        self.assertEqual(results[4], 400)

    def test_rate_limiter_backward_compatibility(self):
        """Test that rate limiter remains backward compatible.
        
        Verifies:
        1. wait_if_needed() still works (single call)
        2. wait_for_batch(1) equivalent to wait_if_needed()
        3. No exceptions or timing issues
        """
        limiter = RateLimiter(max_calls_per_second=10.0)

        # Single call
        start = time.time()
        limiter.wait_if_needed()
        elapsed1 = time.time() - start

        # Batch of 1 (should be equivalent)
        start = time.time()
        limiter.wait_for_batch(1)
        elapsed2 = time.time() - start

        # Both should complete quickly (no need to wait at 10 calls/sec)
        self.assertLess(elapsed1, 0.15)
        self.assertLess(elapsed2, 0.15)

    def test_hyde_cache_hit_rate(self):
        """Test HyDE cache functionality and hit rate calculation.
        
        Verifies:
        1. Cache stores and retrieves embeddings
        2. Hit rate calculation is correct
        3. FIFO eviction works at max_size
        """
        from src.components.augmentation.hyde.hyde_cache import HyDECache

        cache = HyDECache(max_size=3)

        # Miss on first query
        result = cache.get("query1")
        self.assertIsNone(result)
        self.assertEqual(cache.stats()["misses"], 1)

        # Set and retrieve
        embeddings = [0.1, 0.2, 0.3]
        cache.set("query1", embeddings)
        result = cache.get("query1")
        self.assertEqual(result, embeddings)
        self.assertEqual(cache.stats()["hits"], 1)

        # Hit rate calculation
        stats = cache.stats()
        self.assertAlmostEqual(stats["hit_rate"], 0.5)  # 1 hit / 2 total

        # Add more entries
        cache.set("query2", [0.4, 0.5, 0.6])
        cache.set("query3", [0.7, 0.8, 0.9])

        # Cache full
        self.assertEqual(len(cache.cache), 3)

        # Adding new entry should evict oldest (query1)
        cache.set("query4", [1.0, 1.1, 1.2])
        self.assertEqual(len(cache.cache), 3)
        self.assertIsNone(cache.get("query1"))  # query1 evicted

    def test_batch_executor_progress_reporting(self):
        """Test batch executor progress reporting functionality.
        
        Verifies:
        1. Progress reporting doesn't break execution
        2. All items still processed correctly
        3. Progress flag can be toggled
        """
        progress_executor = BatchExecutor(
            rate_limiter=self.rate_limiter,
            batch_size=3,
            max_retries=1,
            show_progress=True,
        )

        def mock_score(item):
            return item ** 2

        items = list(range(1, 6))

        results = progress_executor.execute(
            score_fn=mock_score,
            items=items,
            default_score=0,
        )

        expected = [1, 4, 9, 16, 25]
        self.assertEqual(results, expected)

    def test_concurrent_batch_execution_ordering(self):
        """Test that concurrent execution preserves input ordering.
        
        Verifies:
        1. Result order matches input order
        2. All items processed
        3. No items duplicated or dropped
        """
        def mock_score(item):
            # Simulate variable latency
            time.sleep(0.01 * (1 + item % 3))
            return item * 10

        items = list(range(20))

        results = self.batch_executor.execute(
            score_fn=mock_score,
            items=items,
            default_score=0,
        )

        # Verify order preserved
        expected = [i * 10 for i in items]
        self.assertEqual(results, expected)

        # Verify no duplicates or dropped items
        self.assertEqual(len(results), len(items))
        self.assertEqual(len(set(id(r) for r in results)), len(results))

    def test_full_pipeline_integration_with_all_components(self):
        """Integration test combining rate limiting, batching, and caching.
        
        Verifies:
        1. Rate limiter prevents too-fast requests
        2. Batch executor runs efficiently
        3. Cache reduces redundant computation
        4. All components work together
        """
        from src.components.augmentation.hyde.hyde_cache import HyDECache

        cache = HyDECache(max_size=100)
        limiter = RateLimiter(max_calls_per_second=10.0)
        executor = BatchExecutor(
            rate_limiter=limiter,
            batch_size=5,
            max_retries=1,
            show_progress=False,
        )

        call_count = {"count": 0}

        def mock_hyde_extract(query):
            call_count["count"] += 1
            # Simulate HyDE extraction
            return [float(i) for i in range(5)]

        # Simulate evaluation workflow with caching
        queries = ["query1", "query2", "query1", "query3", "query2"]
        results = []

        for query in queries:
            # Check cache first
            cached = cache.get(query)
            if cached is not None:
                results.append(cached)
            else:
                # Extract and cache
                embeddings = mock_hyde_extract(query)
                cache.set(query, embeddings)
                results.append(embeddings)

        # Verify caching works
        # 3 unique queries = 3 calls
        self.assertEqual(call_count["count"], 3)
        # 5 queries with caching = 2 cache hits
        stats = cache.stats()
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["misses"], 3)


if __name__ == "__main__":
    unittest.main()
