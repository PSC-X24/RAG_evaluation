"""Tests for Phase 2: Batch executor latency tracking with coordinator."""

import time
import pytest

from src.evaluation.batch_executor import BatchExecutor
from src.utils.inference.rate_limiter import AdaptiveRateLimiter
from src.utils.inference.rate_limit_coordinator import RateLimitCoordinator


class TestPhase2LatencyTracking:
    """Tests for latency tracking integration in batch executor."""

    def test_batch_executor_without_coordinator_backward_compatible(self):
        """BatchExecutor should work without coordinator (backward compat)."""
        limiter = AdaptiveRateLimiter(max_calls_per_second=1.0)
        executor = BatchExecutor(limiter, batch_size=2)
        
        def score_fn(x):
            return x * 2
        
        results = executor.execute(score_fn, [1, 2, 3])
        assert results == [2, 4, 6]

    def test_batch_executor_with_coordinator_records_latency(self):
        """BatchExecutor with coordinator should record batch latency."""
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        limiter = coord.register_evaluator("test_eval")
        executor = BatchExecutor(
            limiter,
            batch_size=2,
            coordinator=coord,
            evaluator_id="test_eval",
        )
        
        def score_fn(x):
            time.sleep(0.01)  # Simulate work
            return x * 2
        
        results = executor.execute(score_fn, [1, 2, 3])
        assert results == [2, 4, 6]
        
        # Check that latency was recorded
        stats = coord.get_evaluator_stats("test_eval")
        assert stats["coordinator_call_count"] == 1
        assert stats["coordinator_success_count"] == 1
        assert stats["coordinator_timeout_count"] == 0

    def test_batch_executor_with_coordinator_records_errors(self):
        """BatchExecutor should mark batch as failed if items fail."""
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        limiter = coord.register_evaluator("test_eval")
        executor = BatchExecutor(
            limiter,
            batch_size=2,
            max_retries=1,
            coordinator=coord,
            evaluator_id="test_eval",
        )
        
        def score_fn(x):
            if x == 2:
                raise ValueError("Test error")
            return x * 2
        
        results = executor.execute(score_fn, [1, 2, 3], default_score=0.0)
        # 2 should have error and use default_score
        assert results == [2, 0.0, 6]
        
        # Check that error was recorded
        stats = coord.get_evaluator_stats("test_eval")
        assert stats["coordinator_call_count"] == 1
        assert stats["coordinator_success_count"] == 0  # Had error

    def test_batch_executor_raises_without_evaluator_id(self):
        """BatchExecutor should raise if coordinator provided without evaluator_id."""
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        limiter = AdaptiveRateLimiter(max_calls_per_second=1.0)
        
        with pytest.raises(ValueError, match="evaluator_id required"):
            BatchExecutor(
                limiter,
                batch_size=2,
                coordinator=coord,
                evaluator_id=None,  # Missing ID
            )

    def test_batch_executor_latency_timing(self):
        """BatchExecutor should measure latency accurately."""
        coord = RateLimitCoordinator(global_max_calls_per_second=10.0)  # High limit
        coord.evaluators.clear()
        
        limiter = coord.register_evaluator("test_eval")
        executor = BatchExecutor(
            limiter,
            batch_size=2,
            coordinator=coord,
            evaluator_id="test_eval",
        )
        
        def score_fn(x):
            time.sleep(0.05)  # 50ms per item
            return x
        
        # Execute batch of 2 items (should take ~50-100ms total)
        start = time.time()
        results = executor.execute(score_fn, [1, 2])
        elapsed = time.time() - start
        
        # Batch latency should be close to actual elapsed time
        stats = coord.get_evaluator_stats("test_eval")
        recorded_latency = stats["limiter_stats"]["avg_latency"]
        
        # Verify recorded latency is reasonable (within 10% margin)
        assert abs(recorded_latency - elapsed) < 0.1

    def test_batch_executor_multiple_batches_to_same_evaluator(self):
        """BatchExecutor should accumulate metrics across multiple batches."""
        coord = RateLimitCoordinator(global_max_calls_per_second=10.0)
        coord.evaluators.clear()
        
        limiter = coord.register_evaluator("eval1")
        executor = BatchExecutor(
            limiter,
            batch_size=2,
            coordinator=coord,
            evaluator_id="eval1",
        )
        
        def score_fn(x):
            return x * 2
        
        # Execute multiple batches
        executor.execute(score_fn, [1, 2])
        executor.execute(score_fn, [3, 4])
        executor.execute(score_fn, [5, 6])
        
        # Check accumulated metrics
        stats = coord.get_evaluator_stats("eval1")
        assert stats["coordinator_call_count"] == 3  # 3 batches
        assert stats["coordinator_success_count"] == 3

    def test_batch_executor_multiple_evaluators(self):
        """Coordinator should track metrics for multiple evaluators independently."""
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        limiter1 = coord.register_evaluator("eval1")
        limiter2 = coord.register_evaluator("eval2")
        
        executor1 = BatchExecutor(
            limiter1,
            batch_size=2,
            coordinator=coord,
            evaluator_id="eval1",
        )
        executor2 = BatchExecutor(
            limiter2,
            batch_size=2,
            coordinator=coord,
            evaluator_id="eval2",
        )
        
        def score_fn(x):
            return x * 2
        
        # Execute in each evaluator
        executor1.execute(score_fn, [1, 2])
        executor2.execute(score_fn, [3, 4])
        executor1.execute(score_fn, [5, 6])
        
        # Check independent metrics
        stats1 = coord.get_evaluator_stats("eval1")
        stats2 = coord.get_evaluator_stats("eval2")
        
        assert stats1["coordinator_call_count"] == 2  # 2 batches
        assert stats2["coordinator_call_count"] == 1  # 1 batch
        
        global_stats = coord.get_global_stats()
        assert global_stats["total_calls"] == 3  # Total across both


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
