"""Stress tests for rate limiter and batch executor (ST-1 through ST-6).

These tests validate correctness, throughput bounds, deadlock-freedom,
coordinator concurrency, adaptive convergence, and no-data-loss properties
under realistic Azure workload patterns.
"""

import concurrent.futures
import time

import pytest

from src.utils.inference.rate_limiter import AdaptiveRateLimiter, RateLimiter
from src.utils.inference.rate_limit_coordinator import RateLimitCoordinator
from src.evaluation.batch_executor import BatchExecutor


class TestST1OrderingCorrectness:
    """ST-1: 100-item result ordering preserved under concurrent execution."""

    def test_100_items_ordering(self):
        limiter = RateLimiter(max_calls_per_second=100.0)
        executor = BatchExecutor(limiter, batch_size=10)

        def score_fn(item):
            return item * 2

        items = list(range(100))
        results = executor.execute(score_fn, items)

        assert len(results) == 100
        for i, result in enumerate(results):
            assert result == i * 2, f"results[{i}] == {result}, expected {i * 2}"


class TestST2ThroughputBound:
    """ST-2: Throughput is bounded by the rate limiter."""

    def test_throughput_bound(self):
        limiter = RateLimiter(max_calls_per_second=5.0)
        executor = BatchExecutor(limiter, batch_size=5)

        def score_fn(item):
            return item

        # 5 batches of 5 items = 5 wait_for_batch calls
        # Each batch of 5 at 5.0 calls/sec costs 5/5.0 = 1.0s minimum
        # 5 batches => at least 4 intervals => 4.0s minimum
        items = list(range(25))
        start = time.time()
        results = executor.execute(score_fn, items)
        elapsed = time.time() - start

        assert len(results) == 25
        assert elapsed >= 4.0, f"Expected >= 4.0s elapsed, got {elapsed:.3f}s"


class TestST3NoDeadlock:
    """ST-3: 20 concurrent threads calling wait_for_batch(1) do not deadlock."""

    def test_no_deadlock(self):
        limiter = RateLimiter(max_calls_per_second=100.0)

        def call_wait():
            limiter.wait_for_batch(1)

        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
            futures = [pool.submit(call_wait) for _ in range(20)]
            done, not_done = concurrent.futures.wait(futures, timeout=60)

        assert len(not_done) == 0, f"{len(not_done)} threads did not finish within 60s (deadlock suspected)"


class TestST4CoordinatorConcurrency:
    """ST-4: Coordinator correctly tracks 3 concurrent execute() calls."""

    def test_coordinator_concurrency(self):
        coord = RateLimitCoordinator(global_max_calls_per_second=100.0)
        coord.evaluators.clear()

        limiter = coord.register_evaluator("stress_eval")
        executor = BatchExecutor(
            limiter,
            batch_size=5,
            coordinator=coord,
            evaluator_id="stress_eval",
        )

        def score_fn(item):
            return item

        results = []

        def run_execute(items):
            return executor.execute(score_fn, items)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = [
                pool.submit(run_execute, list(range(5))),
                pool.submit(run_execute, list(range(5))),
                pool.submit(run_execute, list(range(5))),
            ]
            for future in concurrent.futures.as_completed(futures):
                results.extend(future.result())

        stats = coord.get_evaluator_stats("stress_eval")
        assert stats["coordinator_call_count"] == 3


class TestST5AdaptiveConvergence:
    """ST-5: AdaptiveRateLimiter converges to a reduced rate on 30% rate-limit failures."""

    def test_convergence(self):
        initial_rate = 5.0
        min_rate = 0.1
        limiter = AdaptiveRateLimiter(
            max_calls_per_second=initial_rate,
            min_calls_per_second=min_rate,
            learning_rate=0.3,
        )

        # 50 mock calls: 70% success, 30% rate-limit failures
        for i in range(50):
            if i % 10 < 3:  # 30% failures
                limiter.record_call_latency(1.0, success=False, is_rate_limit=True)
            else:
                limiter.record_call_latency(0.2, success=True)

        final_rate = limiter.max_calls_per_second
        assert min_rate <= final_rate < initial_rate, (
            f"Expected rate in [{min_rate}, {initial_rate}), got {final_rate}"
        )


class TestST6NoDataLoss:
    """ST-6: 50 items processed; 30% always-fail items return default_score, not lost."""

    def test_no_data_loss(self):
        limiter = RateLimiter(max_calls_per_second=100.0)
        executor = BatchExecutor(limiter, batch_size=10, max_retries=1)

        default_score = -1.0

        def score_fn(item):
            if item % 10 < 3:  # 30% fail
                raise RuntimeError("rate limit exceeded")
            return float(item)

        items = list(range(50))
        results = executor.execute(score_fn, items, default_score=default_score)

        assert len(results) == 50, f"Expected 50 results, got {len(results)}"
        for i, result in enumerate(results):
            if i % 10 < 3:
                assert result == default_score, f"results[{i}] should be {default_score}, got {result}"
            else:
                assert result == float(i), f"results[{i}] should be {float(i)}, got {result}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
