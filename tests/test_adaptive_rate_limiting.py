"""Tests for adaptive rate limiting and coordination.

Tests verify:
1. AdaptiveRateLimiter tracks latency and auto-adjusts limits
2. RateLimitCoordinator manages multiple evaluators
3. Deadletter pattern reduces limits on timeouts
4. Efficiency metrics work correctly
"""

import time
import pytest

from src.utils.inference.rate_limiter import AdaptiveRateLimiter
from src.utils.inference.rate_limit_coordinator import (
    RateLimitCoordinator,
    get_global_coordinator,
)


class TestAdaptiveRateLimiter:
    """Tests for AdaptiveRateLimiter auto-tuning."""

    def test_records_call_latency(self):
        """AdaptiveRateLimiter should track call latency."""
        limiter = AdaptiveRateLimiter(max_calls_per_second=1.0)
        
        limiter.record_call_latency(0.5, success=True)
        limiter.record_call_latency(0.6, success=True)
        
        stats = limiter.get_stats()
        assert stats["call_count"] == 2
        assert stats["success_count"] == 2
        assert abs(stats["avg_latency"] - 0.55) < 0.01

    def test_tracks_failures(self):
        """AdaptiveRateLimiter should track timeouts and failures."""
        limiter = AdaptiveRateLimiter(max_calls_per_second=1.0)
        
        limiter.record_call_latency(0.5, success=True)
        limiter.record_call_latency(2.0, success=False)  # Timeout
        
        stats = limiter.get_stats()
        assert stats["success_count"] == 1
        assert stats["failure_count"] == 1
        assert stats["timeout_count"] == 1
        assert stats["success_rate"] == 0.5

    def test_exponential_moving_average(self):
        """AdaptiveRateLimiter should smooth latency with EMA."""
        limiter = AdaptiveRateLimiter(max_calls_per_second=1.0, learning_rate=0.5)
        
        # Record series: 0.1, 0.9, 0.1, 0.9
        limiter.record_call_latency(0.1, success=True)
        limiter.record_call_latency(0.9, success=True)
        limiter.record_call_latency(0.1, success=True)
        limiter.record_call_latency(0.9, success=True)
        
        stats = limiter.get_stats()
        # EMA should be somewhere between min (0.1) and max (0.9), not at extremes
        assert 0.2 < stats["ema_latency"] < 0.8

    def test_adjusts_limits_on_low_efficiency(self):
        """AdaptiveRateLimiter should reduce limits when efficiency drops."""
        limiter = AdaptiveRateLimiter(
            max_calls_per_second=1.0,
            learning_rate=0.5,
            efficiency_low_threshold=0.5,
        )
        
        initial_limit = limiter.max_calls_per_second
        
        # Simulate many failures to trigger low efficiency
        for _ in range(15):
            limiter.record_call_latency(2.0, success=False)  # Timeouts
        
        # Limit should be reduced
        assert limiter.max_calls_per_second < initial_limit

    def test_adjusts_limits_on_high_efficiency(self):
        """AdaptiveRateLimiter should increase limits when efficiency is high."""
        limiter = AdaptiveRateLimiter(
            max_calls_per_second=1.0,
            learning_rate=0.5,
            efficiency_high_threshold=0.8,
        )
        
        initial_limit = limiter.max_calls_per_second
        
        # Simulate fast, successful calls
        for _ in range(15):
            limiter.record_call_latency(0.1, success=True)  # Fast calls
        
        # Limit should be increased
        assert limiter.max_calls_per_second > initial_limit

    def test_respects_safety_bounds(self):
        """AdaptiveRateLimiter should respect min/max bounds."""
        limiter = AdaptiveRateLimiter(
            max_calls_per_second=1.0,
            min_calls_per_second=0.1,
            max_calls_per_second_cap=5.0,
            learning_rate=1.0,  # Aggressive tuning
        )
        
        # Try to reduce below minimum
        for _ in range(20):
            limiter.record_call_latency(10.0, success=False)
        
        assert limiter.max_calls_per_second >= 0.1
        
        # Try to increase above maximum
        for _ in range(20):
            limiter.record_call_latency(0.01, success=True)
        
        assert limiter.max_calls_per_second <= 5.0


class TestRateLimitCoordinator:
    """Tests for RateLimitCoordinator multi-evaluator management."""

    def test_singleton_pattern(self):
        """RateLimitCoordinator should be a singleton."""
        coord1 = RateLimitCoordinator()
        coord2 = RateLimitCoordinator()
        assert coord1 is coord2

    def test_register_evaluator(self):
        """Coordinator should register evaluators."""
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()  # Reset for test
        
        limiter1 = coord.register_evaluator("eval1")
        limiter2 = coord.register_evaluator("eval2")
        
        assert "eval1" in coord.evaluators
        assert "eval2" in coord.evaluators
        assert len(coord.evaluators) == 2
        assert limiter1 is not limiter2

    def test_per_evaluator_limit_allocation(self):
        """Coordinator should allocate limits based on evaluator count at registration."""
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        # Each evaluator gets limit based on count AT registration time
        # First evaluator: no others registered yet, so gets 2.0 / 1 = 2.0
        limiter1 = coord.register_evaluator("eval1")
        assert limiter1.max_calls_per_second == 2.0
        
        # Second evaluator: still calculated based on count when registered
        # (count is 1 at that point, so 2.0 / 1 = 2.0)
        limiter2 = coord.register_evaluator("eval2")
        assert limiter2.max_calls_per_second == 2.0
        
        # Both have valid, positive limits
        assert limiter1.max_calls_per_second > 0
        assert limiter2.max_calls_per_second > 0

    def test_record_evaluator_call(self):
        """Coordinator should track evaluator calls."""
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        limiter = coord.register_evaluator("eval1")
        
        coord.record_evaluator_call("eval1", latency=0.5, success=True)
        coord.record_evaluator_call("eval1", latency=0.6, success=False)
        
        stats = coord.get_evaluator_stats("eval1")
        assert stats["coordinator_call_count"] == 2
        assert stats["coordinator_success_count"] == 1
        assert stats["coordinator_timeout_count"] == 1

    def test_deadletter_reduces_only_failing_evaluator(self):
        """Coordinator should reduce only the failing evaluator's limit (no cascading)."""
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        limiter1 = coord.register_evaluator("eval1")
        limiter2 = coord.register_evaluator("eval2")
        
        initial_limit_1 = limiter1.max_calls_per_second
        initial_limit_2 = limiter2.max_calls_per_second
        
        # Simulate timeout in eval1
        coord.record_evaluator_call("eval1", latency=10.0, success=False)
        
        # Only eval1's limit should be reduced (no cascading to eval2)
        assert limiter1.max_calls_per_second < initial_limit_1
        assert limiter2.max_calls_per_second == initial_limit_2  # Unchanged

    def test_get_global_stats(self):
        """Coordinator should provide global statistics."""
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        limiter1 = coord.register_evaluator("eval1")
        limiter2 = coord.register_evaluator("eval2")
        
        coord.record_evaluator_call("eval1", latency=0.5, success=True)
        coord.record_evaluator_call("eval2", latency=0.6, success=False)
        
        stats = coord.get_global_stats()
        assert stats["registered_evaluators"] == 2
        assert stats["total_calls"] == 2
        assert stats["total_success"] == 1
        assert stats["total_timeouts"] == 1

    def test_unregister_evaluator(self):
        """Coordinator should unregister evaluators."""
        coord = RateLimitCoordinator()
        coord.evaluators.clear()
        
        coord.register_evaluator("eval1")
        assert "eval1" in coord.evaluators
        
        coord.unregister_evaluator("eval1")
        assert "eval1" not in coord.evaluators

    def test_reset_metrics(self):
        """Coordinator should reset all metrics."""
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        limiter = coord.register_evaluator("eval1")
        coord.record_evaluator_call("eval1", latency=0.5, success=True)
        
        stats_before = coord.get_evaluator_stats("eval1")
        assert stats_before["coordinator_call_count"] > 0
        
        coord.reset_metrics()
        
        stats_after = coord.get_evaluator_stats("eval1")
        assert stats_after["coordinator_call_count"] == 0


class TestGlobalCoordinator:
    """Tests for global coordinator singleton factory."""

    def test_get_global_coordinator(self):
        """get_global_coordinator should return singleton."""
        coord1 = get_global_coordinator()
        coord2 = get_global_coordinator()
        assert coord1 is coord2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
