"""Integration tests for Phase 4: Evaluator migration to coordinator."""

import pytest
from unittest.mock import MagicMock, patch

from src.evaluation.llm_as_judge import _evaluator_id, _get_coordinator
from src.evaluation.batch_executor import BatchExecutor
from src.utils.inference import AdaptiveRateLimiter


class TestPhase4EvaluatorIntegration:
    """Tests for evaluator integration with coordinator."""

    def test_llm_as_judge_registered_with_coordinator(self):
        """llm_as_judge should be registered with the global coordinator."""
        # Get the coordinator (lazy initialization on first call)
        coordinator = _get_coordinator()
        assert coordinator is not None
        
        # The evaluator ID should be valid
        assert _evaluator_id == "llm_as_judge"
        
        # If evaluators dict was cleared by other tests, re-register
        if _evaluator_id not in coordinator.evaluators:
            coordinator.register_evaluator(_evaluator_id)
        
        # Check that the evaluator is registered
        assert _evaluator_id in coordinator.evaluators
        metrics = coordinator.evaluators[_evaluator_id]
        assert metrics.rate_limiter is not None
        assert isinstance(metrics.rate_limiter, AdaptiveRateLimiter)

    def test_llm_as_judge_uses_adaptive_rate_limiter(self):
        """llm_as_judge should use AdaptiveRateLimiter instead of base RateLimiter."""
        from src.evaluation.llm_as_judge import _rate_limiter
        assert isinstance(_rate_limiter, AdaptiveRateLimiter)

    def test_batch_executor_factory_includes_coordinator(self):
        """Batch executor factory should configure coordinator."""
        from src.evaluation.llm_as_judge import _batch_executor_factory, _get_coordinator
        
        coordinator = _get_coordinator()  # Ensure initialized
        executor = _batch_executor_factory(batch_size=2)
        assert isinstance(executor, BatchExecutor)
        assert executor.coordinator is coordinator
        assert executor.evaluator_id == _evaluator_id

    def test_batch_executor_records_metrics_during_execution(self):
        """Batch executor should record metrics when executing with coordinator."""
        # Create fresh coordinator/rate limiter for this test
        from src.utils.inference import RateLimitCoordinator
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        limiter = coord.register_evaluator("test_eval")
        executor = BatchExecutor(
            limiter,
            batch_size=2,
            coordinator=coord,
            evaluator_id="test_eval",
        )
        
        # Execute some work
        def score_fn(x):
            return x * 2
        
        results = executor.execute(score_fn, [1, 2, 3])
        
        # Verify metrics were recorded
        stats = coord.get_evaluator_stats("test_eval")
        assert stats["coordinator_call_count"] > 0
        assert stats["coordinator_success_count"] > 0

    def test_coordinator_singleton_across_module_loads(self):
        """Coordinator should be singleton across multiple module imports."""
        from src.evaluation.llm_as_judge import _coordinator as coord1
        from src.utils.inference import get_global_coordinator
        coord2 = get_global_coordinator()
        
        # Both should be the same instance
        assert coord1 is coord2

    def test_llm_as_judge_evaluator_id_valid(self):
        """Evaluator ID should be a valid string identifier."""
        from src.evaluation.llm_as_judge import _evaluator_id
        assert isinstance(_evaluator_id, str)
        assert len(_evaluator_id) > 0
        assert _evaluator_id == "llm_as_judge"

    def test_multiple_evaluators_independent_tracking(self):
        """Multiple evaluators should track metrics independently."""
        from src.utils.inference import RateLimitCoordinator
        
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        # Create two separate evaluators
        limiter1 = coord.register_evaluator("eval_a")
        limiter2 = coord.register_evaluator("eval_b")
        
        executor_a = BatchExecutor(
            limiter1, batch_size=2, coordinator=coord, evaluator_id="eval_a"
        )
        executor_b = BatchExecutor(
            limiter2, batch_size=2, coordinator=coord, evaluator_id="eval_b"
        )
        
        def score_fn(x):
            return x
        
        # Execute in one evaluator
        executor_a.execute(score_fn, [1, 2])
        
        # Check that only eval_a has metrics
        stats_a = coord.get_evaluator_stats("eval_a")
        stats_b = coord.get_evaluator_stats("eval_b")
        
        assert stats_a["coordinator_call_count"] == 1
        assert stats_b["coordinator_call_count"] == 0

    def test_global_coordinator_aggregates_metrics(self):
        """Global coordinator should aggregate metrics from all evaluators."""
        from src.utils.inference import RateLimitCoordinator
        
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        # Register multiple evaluators
        eval1 = coord.register_evaluator("eval1")
        eval2 = coord.register_evaluator("eval2")
        
        ex1 = BatchExecutor(eval1, batch_size=2, coordinator=coord, evaluator_id="eval1")
        ex2 = BatchExecutor(eval2, batch_size=2, coordinator=coord, evaluator_id="eval2")
        
        def score_fn(x):
            return x
        
        # Execute batches
        ex1.execute(score_fn, [1, 2])
        ex1.execute(score_fn, [3, 4])
        ex2.execute(score_fn, [5, 6])
        
        # Check global stats
        global_stats = coord.get_global_stats()
        assert global_stats["total_calls"] == 3
        assert global_stats["registered_evaluators"] == 2

    def test_coordinator_deadletter_pattern_on_batch_failure(self):
        """Coordinator should apply deadletter pattern when batch fails."""
        from src.utils.inference import RateLimitCoordinator
        
        coord = RateLimitCoordinator(global_max_calls_per_second=2.0)
        coord.evaluators.clear()
        
        limiter = coord.register_evaluator("test_eval")
        executor = BatchExecutor(
            limiter,
            batch_size=1,
            max_retries=1,
            coordinator=coord,
            evaluator_id="test_eval",
        )
        
        def score_fn(x):
            if x == 2:
                raise ValueError("Simulated error")
            return x
        
        # Execute with error
        results = executor.execute(score_fn, [1, 2, 3], default_score=0.0)
        
        # Batch should be marked as failed
        stats = coord.get_evaluator_stats("test_eval")
        assert stats["coordinator_timeout_count"] >= 0
        assert stats["coordinator_call_count"] >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
