"""Coordinator for per-evaluator rate limit tracking and adaptive tuning."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import ClassVar

from src.utils.inference.rate_limiter import AdaptiveRateLimiter


@dataclass
class EvaluatorMetrics:
    rate_limiter: AdaptiveRateLimiter
    coordinator_call_count: int = 0
    coordinator_success_count: int = 0
    coordinator_timeout_count: int = 0


class RateLimitCoordinator:
    """Singleton coordinator: tracks per-evaluator call metrics and rate limiters.

    One call is recorded per BatchExecutor.execute() invocation, NOT per internal chunk.
    Success = zero items exhausted retries; failure/timeout = at least one did.
    """

    _instance: ClassVar[RateLimitCoordinator | None] = None
    _init_lock: ClassVar[threading.Lock] = threading.Lock()

    def __new__(cls, global_max_calls_per_second: float = 1.0) -> RateLimitCoordinator:
        with cls._init_lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._initialized = False
                cls._instance = instance
        return cls._instance

    def __init__(self, global_max_calls_per_second: float = 1.0) -> None:
        if self._initialized:
            self.global_max_calls_per_second = global_max_calls_per_second
            return
        self.global_max_calls_per_second = global_max_calls_per_second
        self.evaluators: dict[str, EvaluatorMetrics] = {}
        self._lock = threading.Lock()
        self._initialized = True

    def register_evaluator(
        self,
        evaluator_id: str,
        rate_limiter: AdaptiveRateLimiter | None = None,
    ) -> AdaptiveRateLimiter:
        """Register an evaluator and return its AdaptiveRateLimiter.

        Args:
            evaluator_id: Unique name for this evaluator.
            rate_limiter: Existing limiter to reuse (e.g. a module-level one).
                          If None, a new AdaptiveRateLimiter is created with
                          max_calls_per_second = global_max_calls_per_second.
        """
        if rate_limiter is None:
            rate_limiter = AdaptiveRateLimiter(max_calls_per_second=self.global_max_calls_per_second)
        with self._lock:
            self.evaluators[evaluator_id] = EvaluatorMetrics(rate_limiter=rate_limiter)
        return rate_limiter

    def record_evaluator_call(
        self,
        evaluator_id: str,
        latency: float,
        success: bool,
        is_rate_limit: bool = False,
    ) -> None:
        """Record the outcome of one BatchExecutor.execute() call."""
        with self._lock:
            metrics = self.evaluators[evaluator_id]
        metrics.coordinator_call_count += 1
        if success:
            metrics.coordinator_success_count += 1
        else:
            metrics.coordinator_timeout_count += 1
        metrics.rate_limiter.record_call_latency(latency, success=success, is_rate_limit=is_rate_limit)

    def get_evaluator_stats(self, evaluator_id: str) -> dict:
        """Return coordinator-level counters + limiter stats for an evaluator."""
        with self._lock:
            metrics = self.evaluators[evaluator_id]
        return {
            "coordinator_call_count": metrics.coordinator_call_count,
            "coordinator_success_count": metrics.coordinator_success_count,
            "coordinator_timeout_count": metrics.coordinator_timeout_count,
            "limiter_stats": metrics.rate_limiter.get_stats(),
        }

    def get_global_stats(self) -> dict:
        """Aggregate stats across all registered evaluators."""
        with self._lock:
            evaluators = dict(self.evaluators)
        total_calls = sum(m.coordinator_call_count for m in evaluators.values())
        total_success = sum(m.coordinator_success_count for m in evaluators.values())
        total_timeouts = sum(m.coordinator_timeout_count for m in evaluators.values())
        return {
            "registered_evaluators": len(evaluators),
            "total_calls": total_calls,
            "total_success": total_success,
            "total_timeouts": total_timeouts,
        }

    def unregister_evaluator(self, evaluator_id: str) -> None:
        with self._lock:
            self.evaluators.pop(evaluator_id, None)

    def reset_metrics(self) -> None:
        """Reset only coordinator-level counters (NOT the limiter's internal stats)."""
        with self._lock:
            for metrics in self.evaluators.values():
                metrics.coordinator_call_count = 0
                metrics.coordinator_success_count = 0
                metrics.coordinator_timeout_count = 0


_global_coordinator: RateLimitCoordinator | None = None
_global_coordinator_lock = threading.Lock()


def get_global_coordinator() -> RateLimitCoordinator:
    global _global_coordinator
    with _global_coordinator_lock:
        if _global_coordinator is None:
            _global_coordinator = RateLimitCoordinator()
    return _global_coordinator
