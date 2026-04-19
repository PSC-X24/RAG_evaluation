"""Global rate limit coordinator for managing multiple concurrent evaluators.

This module provides a singleton RateLimitCoordinator that:
1. Maintains registry of active evaluators and their rate limiters
2. Tracks throughput/failure rates per evaluator
3. Computes globally safe rate limits (prevents any single evaluator from overwhelming the API)
4. Implements deadletter pattern: if evaluator times out, temporarily reduce global limits
5. Provides telemetry for monitoring and tuning
"""

import threading
from dataclasses import dataclass, field
from typing import Dict, Optional
from src.utils.inference.rate_limiter import AdaptiveRateLimiter


@dataclass
class EvaluatorMetrics:
    """Metrics for a single registered evaluator."""
    evaluator_id: str
    rate_limiter: AdaptiveRateLimiter
    call_count: int = 0
    timeout_count: int = 0
    success_count: int = 0
    last_timeout_time: float = 0.0
    active: bool = True
    
    def is_in_failure_mode(self) -> bool:
        """Check if evaluator is experiencing failures (>10% timeout rate)."""
        if self.call_count == 0:
            return False
        return (self.timeout_count / self.call_count) > 0.1


class RateLimitCoordinator:
    """Global coordinator for managing rate limits across multiple evaluators.
    
    Maintains system-wide rate limiting to prevent any single evaluator from
    overloading the API. Uses adaptive tuning based on observed performance.
    
    LOCK HIERARCHY (prevents deadlock):
    - RateLimitCoordinator holds outer lock (self.lock)
    - Never call AdaptiveRateLimiter methods that acquire locks while holding coordinator.lock
    - Safe methods (read-only, no lock acquisition): call_count, success_count, total_latency, max_calls_per_second fields
    - Unsafe methods (acquire inner lock): record_call_latency(), _adjust_limits(), get_stats()
    
    Example:
        coordinator = RateLimitCoordinator(global_max_calls_per_second=2.0)
        
        # Register each evaluator
        limiter1 = coordinator.register_evaluator("llm_judge_1")
        limiter2 = coordinator.register_evaluator("ragas_evaluator_1")
        
        # Use limiters in batch operations
        limiter1.wait_for_batch(5)
        
        # Record outcomes for adaptive tuning
        limiter1.record_call_latency(1.5, success=True)
        
        # Query metrics
        stats = coordinator.get_global_stats()
    """
    
    _instance: Optional['RateLimitCoordinator'] = None
    _instance_lock = threading.Lock()
    
    def __new__(cls, *args, **kwargs):
        """Singleton pattern: only one coordinator per process."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        global_max_calls_per_second: float = 2.0,
        min_calls_per_second: float = 0.1,
        learning_rate: float = 0.1,
        debug: bool = False,
    ):
        """Initialize coordinator (singleton).
        
        Args:
            global_max_calls_per_second: Maximum API calls across all evaluators
            min_calls_per_second: Minimum individual evaluator limit
            learning_rate: Tuning aggressiveness (0.1 = gradual)
            debug: Enable debug logging
        
        NOTE: Parameter explosion (12+ tuning knobs across coordinator + limiter).
        FutureWork: Refactor to use configuration objects to reduce parameters:
          - AdaptiveRateLimiterConfig(learning_rate, min/max bounds, efficiency thresholds)
          - CoordinatorConfig(global_limit, coordinator_settings)
        This would reduce parameters from 12+ scalars to 2 config objects.
        See COMPREHENSIVE_DOCUMENTATION.md § Improvement Plan for details.
        """
        # Only initialize once (singleton)
        if hasattr(self, '_initialized'):
            return
        
        self.global_max_calls_per_second = global_max_calls_per_second
        self.min_calls_per_second = min_calls_per_second
        self.learning_rate = learning_rate
        self.debug = debug
        self.lock = threading.Lock()
        
        self.evaluators: Dict[str, EvaluatorMetrics] = {}
        self.next_evaluator_id = 0
        self._initialized = True
    
    def register_evaluator(self, name: Optional[str] = None) -> AdaptiveRateLimiter:
        """Register a new evaluator and return its rate limiter.
        
        Args:
            name: Optional name for the evaluator (auto-generated if not provided)
        
        Returns:
            AdaptiveRateLimiter instance for use by this evaluator
        """
        with self.lock:
            if name is None:
                name = f"evaluator_{self.next_evaluator_id}"
                self.next_evaluator_id += 1
            
            # Compute per-evaluator limit inline (don't call _get_per_evaluator_limit - lock already held)
            num_evaluators = max(1, len(self.evaluators))
            per_eval_limit = self.global_max_calls_per_second / num_evaluators
            
            # Create adaptive limiter with safe defaults
            limiter = AdaptiveRateLimiter(
                max_calls_per_second=per_eval_limit,
                debug=self.debug,
                learning_rate=self.learning_rate,
                min_calls_per_second=self.min_calls_per_second,
                max_calls_per_second_cap=self.global_max_calls_per_second,
            )
            
            # Register in coordinator
            metrics = EvaluatorMetrics(
                evaluator_id=name,
                rate_limiter=limiter,
            )
            self.evaluators[name] = metrics
            
            if self.debug:
                print(f"[RateLimitCoordinator] Registered evaluator: {name}")
            
            return limiter
    
    def unregister_evaluator(self, name: str) -> None:
        """Unregister an evaluator (cleanup after completion).
        
        Args:
            name: Evaluator ID to unregister
        """
        with self.lock:
            if name in self.evaluators:
                del self.evaluators[name]
                if self.debug:
                    print(f"[RateLimitCoordinator] Unregistered evaluator: {name}")
    
    def record_evaluator_call(
        self,
        evaluator_id: str,
        latency: float,
        success: bool = True,
    ) -> None:
        """Record API call outcome for an evaluator.
        
        Args:
            evaluator_id: ID of evaluator that made the call
            latency: Time taken for the call (seconds)
            success: Whether call succeeded or timed out
        """
        with self.lock:
            if evaluator_id not in self.evaluators:
                return
            
            metrics = self.evaluators[evaluator_id]
            metrics.call_count += 1
            
            if success:
                metrics.success_count += 1
            else:
                metrics.timeout_count += 1
                import time
                metrics.last_timeout_time = time.time()
                
                # Apply deadletter pattern: reduce global limits after timeout
                self._handle_timeout(evaluator_id)
            
            # Record in limiter for adaptive tuning
            metrics.rate_limiter.record_call_latency(latency, success)
    
    def _handle_timeout(self, evaluator_id: str) -> None:
        """Handle timeout from an evaluator: reduce only that evaluator's limit.
        
        Called with lock held.
        
        NOTE: Only reduces the failing evaluator's limit to prevent cascading failures
        across the system. Each evaluator's timeout is isolated.
        """
        if evaluator_id in self.evaluators:
            metrics = self.evaluators[evaluator_id]
            old_limit = metrics.rate_limiter.max_calls_per_second
            # Reduce only this evaluator's limit by 20%
            metrics.rate_limiter.max_calls_per_second *= 0.8
            metrics.rate_limiter.max_calls_per_second = max(
                self.min_calls_per_second,
                metrics.rate_limiter.max_calls_per_second,
            )
            if self.debug:
                print(f"[RateLimitCoordinator] Timeout in {evaluator_id}: "
                      f"reducing limit from {old_limit:.2f} to {metrics.rate_limiter.max_calls_per_second:.2f}")
    
    def _get_per_evaluator_limit(self) -> float:
        """Compute safe per-evaluator limit based on registered count."""
        with self.lock:
            # Divide global limit evenly, with minimum of 1 evaluator
            num_evaluators = max(1, len(self.evaluators))
            return self.global_max_calls_per_second / num_evaluators
    
    def _compute_efficiency(self, metrics: EvaluatorMetrics) -> float:
        """Compute efficiency ratio (actual throughput / theoretical throughput).
        
        Called with lock already held. Uses only read-only access to limiter state.
        
        Args:
            metrics: Evaluator metrics object
        
        Returns:
            Efficiency ratio (0.0-1.0+). >1.0 indicates better than theoretical performance
            (possible with parallelism where multiple concurrent calls complete faster).
        """
        if metrics.rate_limiter.call_count == 0 or metrics.rate_limiter.total_latency == 0.0:
            return 1.0
        actual = metrics.rate_limiter.success_count / max(0.001, metrics.rate_limiter.total_latency)
        theoretical = metrics.rate_limiter.max_calls_per_second
        return actual / max(0.001, theoretical)
    
    def get_evaluator_stats(self, evaluator_id: str) -> Optional[dict]:
        """Get statistics for a specific evaluator.
        
        Args:
            evaluator_id: ID of evaluator
        
        Returns:
            Dict with metrics or None if not found
        """
        with self.lock:
            if evaluator_id not in self.evaluators:
                return None
            
            metrics = self.evaluators[evaluator_id]
            
            # Don't call get_stats() (would cause deadlock with lock held)
            # Instead, get stats directly with coordinator metrics
            limiter_stats = {
                "call_count": metrics.rate_limiter.call_count,
                "success_count": metrics.rate_limiter.success_count,
                "failure_count": metrics.rate_limiter.failure_count,
                "timeout_count": metrics.rate_limiter.timeout_count,
                "avg_latency": (
                    metrics.rate_limiter.total_latency / max(1, metrics.rate_limiter.call_count)
                    if metrics.rate_limiter.call_count > 0 else 0.0
                ),
                "ema_latency": metrics.rate_limiter.ema_latency,
                "success_rate": (
                    metrics.rate_limiter.success_count / max(1, metrics.rate_limiter.call_count)
                    if metrics.rate_limiter.call_count > 0 else 0.0
                ),
                "current_limit": metrics.rate_limiter.max_calls_per_second,
            }
            
            # Compute efficiency using extracted method
            efficiency = self._compute_efficiency(metrics)
            
            return {
                "evaluator_id": evaluator_id,
                "coordinator_call_count": metrics.call_count,
                "coordinator_timeout_count": metrics.timeout_count,
                "coordinator_success_count": metrics.success_count,
                "in_failure_mode": metrics.is_in_failure_mode(),
                "limiter_stats": limiter_stats,
                "efficiency": efficiency,
            }
    
    def get_global_stats(self) -> dict:
        """Get system-wide statistics.
        
        Returns:
            Dict with global metrics across all evaluators
        """
        with self.lock:
            total_calls = sum(m.call_count for m in self.evaluators.values())
            total_timeouts = sum(m.timeout_count for m in self.evaluators.values())
            total_success = sum(m.success_count for m in self.evaluators.values())
            evaluators_in_failure = sum(
                1 for m in self.evaluators.values()
                if m.is_in_failure_mode()
            )
            
            # Compute average efficiency using extracted method
            efficiencies = [self._compute_efficiency(metrics) for metrics in self.evaluators.values()]
            avg_efficiency = sum(efficiencies) / max(1, len(efficiencies))
            
            return {
                "registered_evaluators": len(self.evaluators),
                "evaluators_in_failure_mode": evaluators_in_failure,
                "total_calls": total_calls,
                "total_timeouts": total_timeouts,
                "total_success": total_success,
                "global_max_calls_per_second": self.global_max_calls_per_second,
                "average_efficiency": avg_efficiency,
            }
    
    def reset_metrics(self) -> None:
        """Reset all metrics (for testing/cleanup)."""
        with self.lock:
            for metrics in self.evaluators.values():
                metrics.call_count = 0
                metrics.timeout_count = 0
                metrics.success_count = 0
                metrics.rate_limiter.call_count = 0
                metrics.rate_limiter.total_latency = 0.0
                metrics.rate_limiter.success_count = 0
                metrics.rate_limiter.failure_count = 0
                metrics.rate_limiter.timeout_count = 0


# Global singleton instance
_global_coordinator: Optional[RateLimitCoordinator] = None


def get_global_coordinator(
    global_max_calls_per_second: float = 2.0,
    debug: bool = False,
) -> RateLimitCoordinator:
    """Get or create global coordinator singleton.
    
    Args:
        global_max_calls_per_second: Max API calls across all evaluators
        debug: Enable debug logging
    
    Returns:
        Global RateLimitCoordinator instance
    """
    global _global_coordinator
    if _global_coordinator is None:
        _global_coordinator = RateLimitCoordinator(
            global_max_calls_per_second=global_max_calls_per_second,
            debug=debug,
        )
    return _global_coordinator
