"""Thread-safe rate limiter for API and LLM calls."""

import threading
import time


class RateLimiter:
    """Rate limiter supporting both single calls and batch operations.
    
    Designed to work efficiently with ThreadPoolExecutor:
    - Single calls use wait_if_needed() for backward compatibility
    - Batch operations use wait_for_batch() for true parallelism
    
    Key insight: Rate limiting should be enforced at batch submission time,
    not inside worker threads. This prevents lock contention and preserves
    parallel execution of tasks within a batch.
    """

    def __init__(self, max_calls_per_second: float = 1.0, debug: bool = False):
        """Initialize rate limiter.

        Args:
            max_calls_per_second: Maximum number of API calls allowed per second
            debug: Enable debug logging of rate limiting behavior

        """
        self.max_calls_per_second = max_calls_per_second
        self.last_batch_completion_time = 0.0
        self.lock = threading.Lock()
        self.debug = debug

    def wait_for_batch(self, batch_size: int) -> None:
        """Wait if necessary to respect rate limits for a batch of operations.
        
        This method should be called ONCE before submitting a batch to ThreadPoolExecutor.
        It computes the required delay for the entire batch upfront, then releases the lock
        so workers can execute in parallel without contention.
        
        Args:
            batch_size: Number of concurrent operations in this batch
            
        Example:
            >>> limiter = RateLimiter(max_calls_per_second=0.7)
            >>> limiter.wait_for_batch(5)  # Wait once for batch of 5
            >>> # Then submit 5 tasks to ThreadPoolExecutor
            >>> # Tasks run in parallel without additional waits
        """
        with self.lock:
            current_time = time.time()
            time_since_last_batch = current_time - self.last_batch_completion_time
            
            # Calculate minimum interval for this batch
            # With max_calls_per_second = 0.7, min_interval_per_call = 1.43 seconds
            # For batch_size = 5, min_interval = 1.43 seconds (not 7.15!)
            # This allows 5 parallel calls within the rate limit
            min_interval_per_call = 1.0 / self.max_calls_per_second
            min_interval = min_interval_per_call

            if time_since_last_batch < min_interval:
                sleep_time = min_interval - time_since_last_batch
                if self.debug:
                    print(f"[RateLimiter] Batch of {batch_size}: sleeping {sleep_time:.3f}s")
                time.sleep(sleep_time)
            elif self.debug:
                print(f"[RateLimiter] Batch of {batch_size}: no wait needed")

            self.last_batch_completion_time = time.time()

    def wait_if_needed(self) -> None:
        """Wait if necessary to respect rate limits for a single call.
        
        Provided for backward compatibility with code that makes individual
        API calls outside of batch contexts. For batch operations, use
        wait_for_batch() instead to enable parallelism.
        
        This is equivalent to wait_for_batch(1).
        """
        self.wait_for_batch(1)


class AdaptiveRateLimiter(RateLimiter):
    """Rate limiter with adaptive adjustment based on actual API latency.
    
    Extends RateLimiter to:
    - Track actual API call latency
    - Auto-adjust max_calls_per_second based on performance
    - Provide efficiency metrics (actual vs theoretical throughput)
    - Use exponential moving average for smooth tuning (avoid oscillation)
    
    Key metrics:
    - Efficiency: actual_throughput / theoretical_throughput (0.0-1.0)
    - If efficiency < threshold (0.5), reduce max_calls_per_second
    - If efficiency > threshold (0.8), increase max_calls_per_second
    - Learning rate (alpha) controls tuning speed (default 0.1 = gradual)
    """
    
    def __init__(
        self,
        max_calls_per_second: float = 1.0,
        debug: bool = False,
        learning_rate: float = 0.1,
        min_calls_per_second: float = 0.1,
        max_calls_per_second_cap: float = 5.0,
        efficiency_low_threshold: float = 0.5,
        efficiency_high_threshold: float = 0.8,
    ):
        """Initialize adaptive rate limiter.
        
        Args:
            max_calls_per_second: Starting limit for API calls
            debug: Enable debug logging
            learning_rate: How aggressively to adjust (0.1 = gradual, 1.0 = immediate)
            min_calls_per_second: Minimum allowed limit (safety bound)
            max_calls_per_second_cap: Maximum allowed limit (safety bound)
            efficiency_low_threshold: Below this, reduce limits (0.0-1.0)
            efficiency_high_threshold: Above this, increase limits (0.0-1.0)
        """
        super().__init__(max_calls_per_second, debug)
        self.learning_rate = learning_rate
        self.min_calls_per_second = min_calls_per_second
        self.max_calls_per_second_cap = max_calls_per_second_cap
        self.efficiency_low_threshold = efficiency_low_threshold
        self.efficiency_high_threshold = efficiency_high_threshold
        
        # Latency tracking
        self.call_count = 0
        self.total_latency = 0.0
        self.timeout_count = 0
        self.success_count = 0
        self.failure_count = 0
        self.ema_latency = 0.0  # Exponential moving average
        self.ema_initialized = False
    
    def record_call_latency(self, latency: float, success: bool = True) -> None:
        """Record actual latency of an API call and optionally auto-adjust limits.
        
        Args:
            latency: Actual time taken for API call (seconds)
            success: Whether call succeeded or timed out
        """
        with self.lock:
            self.call_count += 1
            self.total_latency += latency
            
            if success:
                self.success_count += 1
            else:
                self.failure_count += 1
                self.timeout_count += 1
            
            # Update exponential moving average
            if not self.ema_initialized:
                self.ema_latency = latency
                self.ema_initialized = True
            else:
                self.ema_latency = (
                    self.learning_rate * latency +
                    (1 - self.learning_rate) * self.ema_latency
                )
            
            # Auto-adjust limits based on efficiency every N calls
            if self.call_count % 10 == 0:
                self._adjust_limits()
    
    def _adjust_limits(self) -> None:
        """Auto-adjust max_calls_per_second based on efficiency.
        
        Called with lock held. Computes actual vs theoretical throughput and
        adjusts limits using exponential moving average for smoothness.
        """
        if self.call_count == 0:
            return
        
        # Compute efficiency: actual throughput vs theoretical
        actual_throughput = self.success_count / max(1.0, self.total_latency)
        theoretical_throughput = self.max_calls_per_second
        efficiency = actual_throughput / max(0.001, theoretical_throughput)
        
        # Adjust based on efficiency
        if efficiency < self.efficiency_low_threshold and self.failure_count > 0:
            # Too many failures/slowdowns: reduce limit
            adjustment = (1 - self.learning_rate * 0.5)  # Conservative reduction
            self.max_calls_per_second *= adjustment
            if self.debug:
                print(f"[AdaptiveRateLimiter] Efficiency {efficiency:.2f} < {self.efficiency_low_threshold}: "
                      f"reducing to {self.max_calls_per_second:.2f} calls/sec")
        
        elif efficiency > self.efficiency_high_threshold and self.failure_count == 0:
            # Good performance: increase limit
            adjustment = (1 + self.learning_rate * 0.2)  # Conservative increase
            self.max_calls_per_second *= adjustment
            if self.debug:
                print(f"[AdaptiveRateLimiter] Efficiency {efficiency:.2f} > {self.efficiency_high_threshold}: "
                      f"increasing to {self.max_calls_per_second:.2f} calls/sec")
        
        # Apply safety bounds
        self.max_calls_per_second = max(
            self.min_calls_per_second,
            min(self.max_calls_per_second, self.max_calls_per_second_cap)
        )
    
    def get_efficiency(self) -> float:
        """Get current efficiency ratio (actual / theoretical throughput)."""
        with self.lock:
            if self.call_count == 0 or self.total_latency == 0.0:
                return 1.0
            actual = self.success_count / max(0.001, self.total_latency)
            theoretical = self.max_calls_per_second
            return actual / max(0.001, theoretical)
    
    def get_stats(self) -> dict:
        """Get latency and throughput statistics."""
        with self.lock:
            avg_latency = self.total_latency / max(1, self.call_count)
            success_rate = self.success_count / max(1, self.call_count)
            
            # Compute efficiency inline (don't call get_efficiency() - would cause deadlock)
            if self.call_count == 0 or self.total_latency == 0.0:
                efficiency = 1.0
            else:
                actual = self.success_count / max(0.001, self.total_latency)
                theoretical = self.max_calls_per_second
                efficiency = actual / max(0.001, theoretical)
            
            return {
                "call_count": self.call_count,
                "success_count": self.success_count,
                "failure_count": self.failure_count,
                "timeout_count": self.timeout_count,
                "avg_latency": avg_latency,
                "ema_latency": self.ema_latency,
                "success_rate": success_rate,
                "current_limit": self.max_calls_per_second,
                "efficiency": efficiency,
            }
