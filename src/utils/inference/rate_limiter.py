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

        Uses a reservation pattern: the next completion timestamp is committed inside the
        lock before sleeping, so concurrent callers serialize correctly without holding the
        lock during the sleep.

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
            time_since_last = current_time - self.last_batch_completion_time
            # batch_size calls each consume 1/max_calls_per_second of the rate budget.
            min_interval = batch_size / self.max_calls_per_second
            if time_since_last < min_interval:
                sleep_time = min_interval - time_since_last
                # Reserve the slot: set timestamp = now + sleep_time BEFORE releasing lock.
                # Next caller sees this and correctly waits after us, not overlapping.
                self.last_batch_completion_time = current_time + sleep_time
            else:
                sleep_time = 0.0
                self.last_batch_completion_time = current_time
            if self.debug:
                if sleep_time > 0:
                    print(f"[RateLimiter] Batch of {batch_size}: sleeping {sleep_time:.3f}s")
                else:
                    print(f"[RateLimiter] Batch of {batch_size}: no wait needed")
        # Sleep OUTSIDE the lock
        if sleep_time > 0:
            time.sleep(sleep_time)

    def wait_if_needed(self) -> None:
        """Wait if necessary to respect rate limits for a single call.

        Provided for backward compatibility with code that makes individual
        API calls outside of batch contexts. For batch operations, use
        wait_for_batch() instead to enable parallelism.

        This is equivalent to wait_for_batch(1).
        """
        self.wait_for_batch(1)


class AdaptiveRateLimiter(RateLimiter):
    """RateLimiter that auto-adjusts max_calls_per_second based on observed efficiency.

    Uses an EMA of call latency and success rate to detect degraded performance
    (high failure rate / latency) and reduce the rate aggressively when a
    rate-limit error is detected (Azure 429 pattern).
    """

    def __init__(
        self,
        max_calls_per_second: float = 1.0,
        min_calls_per_second: float = 0.1,
        max_calls_per_second_cap: float = 10.0,
        learning_rate: float = 0.1,
        efficiency_low_threshold: float = 0.5,
        efficiency_high_threshold: float = 0.9,
        debug: bool = False,
    ) -> None:
        super().__init__(max_calls_per_second=max_calls_per_second, debug=debug)
        self.min_calls_per_second = min_calls_per_second
        self.max_calls_per_second_cap = max_calls_per_second_cap
        self.learning_rate = learning_rate
        self.efficiency_low_threshold = efficiency_low_threshold
        self.efficiency_high_threshold = efficiency_high_threshold
        # Stats (protected by inherited self.lock)
        self.call_count: int = 0
        self.success_count: int = 0
        self.failure_count: int = 0
        self.timeout_count: int = 0
        self._total_latency: float = 0.0
        self.ema_latency: float = 0.0
        self._ema_initialized: bool = False

    def record_call_latency(self, latency: float, success: bool, is_rate_limit: bool = False) -> None:
        """Record outcome of a call and optionally auto-adjust the rate.

        Args:
            latency: Wall-clock duration of the call/batch in seconds.
            success: True if no exceptions exhausted retries.
            is_rate_limit: True if the failure was an Azure 429 / throttle error.
                           Triggers an aggressive x0.5 rate reduction.
        """
        with self.lock:
            self.call_count += 1
            if success:
                self.success_count += 1
            else:
                self.failure_count += 1
                self.timeout_count += 1  # treat all failures as timeouts

            self._total_latency += latency
            if not self._ema_initialized:
                self.ema_latency = latency
                self._ema_initialized = True
            else:
                self.ema_latency = self.learning_rate * latency + (1 - self.learning_rate) * self.ema_latency

            # Azure 429: aggressive immediate reduction
            if is_rate_limit:
                self.max_calls_per_second = max(
                    self.min_calls_per_second,
                    self.max_calls_per_second * 0.5,
                )
                return

            # Smooth efficiency-based tuning
            efficiency = self.success_count / self.call_count
            if efficiency < self.efficiency_low_threshold:
                self.max_calls_per_second = max(
                    self.min_calls_per_second,
                    self.max_calls_per_second * (1 - self.learning_rate * 0.1),
                )
            elif efficiency > self.efficiency_high_threshold:
                self.max_calls_per_second = min(
                    self.max_calls_per_second_cap,
                    self.max_calls_per_second * (1 + self.learning_rate * 0.05),
                )

    def get_stats(self) -> dict:
        with self.lock:
            avg_latency = self._total_latency / self.call_count if self.call_count > 0 else 0.0
            success_rate = self.success_count / self.call_count if self.call_count > 0 else 0.0
            return {
                "call_count": self.call_count,
                "success_count": self.success_count,
                "failure_count": self.failure_count,
                "timeout_count": self.timeout_count,
                "avg_latency": avg_latency,
                "ema_latency": self.ema_latency,
                "success_rate": success_rate,
            }
