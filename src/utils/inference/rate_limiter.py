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
            # For batch_size = 5, min_interval = 7.15 seconds (multiply by batch_size)
            # This prevents burst of N parallel calls exceeding the rate limit
            min_interval_per_call = 1.0 / self.max_calls_per_second
            min_interval = min_interval_per_call * batch_size  # Account for N parallel calls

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
