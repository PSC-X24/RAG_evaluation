"""Thread-safe rate limiter for API and LLM calls."""

import threading
import time


class RateLimiter:
    """Simple rate limiter for API calls."""

    def __init__(self, max_calls_per_second: float = 1.0):
        """Initialize rate limiter.

        Args:
            max_calls_per_second: Maximum number of API calls allowed per second

        """
        self.max_calls_per_second = max_calls_per_second
        self.last_call_time = 0.0
        self.lock = threading.Lock()

    def wait_if_needed(self) -> None:
        """Wait if necessary to respect rate limits."""
        with self.lock:
            current_time = time.time()
            time_since_last_call = current_time - self.last_call_time
            min_interval = 1.0 / self.max_calls_per_second

            if time_since_last_call < min_interval:
                sleep_time = min_interval - time_since_last_call
                time.sleep(sleep_time)

            self.last_call_time = time.time()
