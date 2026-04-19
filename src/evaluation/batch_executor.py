"""Reusable batch executor for concurrent LLM scoring operations.

Constants defined here are shared across the evaluation pipeline as single source of truth:
- _DEFAULT_BATCH_SIZE
- _DEFAULT_RETRY_ATTEMPTS
- _RETRY_BACKOFF_FACTOR

Other modules should import these constants from here, not define their own.
"""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.utils.inference import RateLimiter

# Constants - shared across evaluation pipeline
_DEFAULT_BATCH_SIZE = 5  # Max concurrent operations in batch executor
_DEFAULT_RETRY_ATTEMPTS = 3  # Max retry attempts per batch item on failure
_RETRY_BACKOFF_FACTOR = 0.5  # Exponential backoff multiplier for retries
_PROGRESS_BAR_WIDTH = 40  # ASCII progress bar width


class BatchExecutor:
    """Generic batch executor for concurrent scoring operations.
    
    Handles:
    - Concurrent execution with ThreadPoolExecutor
    - Retry logic with exponential backoff
    - Rate limiting at batch level (not per-item)
    - Progress reporting
    - Error handling with sensible defaults
    
    Example:
        executor = BatchExecutor(rate_limiter, batch_size=5, max_retries=3)
        
        def score_func(item):
            query, context = item
            return compute_score(query, context)
        
        items = [(q1, c1), (q2, c2), ...]
        scores = executor.execute(score_func, items, default_score=0.0)
    """
    
    def __init__(
        self,
        rate_limiter: RateLimiter,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        max_retries: int = _DEFAULT_RETRY_ATTEMPTS,
        show_progress: bool = False,
    ):
        """Initialize batch executor.
        
        Args:
            rate_limiter: RateLimiter instance for API throttling
            batch_size: Max concurrent operations
            max_retries: Max retry attempts per item
            show_progress: Whether to display progress bar
        """
        self.rate_limiter = rate_limiter
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.show_progress = show_progress
    
    def execute(
        self,
        score_fn,
        items: list,
        default_score: float = 0.0,
    ) -> list:
        """Execute scoring function on items with concurrent workers.
        
        Applies rate limiting once at the batch level, then submits all items
        to ThreadPoolExecutor for concurrent processing. Results are collected
        and returned in the same order as input items.
        
        If coordinator is configured, records batch execution latency for adaptive tuning.
        
        Args:
            score_fn: Function that takes a single item and returns a score
            items: List of items to process
            default_score: Score to use on failure/exception
        
        Returns:
            List of scores in same order as items
        """
        if not items:
            return []
        
        batch_had_error = False
        batch_error_lock = threading.Lock()  # Protect concurrent writes to batch_had_error
        
        def _score_with_retry(item):
            """Score single item with retry logic.
            
            Per-task rate limiting: each worker waits individually before API call.
            This prevents burst of concurrent requests while keeping batch concurrency benefits.
            """
            nonlocal batch_had_error
            for attempt in range(1, self.max_retries + 1):
                try:
                    # Per-task rate limiting: stagger API calls even within concurrent batch
                    # wait_for_batch(chunk_size) throttles batch submission
                    # wait_if_needed() throttles individual worker execution
                    # Together: smooth API call stream at instantaneous rate (not just average)
                    self.rate_limiter.wait_if_needed()
                    return score_fn(item)
                except Exception as e:
                    if attempt < self.max_retries:
                        backoff = _RETRY_BACKOFF_FACTOR * attempt
                        time.sleep(backoff)
                    else:
                        # Max retries exceeded, record error and return default
                        with batch_error_lock:
                            batch_had_error = True
                        return default_score
            return default_score
        
        all_scores = [default_score] * len(items)
        completed = 0
        total = len(items)
        
        # Process items in chunks, rate-limiting each chunk separately
        # This prevents bursts of requests that exceed Azure's instantaneous limits
        for chunk_start_idx in range(0, len(items), self.batch_size):
            chunk_end_idx = min(chunk_start_idx + self.batch_size, len(items))
            chunk_items = items[chunk_start_idx:chunk_end_idx]
            chunk_size = len(chunk_items)
            
            # Rate limit for this chunk: wait once before submitting workers
            # This ensures chunk_size concurrent calls are properly spaced
            self.rate_limiter.wait_for_batch(chunk_size)
            
            futures_to_indices = {}
            with ThreadPoolExecutor(max_workers=chunk_size) as executor:
                # Submit all tasks in this chunk
                for local_idx, item in enumerate(chunk_items):
                    global_idx = chunk_start_idx + local_idx
                    future = executor.submit(_score_with_retry, item)
                    futures_to_indices[future] = global_idx
                
                # Collect results as they complete
                for future in as_completed(futures_to_indices):
                    try:
                        score = future.result()
                        idx = futures_to_indices[future]
                        all_scores[idx] = score
                    except Exception:
                        idx = futures_to_indices[future]
                        all_scores[idx] = default_score
                        with batch_error_lock:
                            batch_had_error = True
                    
                    if self.show_progress:
                        completed += 1
                        self._render_progress(completed, total)
        
        if self.show_progress and total > 0:
            sys.stdout.write("\n")
            sys.stdout.flush()
        
        return all_scores
    
    @staticmethod
    def _render_progress(completed: int, total: int, width: int = _PROGRESS_BAR_WIDTH) -> None:
        """Render ASCII progress bar."""
        bar_length = width
        filled = int(bar_length * completed // total)
        bar = "█" * filled + "░" * (bar_length - filled)
        pct = 100 * completed // total
        
        sys.stdout.write(f"\r[{bar}] {pct}% ({completed}/{total})")
        sys.stdout.flush()
