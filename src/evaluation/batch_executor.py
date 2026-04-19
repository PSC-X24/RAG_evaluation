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
from typing import Optional, TYPE_CHECKING

from src.utils.inference import RateLimiter

if TYPE_CHECKING:
    from src.utils.inference.rate_limit_coordinator import RateLimitCoordinator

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
        coordinator: Optional["RateLimitCoordinator"] = None,
        evaluator_id: Optional[str] = None,
    ):
        """Initialize batch executor.
        
        Args:
            rate_limiter: RateLimiter instance for API throttling
            batch_size: Max concurrent operations
            max_retries: Max retry attempts per item
            show_progress: Whether to display progress bar
            coordinator: Optional RateLimitCoordinator for recording metrics
            evaluator_id: Evaluator ID for coordinator metrics (required if coordinator provided)
        """
        self.rate_limiter = rate_limiter
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.show_progress = show_progress
        self.coordinator = coordinator
        self.evaluator_id = evaluator_id
        
        # Validate coordinator usage
        if coordinator is not None and evaluator_id is None:
            raise ValueError("evaluator_id required when coordinator is provided")
    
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
        
        # Track batch execution time for coordinator
        batch_start_time = time.time()
        batch_had_error = False
        batch_error_lock = threading.Lock()  # Protect concurrent writes to batch_had_error
        
        try:
            # Apply rate limiting once for entire batch BEFORE submitting to executor
            # This ensures parallelism: batch waits once, then all workers run concurrently
            self.rate_limiter.wait_for_batch(len(items))
            
            def _score_with_retry(item):
                """Score single item with retry logic."""
                nonlocal batch_had_error
                for attempt in range(1, self.max_retries + 1):
                    try:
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
            futures_to_indices = {}
            completed = 0
            total = len(items)
            
            with ThreadPoolExecutor(max_workers=self.batch_size) as executor:
                # Submit all tasks
                for idx, item in enumerate(items):
                    future = executor.submit(_score_with_retry, item)
                    futures_to_indices[future] = idx
                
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
        
        finally:
            # Record batch latency to coordinator (if configured)
            if self.coordinator is not None:
                batch_latency = time.time() - batch_start_time
                with batch_error_lock:
                    batch_success = not batch_had_error
                self.coordinator.record_evaluator_call(
                    self.evaluator_id,
                    latency=batch_latency,
                    success=batch_success,
                )
    
    @staticmethod
    def _render_progress(completed: int, total: int, width: int = _PROGRESS_BAR_WIDTH) -> None:
        """Render ASCII progress bar."""
        bar_length = width
        filled = int(bar_length * completed // total)
        bar = "█" * filled + "░" * (bar_length - filled)
        pct = 100 * completed // total
        
        sys.stdout.write(f"\r[{bar}] {pct}% ({completed}/{total})")
        sys.stdout.flush()
