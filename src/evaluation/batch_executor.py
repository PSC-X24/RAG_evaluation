"""Reusable batch executor for concurrent LLM scoring operations."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.utils.inference import RateLimiter

# Constants
_DEFAULT_BATCH_SIZE = 5
_DEFAULT_RETRY_ATTEMPTS = 3
_RETRY_BACKOFF_FACTOR = 0.5
_PROGRESS_BAR_WIDTH = 40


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
        
        Args:
            score_fn: Function that takes a single item and returns a score
            items: List of items to process
            default_score: Score to use on failure/exception
        
        Returns:
            List of scores in same order as items
        """
        if not items:
            return []
        
        # Apply rate limiting once for entire batch BEFORE submitting to executor
        # This ensures parallelism: batch waits once, then all workers run concurrently
        self.rate_limiter.wait_for_batch(len(items))
        
        def _score_with_retry(item):
            """Score single item with retry logic."""
            for attempt in range(1, self.max_retries + 1):
                try:
                    return score_fn(item)
                except Exception as e:
                    if attempt < self.max_retries:
                        backoff = _RETRY_BACKOFF_FACTOR * attempt
                        time.sleep(backoff)
                    else:
                        # Max retries exceeded, return default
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
