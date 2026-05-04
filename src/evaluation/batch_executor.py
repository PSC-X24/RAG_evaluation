"""Reusable batch executor for concurrent LLM scoring operations.

Constants defined here are shared across the evaluation pipeline as single source of truth:
- _DEFAULT_BATCH_SIZE
- _DEFAULT_RETRY_ATTEMPTS
- _RETRY_BACKOFF_FACTOR

Other modules should import these constants from here, not define their own.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from src.utils.inference import RateLimiter

# Constants - shared across evaluation pipeline
_DEFAULT_BATCH_SIZE = 5  # Max concurrent operations in batch executor
_DEFAULT_RETRY_ATTEMPTS = 3  # Max retry attempts per batch item on failure
_RETRY_BACKOFF_FACTOR = 0.5  # Exponential backoff multiplier for retries


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("rate", "429", "too many requests", "throttl"))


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
        desc: str = "",
        coordinator=None,
        evaluator_id: str | None = None,
    ):
        """Initialize batch executor.

        Args:
            rate_limiter: RateLimiter instance for API throttling
            batch_size: Max concurrent operations
            max_retries: Max retry attempts per item
            show_progress: Whether to display tqdm progress bar
            desc: Label shown in the tqdm progress bar
            coordinator: Optional RateLimitCoordinator for metrics tracking
            evaluator_id: Required when coordinator is provided
        """
        if coordinator is not None and evaluator_id is None:
            raise ValueError("evaluator_id required when coordinator is provided")
        self.rate_limiter = rate_limiter
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.show_progress = show_progress
        self.desc = desc
        self.coordinator = coordinator
        self.evaluator_id = evaluator_id
        self._execution_lock = threading.Lock()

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

        exception_count = 0
        had_rate_limit = False
        start_time = time.time()

        def _score_with_retry(item):
            nonlocal exception_count, had_rate_limit
            for attempt in range(1, self.max_retries + 1):
                try:
                    return score_fn(item)
                except Exception as exc:
                    if attempt < self.max_retries:
                        backoff = _RETRY_BACKOFF_FACTOR * attempt
                        time.sleep(backoff)
                    else:
                        with self._execution_lock:
                            exception_count += 1
                            if _is_rate_limit_error(exc):
                                had_rate_limit = True
                        return default_score
            return default_score

        all_scores = [default_score] * len(items)
        total = len(items)

        with tqdm(total=total, desc=self.desc, unit="item", disable=not self.show_progress) as pbar:
            for chunk_start_idx in range(0, total, self.batch_size):
                chunk_end_idx = min(chunk_start_idx + self.batch_size, total)
                chunk_items = items[chunk_start_idx:chunk_end_idx]
                chunk_size = len(chunk_items)

                self.rate_limiter.wait_for_batch(chunk_size)

                futures_to_indices = {}
                with ThreadPoolExecutor(max_workers=chunk_size) as executor:
                    for local_idx, item in enumerate(chunk_items):
                        global_idx = chunk_start_idx + local_idx
                        future = executor.submit(_score_with_retry, item)
                        futures_to_indices[future] = global_idx

                    for future in as_completed(futures_to_indices):
                        try:
                            score = future.result()
                            idx = futures_to_indices[future]
                            all_scores[idx] = score
                        except Exception:
                            idx = futures_to_indices[future]
                            all_scores[idx] = default_score

                        with self._execution_lock:
                            pbar.update(1)

        if self.coordinator is not None:
            elapsed = time.time() - start_time
            self.coordinator.record_evaluator_call(
                self.evaluator_id,
                latency=elapsed,
                success=(exception_count == 0),
                is_rate_limit=had_rate_limit,
            )

        return all_scores
