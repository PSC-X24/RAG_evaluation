"""Fault tolerance and checkpointing for E2GraphRAG evaluation.

This module provides checkpointing of intermediate retrieval results and
graceful degradation strategies for entity graph failures and API timeouts.
"""

from __future__ import annotations

import json
import logging
import pickle
import time
import warnings
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class RetrievalCheckpoint:
    """Checkpoint for intermediate retrieval rankings.

    Stores rankings after each gleaning iteration to enable restoration
    on timeout or failure.

    Attributes:
        query_id: Unique query identifier.
        gleaning_iteration: Gleaning iteration number.
        retrieved_chunk_ids: List of retrieved chunk IDs in ranked order.
        timestamp: Checkpoint creation timestamp.
    """

    def __init__(
        self,
        query_id: str,
        gleaning_iteration: int,
        retrieved_chunk_ids: list[str],
    ):
        """Initialize checkpoint.

        Args:
            query_id: Unique query identifier.
            gleaning_iteration: Gleaning iteration number.
            retrieved_chunk_ids: List of chunk IDs in ranked order.
        """
        self.query_id = query_id
        self.gleaning_iteration = gleaning_iteration
        self.retrieved_chunk_ids = retrieved_chunk_ids
        self.timestamp = time.time()

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict for JSON serialization.

        Returns:
            Dict representation.
        """
        return {
            "query_id": self.query_id,
            "gleaning_iteration": self.gleaning_iteration,
            "retrieved_chunk_ids": self.retrieved_chunk_ids,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RetrievalCheckpoint:
        """Create from dict.

        Args:
            data: Dict with keys: query_id, gleaning_iteration, retrieved_chunk_ids.

        Returns:
            RetrievalCheckpoint instance.
        """
        return cls(
            query_id=data["query_id"],
            gleaning_iteration=data["gleaning_iteration"],
            retrieved_chunk_ids=data["retrieved_chunk_ids"],
        )


class CheckpointManager:
    """Manager for retrieval checkpoints.

    Persists and restores retrieval rankings across query processing
    to enable fault tolerance.

    Attributes:
        checkpoint_dir: Directory to store checkpoint files.
    """

    def __init__(self, checkpoint_dir: Path | str = ".e2graph_checkpoints"):
        """Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory for storing checkpoints (default: .e2graph_checkpoints).
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, checkpoint: RetrievalCheckpoint) -> Path:
        """Save checkpoint to disk.

        Args:
            checkpoint: RetrievalCheckpoint to save.

        Returns:
            Path to saved checkpoint file.
        """
        filename = (
            f"{checkpoint.query_id}_gleaning_{checkpoint.gleaning_iteration}.json"
        )
        filepath = self.checkpoint_dir / filename

        with open(filepath, "w") as f:
            json.dump(checkpoint.to_dict(), f, indent=2)

        return filepath

    def load_latest_checkpoint(self, query_id: str) -> RetrievalCheckpoint | None:
        """Load most recent checkpoint for a query.

        Args:
            query_id: Query ID to restore.

        Returns:
            RetrievalCheckpoint or None if not found.
        """
        pattern = f"{query_id}_gleaning_*.json"
        checkpoint_files = sorted(self.checkpoint_dir.glob(pattern))

        if not checkpoint_files:
            return None

        latest_file = checkpoint_files[-1]

        try:
            with open(latest_file, "r") as f:
                data = json.load(f)
            return RetrievalCheckpoint.from_dict(data)
        except Exception as e:
            logger.warning(f"Failed to load checkpoint from {latest_file}: {e}")
            return None

    def cleanup_checkpoints(self, query_id: str, keep_latest: int = 1) -> None:
        """Clean up old checkpoints for a query.

        Args:
            query_id: Query ID to clean up.
            keep_latest: Number of latest checkpoints to keep (default: 1).
        """
        pattern = f"{query_id}_gleaning_*.json"
        checkpoint_files = sorted(self.checkpoint_dir.glob(pattern))

        for filepath in checkpoint_files[:-keep_latest]:
            try:
                filepath.unlink()
            except Exception as e:
                logger.warning(f"Failed to delete checkpoint {filepath}: {e}")


class GracefulDegradation:
    """Strategies for graceful degradation on failures.

    Provides fallback retrieval pipelines when primary components fail:
    - Entity graph failure → chunk-level ranking
    - API timeout → skip gleaning, use current results
    """

    @staticmethod
    def fallback_to_chunk_ranking(
        chunk_scores: dict[str, float],
        k: int = 10,
    ) -> list[str]:
        """Fallback ranking when entity graph is unavailable.

        Returns top-k chunks by relevance score without entity-based
        graph traversal.

        Args:
            chunk_scores: Dict mapping chunk ID to relevance score.
            k: Number of top chunks to return (default: 10).

        Returns:
            List of top-k chunk IDs by score.
        """
        if not chunk_scores:
            warnings.warn(
                "No chunk scores available for fallback ranking.",
                UserWarning,
                stacklevel=2,
            )
            return []

        sorted_chunks = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)
        return [chunk_id for chunk_id, _ in sorted_chunks[:k]]

    @staticmethod
    def skip_gleaning_iteration(
        checkpoint: RetrievalCheckpoint,
        next_iteration: int,
    ) -> RetrievalCheckpoint:
        """Skip failed gleaning iteration and use current checkpoint.

        Args:
            checkpoint: Current checkpoint (last successful iteration).
            next_iteration: Iteration that failed.

        Returns:
            Same checkpoint (no advancement).
        """
        warnings.warn(
            f"Skipping gleaning iteration {next_iteration} due to API timeout. "
            f"Using results from iteration {checkpoint.gleaning_iteration}.",
            UserWarning,
            stacklevel=2,
        )
        return checkpoint

    @staticmethod
    def partial_gleaning_recovery(
        checkpoint: RetrievalCheckpoint,
        partial_results: list[str],
        merge_strategy: str = "keep_best",
    ) -> RetrievalCheckpoint:
        """Recover from partial gleaning results.

        Merges partial results with checkpoint using specified strategy.

        Args:
            checkpoint: Last successful checkpoint.
            partial_results: Partial results from failed gleaning.
            merge_strategy: "keep_best" (combine and sort) or "use_checkpoint" (ignore partial).

        Returns:
            Merged checkpoint.
        """
        if merge_strategy == "keep_best":
            # Combine unique IDs, preferring partial results
            merged_ids = list(dict.fromkeys(partial_results + checkpoint.retrieved_chunk_ids))
            return RetrievalCheckpoint(
                checkpoint.query_id,
                checkpoint.gleaning_iteration,
                merged_ids,
            )
        else:
            return checkpoint
