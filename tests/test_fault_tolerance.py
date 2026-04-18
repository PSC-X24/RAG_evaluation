"""Tests for fault tolerance and checkpointing."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from src.evaluation.fault_tolerance import (
    CheckpointManager,
    GracefulDegradation,
    RetrievalCheckpoint,
)


class TestRetrievalCheckpoint:
    """Tests for RetrievalCheckpoint class."""

    def test_create_checkpoint(self) -> None:
        """Should create checkpoint with all fields."""
        checkpoint = RetrievalCheckpoint(
            query_id="q1",
            gleaning_iteration=1,
            retrieved_chunk_ids=["chunk1", "chunk2", "chunk3"],
        )
        
        assert checkpoint.query_id == "q1"
        assert checkpoint.gleaning_iteration == 1
        assert checkpoint.retrieved_chunk_ids == ["chunk1", "chunk2", "chunk3"]
        assert checkpoint.timestamp > 0

    def test_checkpoint_to_dict(self) -> None:
        """Checkpoint should convert to dict."""
        checkpoint = RetrievalCheckpoint(
            query_id="q1",
            gleaning_iteration=2,
            retrieved_chunk_ids=["a", "b"],
        )
        
        data = checkpoint.to_dict()
        
        assert data["query_id"] == "q1"
        assert data["gleaning_iteration"] == 2
        assert data["retrieved_chunk_ids"] == ["a", "b"]
        assert "timestamp" in data

    def test_checkpoint_from_dict(self) -> None:
        """Checkpoint should be reconstructed from dict."""
        data = {
            "query_id": "q1",
            "gleaning_iteration": 1,
            "retrieved_chunk_ids": ["x", "y"],
            "timestamp": 1234567890.0,
        }
        
        checkpoint = RetrievalCheckpoint.from_dict(data)
        
        assert checkpoint.query_id == "q1"
        assert checkpoint.gleaning_iteration == 1
        assert checkpoint.retrieved_chunk_ids == ["x", "y"]


class TestCheckpointManager:
    """Tests for CheckpointManager class."""

    def test_save_checkpoint_creates_file(self) -> None:
        """Save should create checkpoint file."""
        with TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)
            checkpoint = RetrievalCheckpoint("q1", 0, ["chunk1", "chunk2"])
            
            path = manager.save_checkpoint(checkpoint)
            
            assert path.exists()
            assert path.name == "q1_gleaning_0.json"

    def test_load_latest_checkpoint(self) -> None:
        """Should load most recent checkpoint for query."""
        with TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)
            
            # Save multiple checkpoints
            cp1 = RetrievalCheckpoint("q1", 0, ["chunk1"])
            cp2 = RetrievalCheckpoint("q1", 1, ["chunk1", "chunk2"])
            
            manager.save_checkpoint(cp1)
            manager.save_checkpoint(cp2)
            
            # Load latest
            loaded = manager.load_latest_checkpoint("q1")
            
            assert loaded is not None
            assert loaded.gleaning_iteration == 1
            assert loaded.retrieved_chunk_ids == ["chunk1", "chunk2"]

    def test_load_nonexistent_checkpoint_returns_none(self) -> None:
        """Loading nonexistent checkpoint should return None."""
        with TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)
            
            result = manager.load_latest_checkpoint("nonexistent_query")
            
            assert result is None

    def test_cleanup_checkpoints_keeps_latest(self) -> None:
        """Cleanup should keep only specified number of latest checkpoints."""
        with TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)
            
            # Save 3 checkpoints
            for i in range(3):
                cp = RetrievalCheckpoint("q1", i, [f"chunk{i}"])
                manager.save_checkpoint(cp)
            
            # Verify 3 files exist
            files_before = list(Path(tmpdir).glob("q1_gleaning_*.json"))
            assert len(files_before) == 3
            
            # Cleanup, keeping only 1
            manager.cleanup_checkpoints("q1", keep_latest=1)
            
            # Verify only 1 file remains
            files_after = list(Path(tmpdir).glob("q1_gleaning_*.json"))
            assert len(files_after) == 1


class TestGracefulDegradation:
    """Tests for GracefulDegradation class."""

    def test_fallback_to_chunk_ranking(self) -> None:
        """Should return top-k chunks by score."""
        scores = {
            "chunk1": 0.9,
            "chunk2": 0.5,
            "chunk3": 0.8,
            "chunk4": 0.3,
        }
        
        result = GracefulDegradation.fallback_to_chunk_ranking(scores, k=2)
        
        assert len(result) == 2
        assert result[0] == "chunk1"  # Highest score
        assert result[1] == "chunk3"  # Second highest

    def test_fallback_empty_scores_warns(self) -> None:
        """Empty scores should warn and return empty list."""
        with pytest.warns(UserWarning, match="No chunk scores"):
            result = GracefulDegradation.fallback_to_chunk_ranking({}, k=5)
        
        assert result == []

    def test_fallback_respects_k_limit(self) -> None:
        """Should not return more than k chunks."""
        scores = {f"chunk{i}": float(i) for i in range(100)}
        
        result = GracefulDegradation.fallback_to_chunk_ranking(scores, k=10)
        
        assert len(result) == 10

    def test_skip_gleaning_iteration_warns(self) -> None:
        """Should warn when skipping gleaning iteration."""
        cp = RetrievalCheckpoint("q1", 0, ["chunk1"])
        
        with pytest.warns(UserWarning, match="Skipping gleaning iteration"):
            result = GracefulDegradation.skip_gleaning_iteration(cp, 1)
        
        assert result.gleaning_iteration == 0

    def test_partial_gleaning_recovery_merge_best(self) -> None:
        """Should merge partial and checkpoint results."""
        cp = RetrievalCheckpoint("q1", 0, ["chunk1", "chunk2"])
        partial = ["chunk3", "chunk4", "chunk1"]
        
        result = GracefulDegradation.partial_gleaning_recovery(
            cp, partial, merge_strategy="keep_best"
        )
        
        # Should prefer partial results
        assert result.retrieved_chunk_ids[0] == "chunk3"
        assert "chunk1" in result.retrieved_chunk_ids
        assert "chunk2" in result.retrieved_chunk_ids

    def test_partial_gleaning_recovery_use_checkpoint(self) -> None:
        """Should ignore partial results with use_checkpoint strategy."""
        cp = RetrievalCheckpoint("q1", 0, ["chunk1", "chunk2"])
        partial = ["chunk3", "chunk4"]
        
        result = GracefulDegradation.partial_gleaning_recovery(
            cp, partial, merge_strategy="use_checkpoint"
        )
        
        # Should return checkpoint as-is
        assert result.retrieved_chunk_ids == ["chunk1", "chunk2"]
