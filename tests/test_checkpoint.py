"""
Test suite for CheckpointManager module.
Tests checkpoint saving, loading, and management functionality.
"""

import json
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.trainer.checkpoint import CheckpointManager, CheckpointMetadata


class TestCheckpointMetadata:
    """Test cases for CheckpointMetadata dataclass."""

    # === Serialization Tests ===

    def test_to_dict(self):
        """Test converting metadata to dictionary."""
        metadata = CheckpointMetadata(
            step=100,
            epoch=2,
            global_step=500,
            train_loss=0.523,
            val_loss=0.612,
            learning_rate=0.0001,
            timestamp=1234567890.0,
            saved_by="periodic",
            model_hash="abc123",
            duration_seconds=3600.0,
        )

        result = metadata.to_dict()

        assert result["step"] == 100
        assert result["epoch"] == 2
        assert result["global_step"] == 500
        assert result["train_loss"] == 0.523
        assert result["val_loss"] == 0.612
        assert result["learning_rate"] == 0.0001
        assert result["timestamp"] == 1234567890.0
        assert result["saved_by"] == "periodic"
        assert result["model_hash"] == "abc123"
        assert result["duration_seconds"] == 3600.0

    def test_to_dict_includes_extra(self):
        """Test that to_dict includes extra fields."""
        metadata = CheckpointMetadata(extra={"custom_key": "custom_value"})
        result = metadata.to_dict()

        assert result["extra"]["custom_key"] == "custom_value"

    def test_from_dict(self):
        """Test creating metadata from dictionary."""
        data = {
            "step": 50,
            "epoch": 1,
            "global_step": 250,
            "train_loss": 1.234,
            "val_loss": 1.567,
            "learning_rate": 0.0002,
            "timestamp": 9876543210.0,
            "saved_by": "best",
            "model_hash": "xyz789",
            "duration_seconds": 1800.0,
            "extra": {},
        }

        metadata = CheckpointMetadata.from_dict(data)

        assert metadata.step == 50
        assert metadata.epoch == 1
        assert metadata.global_step == 250
        assert metadata.train_loss == 1.234
        assert metadata.val_loss == 1.567
        assert metadata.saved_by == "best"

    def test_from_dict_ignores_extra_fields(self):
        """Test that from_dict ignores unknown fields."""
        data = {
            "step": 10,
            "unknown_field": "ignored",
        }

        metadata = CheckpointMetadata.from_dict(data)
        assert metadata.step == 10
        # Should not raise

    # === Default Values Tests ===

    def test_default_values(self):
        """Test metadata default values."""
        metadata = CheckpointMetadata()

        assert metadata.step == 0
        assert metadata.epoch == 0
        assert metadata.global_step == 0
        assert metadata.train_loss == 0.0
        assert metadata.val_loss is None
        assert metadata.learning_rate == 0.0
        assert metadata.saved_by == "periodic"
        assert metadata.model_hash == ""
        assert metadata.duration_seconds == 0.0


class TestCheckpointManager:
    """Test cases for CheckpointManager class."""

    @pytest.fixture
    def temp_output_dir(self, tmp_path):
        """Create a temporary output directory."""
        return tmp_path / "checkpoints"

    @pytest.fixture
    def mock_model(self):
        """Create a mock model."""
        model = MagicMock()
        model.save_pretrained = MagicMock()
        return model

    @pytest.fixture
    def mock_tokenizer(self):
        """Create a mock tokenizer."""
        tokenizer = MagicMock()
        tokenizer.save_pretrained = MagicMock()
        return tokenizer

    # === Initialization Tests ===

    def test_initialization_creates_directory(self, temp_output_dir):
        """Test that initialization creates output directory."""
        manager = CheckpointManager(str(temp_output_dir))
        assert temp_output_dir.exists()

    def test_initialization_with_max_checkpoints(self, temp_output_dir):
        """Test initialization with custom max_checkpoints."""
        manager = CheckpointManager(str(temp_output_dir), max_checkpoints=5)
        assert manager.max_checkpoints == 5

    def test_initialization_save_best_only(self, temp_output_dir):
        """Test initialization with save_best_only flag."""
        manager = CheckpointManager(str(temp_output_dir), save_best_only=True)
        assert manager.save_best_only is True

    # === Save Tests ===

    def test_save_creates_checkpoint_directory(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test that save creates checkpoint directory."""
        manager = CheckpointManager(str(temp_output_dir))
        checkpoint_path = manager.save(mock_model, mock_tokenizer, step=100, global_step=500)

        assert "checkpoint-500" in checkpoint_path
        assert Path(checkpoint_path).exists()

    def test_save_calls_model_save(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test that save calls model's save_pretrained method."""
        manager = CheckpointManager(str(temp_output_dir))
        manager.save(mock_model, mock_tokenizer, step=1, global_step=1)

        mock_model.save_pretrained.assert_called_once()

    def test_save_calls_tokenizer_save(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test that save calls tokenizer's save_pretrained method."""
        manager = CheckpointManager(str(temp_output_dir))
        manager.save(mock_model, mock_tokenizer, step=1, global_step=1)

        mock_tokenizer.save_pretrained.assert_called_once()

    def test_save_with_none_tokenizer(self, temp_output_dir, mock_model):
        """Test save works when tokenizer is None."""
        manager = CheckpointManager(str(temp_output_dir))
        checkpoint_path = manager.save(mock_model, None, step=1, global_step=1)

        assert checkpoint_path is not None

    def test_save_creates_metadata_file(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test that save creates checkpoint_metadata.json."""
        manager = CheckpointManager(str(temp_output_dir))
        checkpoint_path = manager.save(
            mock_model, mock_tokenizer, step=100, epoch=2, global_step=500, train_loss=0.5
        )

        metadata_file = Path(checkpoint_path) / "checkpoint_metadata.json"
        assert metadata_file.exists()

        with open(metadata_file) as f:
            metadata = json.load(f)
            assert metadata["step"] == 100
            assert metadata["epoch"] == 2
            assert metadata["global_step"] == 500
            assert metadata["train_loss"] == 0.5

    # === List Checkpoints Tests ===

    def test_get_latest_checkpoint_none_exist(self, temp_output_dir):
        """Test get_latest_checkpoint when no checkpoints exist."""
        manager = CheckpointManager(str(temp_output_dir))
        assert manager.get_latest_checkpoint() is None

    def test_get_latest_checkpoint_after_saves(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test getting latest checkpoint after multiple saves."""
        manager = CheckpointManager(str(temp_output_dir))

        manager.save(mock_model, mock_tokenizer, step=1, global_step=100)
        time.sleep(0.1)  # Ensure different timestamps
        manager.save(mock_model, mock_tokenizer, step=2, global_step=200)
        time.sleep(0.1)
        manager.save(mock_model, mock_tokenizer, step=3, global_step=300)

        latest = manager.get_latest_checkpoint()
        assert latest is not None
        assert "checkpoint-300" in latest

    def test_list_all_checkpoints(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test listing all checkpoints."""
        manager = CheckpointManager(str(temp_output_dir))

        manager.save(mock_model, mock_tokenizer, step=1, global_step=100)
        manager.save(mock_model, mock_tokenizer, step=2, global_step=200)

        checkpoints = manager.list_all_checkpoints()
        assert len(checkpoints) == 2
        # Should be sorted by global_step
        assert checkpoints[0]["global_step"] == 100
        assert checkpoints[1]["global_step"] == 200

    # === Best Checkpoint Tests ===

    def test_get_best_checkpoint_no_val_loss(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test get_best_checkpoint when no checkpoints have val_loss."""
        manager = CheckpointManager(str(temp_output_dir))

        manager.save(mock_model, mock_tokenizer, step=1, global_step=100, val_loss=None)

        assert manager.get_best_checkpoint() is None

    def test_get_best_checkpoint_tracks_best(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test that get_best_checkpoint tracks lowest validation loss."""
        manager = CheckpointManager(str(temp_output_dir))

        manager.save(mock_model, mock_tokenizer, step=1, global_step=100, val_loss=1.0)
        manager.save(mock_model, mock_tokenizer, step=2, global_step=200, val_loss=0.5)
        manager.save(mock_model, mock_tokenizer, step=3, global_step=300, val_loss=0.8)

        best = manager.get_best_checkpoint()
        assert "checkpoint-200" in best

    # === Delete Tests ===

    def test_delete_checkpoint_success(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test successful checkpoint deletion."""
        manager = CheckpointManager(str(temp_output_dir))

        path = manager.save(mock_model, mock_tokenizer, step=1, global_step=100)
        assert Path(path).exists()

        result = manager.delete_checkpoint("checkpoint-100")
        assert result is True
        assert not Path(path).exists()

    def test_delete_checkpoint_not_found(self, temp_output_dir):
        """Test deleting non-existent checkpoint."""
        manager = CheckpointManager(str(temp_output_dir))

        result = manager.delete_checkpoint("nonexistent-checkpoint")
        assert result is False

    # === Cleanup Tests ===

    def test_cleanup_respects_max_checkpoints(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test that cleanup respects max_checkpoints limit."""
        manager = CheckpointManager(str(temp_output_dir), max_checkpoints=3)

        for i in range(5):
            manager.save(mock_model, mock_tokenizer, step=i, global_step=100 + i)

        checkpoints = manager.list_all_checkpoints()
        assert len(checkpoints) == 3
        # Should keep the most recent
        assert checkpoints[-1]["global_step"] == 104


class TestCheckpointManagerEdgeCases:
    """Edge case tests for CheckpointManager."""

    @pytest.fixture
    def temp_output_dir(self, tmp_path):
        return tmp_path / "checkpoints"

    @pytest.fixture
    def mock_model(self):
        model = MagicMock()
        model.save_pretrained = MagicMock()
        return model

    @pytest.fixture
    def mock_tokenizer(self):
        tokenizer = MagicMock()
        tokenizer.save_pretrained = MagicMock()
        return tokenizer

    def test_save_without_model_save_pretrained(self, temp_output_dir, mock_tokenizer):
        """Test save when model doesn't have save_pretrained (edge case)."""
        model = MagicMock(spec=[])  # No save_pretrained
        model.save_pretrained = MagicMock()

        manager = CheckpointManager(str(temp_output_dir))
        # Should still call save_pretrained if it exists
        manager.save(model, mock_tokenizer, step=1, global_step=1)
        model.save_pretrained.assert_called_once()

    def test_save_with_extra_metadata(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test save with extra metadata."""
        manager = CheckpointManager(str(temp_output_dir))

        checkpoint_path = manager.save(
            mock_model,
            mock_tokenizer,
            step=1,
            global_step=1,
            extra={"custom_field": "value"},
        )

        metadata_file = Path(checkpoint_path) / "checkpoint_metadata.json"
        with open(metadata_file) as f:
            metadata = json.load(f)
            assert metadata["extra"]["custom_field"] == "value"

    def test_multiple_checkpoints_same_step(self, temp_output_dir, mock_model, mock_tokenizer):
        """Test saving multiple checkpoints with same step but different global_step."""
        manager = CheckpointManager(str(temp_output_dir))

        manager.save(mock_model, mock_tokenizer, step=1, global_step=100)
        manager.save(mock_model, mock_tokenizer, step=1, global_step=200)

        checkpoints = manager.list_all_checkpoints()
        assert len(checkpoints) == 2

    def test_list_all_checkpoints_empty_directory(self, temp_output_dir):
        """Test listing checkpoints when directory exists but is empty."""
        manager = CheckpointManager(str(temp_output_dir))
        checkpoints = manager.list_all_checkpoints()
        assert checkpoints == []
