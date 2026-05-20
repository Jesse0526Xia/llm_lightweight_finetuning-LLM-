"""
Checkpoint management for training state saving and resumption.
Handles periodic checkpoint saves during fine-tuning.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class CheckpointMetadata:
    """Metadata associated with a training checkpoint.

    Attributes:
        step: Training step number at save time.
        epoch: Current epoch number.
        global_step: Total global step across all epochs.
        train_loss: Average training loss at this checkpoint.
        val_loss: Validation loss if available.
        learning_rate: Current learning rate.
        timestamp: Unix timestamp when saved.
        saved_by: What triggered this save ('periodic', 'best', 'manual').
        model_hash: Hash of model weights for integrity verification.
        duration_seconds: Elapsed training time in seconds.
    """

    step: int = 0
    epoch: int = 0
    global_step: int = 0
    train_loss: float = 0.0
    val_loss: Optional[float] = None
    learning_rate: float = 0.0
    timestamp: float = 0.0
    saved_by: str = "periodic"
    model_hash: str = ""
    duration_seconds: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to serializable dictionary."""
        return {
            "step": self.step,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "learning_rate": self.learning_rate,
            "timestamp": self.timestamp,
            "saved_by": self.saved_by,
            "model_hash": self.model_hash,
            "duration_seconds": self.duration_seconds,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CheckpointMetadata":
        """Restore from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class CheckpointManager:
    """Manages training checkpoints for save/resume functionality.

    Handles periodic checkpointing, best model tracking based on validation loss,
    automatic cleanup of old checkpoints, and metadata management.

    Example:
        >>> ckpt_mgr = CheckpointManager(output_dir="./outputs/adapters")
        >>> ckpt_mgr.save(model, tokenizer, step=100, epoch=1, loss=0.523)
        >>> latest = ckpt_mgr.get_latest_checkpoint()
    """

    def __init__(
        self,
        output_dir: str,
        max_checkpoints: int = 3,
        save_best_only: bool = False,
    ) -> None:
        """Initialize Checkpoint Manager.

        Args:
            output_dir: Base directory for saving checkpoints.
            max_checkpoints: Maximum number of recent checkpoints to keep.
                             Older ones beyond this limit are deleted.
            save_best_only: If True, only keeps the checkpoint with best val_loss.
        """
        self.output_dir = Path(output_dir)
        self.max_checkpoints = max_checkpoints
        self.save_best_only = save_best_only
        self._start_time: float = time.time()
        self._best_val_loss: float = float("inf")

        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        model: Any,
        tokenizer: Any,
        step: int = 0,
        epoch: int = 0,
        global_step: int = 0,
        train_loss: float = 0.0,
        val_loss: Optional[float] = None,
        learning_rate: float = 0.0,
        saved_by: str = "periodic",
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Save a training checkpoint.

        Saves both model weights (adapter only for PEFT models) and tokenizer,
        along with metadata JSON file.

        Args:
            model: The model to save (PEFT model or base model).
            tokenizer: The tokenizer to save alongside the model.
            step: Current optimization step within the epoch.
            epoch: Current epoch number.
            global_step: Total steps taken so far.
            train_loss: Current average training loss.
            val_loss: Current validation loss if available.
            learning_rate: Current optimizer learning rate.
            saved_by: Reason for saving ('periodic', 'best', 'manual').
            extra: Additional custom metadata fields.

        Returns:
            Path string where the checkpoint was saved.
        """
        checkpoint_name = f"checkpoint-{global_step}"
        checkpoint_dir = self.output_dir / checkpoint_name

        # Create checkpoint subdirectory
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Save model weights
        if hasattr(model, "save_pretrained"):
            # PEFT model - saves only adapter weights
            model.save_pretrained(str(checkpoint_dir))
        else:
            # Base HuggingFace model
            model.save_pretrained(str(checkpoint_dir))

        # Save tokenizer
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(checkpoint_dir))

        # Build and save metadata
        elapsed = time.time() - self._start_time
        metadata = CheckpointMetadata(
            step=step,
            epoch=epoch,
            global_step=global_step,
            train_loss=train_loss,
            val_loss=val_loss,
            learning_rate=learning_rate,
            timestamp=time.time(),
            saved_by=saved_by,
            duration_seconds=elapsed,
            extra=extra or {},
        )

        meta_file = checkpoint_dir / "checkpoint_metadata.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata.to_dict(), f, indent=2, ensure_ascii=False)

        # Track best model
        if val_loss is not None and val_loss < self._best_val_loss:
            self._best_val_loss = val_loss
            if not self.save_best_only:
                # Save a symlink/copy named "best"
                best_link = self.output_dir / "best_checkpoint"
                if best_link.exists() or best_link.is_symlink():
                    best_link.unlink()
                try:
                    # Try symlink first
                    best_link.symlink_to(checkpoint_dir.name)
                except OSError:
                    # Fallback: copy metadata
                    shutil.copy2(meta_file, self.output_dir / "best_metadata.json")

        # Cleanup old checkpoints if needed
        if not self.save_best_only:
            self._cleanup_old_checkpoints()

        print(f"[Checkpoint] Saved {checkpoint_name} "
              f"(step={step}, epoch={epoch}, loss={train_loss:.4f})")
        return str(checkpoint_dir)

    def get_latest_checkpoint(self) -> Optional[str]:
        """Find the most recently saved checkpoint directory.

        Returns:
            Path to the latest checkpoint directory, or None if no checkpoints exist.
        """
        checkpoints = self._list_checkpoints()
        if not checkpoints:
            return None
        return str(checkpoints[-1])

    def get_best_checkpoint(self) -> Optional[str]:
        """Find the checkpoint with the lowest validation loss.

        Returns:
            Path to the best checkpoint, or None if no checkpoints have val_loss.
        """
        checkpoints = self._list_checkpoints()
        best_ckpt: Optional[str] = None
        best_loss = float("inf")

        for ckpt_dir in checkpoints:
            meta_file = ckpt_dir / "checkpoint_metadata.json"
            if meta_file.exists():
                try:
                    with open(meta_file, "r") as f:
                        meta = json.load(f)
                    val_loss = meta.get("val_loss")
                    if val_loss is not None and val_loss < best_loss:
                        best_loss = val_loss
                        best_ckpt = str(ckpt_dir)
                except (json.JSONDecodeError, KeyError):
                    continue

        return best_ckpt

    def list_all_checkpoints(self) -> List[Dict[str, Any]]:
        """List all checkpoints with their metadata summaries.

        Returns:
            List of dicts with checkpoint info (path, step, epoch, loss, etc.)
        """
        results: List[Dict[str, Any]] = []
        for ckpt_dir in self._list_checkpoints():
            meta_file = ckpt_dir / "checkpoint_metadata.json"
            info: Dict[str, Any] = {"path": str(ckpt_dir), "name": ckpt_dir.name}
            if meta_file.exists():
                try:
                    with open(meta_file, "r") as f:
                        meta = json.load(f)
                    info.update({
                        k: v for k, v in meta.items()
                        if k != "extra"
                    })
                except Exception:
                    pass
            results.append(info)

        return sorted(results, key=lambda x: x.get("global_step", 0))

    def delete_checkpoint(self, checkpoint_name: str) -> bool:
        """Delete a specific checkpoint by name or path.

        Args:
            checkpoint_name: Directory name or full path of the checkpoint.

        Returns:
            True if deletion succeeded, False otherwise.
        """
        ckpt_path = self.output_dir / Path(checkpoint_name).name
        if not ckpt_path.exists():
            return False

        try:
            shutil.rmtree(str(ckpt_path))
            print(f"[Checkpoint] Deleted: {ckpt_path.name}")
            return True
        except OSError as e:
            print(f"[Checkpoint] Failed to delete {ckpt_path}: {e}")
            return False

    def _list_checkpoints(self) -> List[Path]:
        """List checkpoint directories sorted by modification time (oldest first)."""
        if not self.output_dir.exists():
            return []

        checkpoints = []
        for entry in sorted(self.output_dir.iterdir()):
            if (
                entry.is_dir()
                and entry.name.startswith("checkpoint-")
                and entry.name != "best_checkpoint"
            ):
                checkpoints.append(entry)

        return sorted(checkpoints, key=lambda p: p.stat().st_mtime)

    def _cleanup_old_checkpoints(self) -> None:
        """Remove oldest checkpoints exceeding max_checkpoints limit."""
        checkpoints = self._list_checkpoints()
        while len(checkpoints) > self.max_checkpoints:
            oldest = checkpoints.pop(0)
            try:
                shutil.rmtree(str(oldest))
                print(f"[Checkpoint] Cleaned up old: {oldest.name}")
            except OSError as e:
                print(f"[Checkpoint] Cleanup failed for {oldest}: {e}")
