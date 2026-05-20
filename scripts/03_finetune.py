#!/usr/bin/env python
"""
Fine-Tuning Script (03_finetune.py)
=====================================
Executes QLoRA fine-tuning on prepared training data.
Supports config-driven execution and CLI argument overrides.

Usage:
    python scripts/03_finetune.py --config configs/qwen2.5_7b.yaml
    python scripts/03_finetune.py --train-file data/processed/train.jsonl --val-file data/processed/val.jsonl
    python scripts/03_finetune.py --use-sample --epochs 1 --quick-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.loader import DataLoader
from src.utils.config import ConfigManager
from src.utils.logger import get_logger
from src.trainer.qlora_trainer import QLoRATrainer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="QLoRA Fine-Tuning Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full training with config file
  python %(prog)s --config configs/default_config.yaml

  # Quick test run (1 epoch, small batch)
  python %(prog)s --use-sample --epochs 1 --batch-size 1 --quick-test

  # Resume from checkpoint
  python %(prog)s --config configs/default_config.yaml --resume outputs/adapters/checkpoint-100
        """,
    )

    # Config
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="Path to YAML configuration file")
    parser.add_argument("--output-dir", "-o", type=str, default=None,
                        help="Override output directory")

    # Data
    parser.add_argument("--train-file", type=str, default=None,
                        help="Path to training data JSONL")
    parser.add_argument("--val-file", type=str, default=None,
                        help="Path to validation data JSONL")
    parser.add_argument("--use-sample", action="store_true",
                        help="Use built-in sample dataset for quick testing")

    # Training hyperparameters (override config)
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of training epochs")
    parser.add_argument("--learning-rate", "-lr", type=float, default=None,
                        help="Peak learning rate")
    parser.add_argument("--batch-size", "-bs", type=int, default=None,
                        help="Per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=None,
                        help="Gradient accumulation steps")
    parser.add_argument("--max-seq-len", type=int, default=None,
                        help="Maximum sequence length")
    parser.add_argument("--warmup-ratio", type=float, default=None,
                        help="Warmup ratio")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")

    # LoRA overrides
    parser.add_argument("--lora-rank", "-r", type=int, default=None,
                        help="LoRA rank")
    parser.add_argument("--lora-alpha", "-a", type=int, default=None,
                        help="LoRA alpha")

    # Execution options
    parser.add_argument("--quick-test", action="store_true",
                        help="Quick test mode: minimal epochs/batch for validation")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint directory for resuming")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate config and data but don't train")

    return parser.parse_args()


def main() -> None:
    """Execute fine-tuning pipeline."""
    args = parse_args()
    logger = get_logger("finetune")

    logger.info("=" * 60)
    logger.info("QLoRA Fine-Tuning Pipeline Started")
    logger.info("=" * 60)

    # === Step 1: Load Configuration ===
    if args.config:
        config_mgr = ConfigManager(args.config)
        config = config_mgr.config
        logger.info(f"Loaded config from: {args.config}")
    else:
        # Build default config
        config = _build_default_config()
        logger.info("Using default configuration")

    # Apply CLI overrides
    cli_overrides = _build_cli_overrides(args)
    if cli_overrides:
        config = config_mgr.merge_with_cli(cli_overrides) if args.config else \
               _deep_merge(config, cli_overrides)
        logger.info(f"Applied {len(cli_overrides)} CLI overrides")

    # Quick-test adjustments
    if args.quick_test:
        config["training"]["epochs"] = config.get("training", {}).get("epochs", 3)
        config["training"]["epochs"] = min(config["training"]["epochs"], 1)
        config["training"]["batch_size"] = 1
        config["training"]["gradient_accumulation_steps"] = 1
        config["training"]["logging_steps"] = 5
        config["training"]["save_steps"] = 50
        config["training"]["eval_steps"] = 50
        logger.info("Quick-test mode: reduced epochs/batch/logging steps")

    # Resume from checkpoint
    if args.resume:
        config["training"]["resume_from_checkpoint"] = args.resume
        logger.info(f"Will resume from: {args.resume}")

    # Output directory override
    if args.output_dir:
        config["output"]["output_dir"] = args.output_dir

    # Validate config
    if hasattr(config_mgr, 'validate_training_config') and not args.dry_run:
        try:
            config_mgr.validate_training_config()
            logger.info("Configuration validated successfully")
        except ValueError as e:
            logger.error(f"Invalid configuration: {e}")
            sys.exit(1)

    # === Step 2: Load Training Data ===
    train_file = args.train_file or config.get("data", {}).get("train_file", "")
    val_file = args.val_file or config.get("data", {}).get("val_file", "")

    if args.use_sample:
        sample_path = PROJECT_ROOT / "data" / "sample_dataset.jsonl"
        if sample_path.exists():
            train_file = str(sample_path)
            val_file = str(sample_path)  # Use same for val in quick-test
            logger.info("Using built-in sample dataset")
        else:
            logger.error(f"Sample dataset not found: {sample_path}")
            sys.exit(1)

    loader = DataLoader()
    train_data = loader.load(train_file) if train_file else []
    val_data = loader.load(val_file) if val_file else []

    logger.info(f"Training samples: {len(train_data)}")
    logger.info(f"Validation samples: {len(val_data)}")

    if not train_data:
        logger.error("No training data available. Check --train-file or --use-sample")
        sys.exit(1)

    # Dry-run: stop after validation
    if args.dry_run:
        logger.success("Dry-run passed! Configuration and data are valid.")
        logger.info(f"Config: {json.dumps(config, indent=2, default=str)[:500]}...")
        return

    # === Step 3: Initialize Trainer and Train ===
    trainer = QLoRATrainer(config)

    result = trainer.train(train_data=train_data, val_data=val_data)

    # === Summary ===
    logger.success("=" * 60)
    logger.success("Fine-Tuning Completed!")
    logger.success("=" * 60)
    logger.success(f"Status: {result.get('status', 'unknown')}")
    logger.success(f"Adapter saved to: {result.get('adapter_path', 'N/A')}")

    final_metrics = result.get("final_metrics", {})
    if final_metrics:
        for k, v in final_metrics.items():
            if isinstance(v, float):
                logger.success(f"  {k}: {v:.4f}")


def _build_default_config() -> dict:
    """Build a sensible default training configuration."""
    return {
        "model": {
            "name": "Qwen/Qwen2.5-7B-Instruct",
            "quant": "nf4",
            "trust_remote_code": True,
        },
        "lora": {
            "rank": 32,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        },
        "training": {
            "learning_rate": 2.0e-4,
            "epochs": 3,
            "batch_size": 4,
            "max_seq_len": 2048,
            "warmup_ratio": 0.1,
            "gradient_accumulation_steps": 4,
            "logging_steps": 10,
            "save_steps": 100,
            "lr_scheduler_type": "cosine",
            "bf16": True,
            "gradient_checkpointing": True,
            "seed": 42,
        },
        "output": {
            "output_dir": "./outputs/adapters",
        },
    }


def _build_cli_overrides(args: argparse.Namespace) -> dict:
    """Convert CLI argument overrides into a nested config dictionary."""
    overrides: dict = {}
    mappings = {
        ("epochs",): ("training", "epochs"),
        ("learning_rate",): ("training", "learning_rate"),
        ("batch_size",): ("training", "batch_size"),
        ("grad_accum",): ("training", "gradient_accumulation_steps"),
        ("max_seq_len",): ("training", "max_seq_len"),
        ("warmup_ratio",): ("training", "warmup_ratio"),
        ("seed",): ("training", "seed"),
        ("lora_rank",): ("lora", "rank"),
        ("lora_alpha",): ("lora", "alpha"),
        ("output_dir",): ("output", "output_dir"),
    }

    for arg_key, config_path in mappings.items():
        value = getattr(args, arg_key, None)
        if value is not None:
            target = overrides
            for key in config_path[:-1]:
                target.setdefault(key, {})
                target = target[key]
            target[config_path[-1]] = value

    return overrides


def _deep_merge(base: dict, override: dict) -> dict:
    """Deep-merge two nested dictionaries. Override values take precedence."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


if __name__ == "__main__":
    main()
