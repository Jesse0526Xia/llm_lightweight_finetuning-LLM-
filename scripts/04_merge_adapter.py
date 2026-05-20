#!/usr/bin/env python
"""
Merge Adapter Script (04_merge_adapter.py)
=================================================
Merges a trained LoRA adapter with its base model and exports
the combined model in HF or GGUF format.

Usage:
    python scripts/04_merge_adapter.py --adapter ./outputs/adapters --output ./outputs/models/merged_hf
    python scripts/04_merge_adapter.py --adapter ./outputs/adapters --format gguf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import ConfigManager
from src.utils.logger import get_logger
from src.trainer.qlora_trainer import QLoRATrainer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter into base model and export",
    )

    parser.add_argument(
        "--adapter", "-a", type=str, required=True,
        help="Path to the trained LoRA adapter directory",
    )
    parser.add_argument(
        "--base-model", "-b", type=str, default=None,
        help="Base model path (auto-detected from adapter if not specified)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="./outputs/models/merged_hf",
        help="Output directory for merged model",
    )
    parser.add_argument(
        "--format", "-f", type=str, default="hf",
        choices=["hf", "gguf"],
        help="Output format (default: hf)",
    )
    parser.add_argument(
        "--config", "-c", type=str, default=None,
        help="Path to training config YAML (for model name reference)",
    )
    parser.add_argument(
        "--push-to-hub", action="store_true",
        help="Push merged model to HuggingFace Hub after merging",
    )
    parser.add_argument(
        "--repo-id", type=str, default=None,
        help="Hub repository ID (required with --push-to-hub)",
    )
    parser.add_argument(
        "--dtype", type=str, default="float16",
        choices=["float16", "float32", "bfloat16"],
        help="Precision for the merged model",
    )

    return parser.parse_args()


def main() -> None:
    """Execute the adapter merge and export process."""
    args = parse_args()
    logger = get_logger("merge_adapter")

    logger.info("=" * 60)
    logger.info("Adapter Merge & Export Pipeline")
    logger.info("=" * 60)

    adapter_path = Path(args.adapter)
    if not adapter_path.exists():
        logger.error(f"Adapter directory not found: {adapter_path}")
        sys.exit(1)

    # Load config to get base model name
    config: dict = {}
    if args.config:
        config_mgr = ConfigManager(args.config)
        config = config_mgr.config

    # Determine base model
    base_model = args.base_model or config.get("model", {}).get("name")
    if not base_model:
        # Try to detect from adapter's adapter_config.json
        adapter_config_file = adapter_path / "adapter_config.json"
        if adapter_config_file.exists():
            import json
            with open(adapter_config_file) as f:
                acfg = json.load(f)
            base_model = acfg.get("base_model_name_or_path")
            logger.info(f"Auto-detected base model from adapter: {base_model}")

    if not base_model:
        logger.error("Cannot determine base model. Specify with --base-model or --config")
        sys.exit(1)

    # Update config with merge settings
    config.setdefault("model", {})["name"] = base_model
    config.setdefault("output", {})["output_dir"] = str(args.output)

    # Initialize trainer (just needs config for merge)
    logger.info(f"Base model: {base_model}")
    logger.info(f"Adapter: {adapter_path}")
    logger.info(f"Output: {args.output}")
    logger.info(f"Format: {args.format}")

    trainer = QLoRATrainer(config)

    # Load model + adapter
    logger.info("Loading model and applying adapter...")
    trainer.load_model()

    # Merge and export
    output_path = trainer.merge_and_export(
        output_dir=args.output,
        format=args.format,
        push_to_hub=args.push_to_hub,
        repo_id=args.repo_id,
    )

    # Generate Model Card
    _generate_model_card(base_model, adapter_path, args.output, config, logger)

    logger.success("=" * 60)
    logger.success("Merge Complete!")
    logger.success(f"Merged model saved to: {output_path}")
    logger.success("=" * 60)


def _generate_model_card(
    base_model: str,
    adapter_path: str,
    output_dir: str,
    config: dict,
    logger,
) -> None:
    """Generate a basic Model Card for the merged model."""
    try:
        from src.utils.model_card import ModelCardGenerator
        gen = ModelCardGenerator()
        card_content = gen.generate_basic(
            base_model=base_model,
            adapter_path=str(adapter_path),
            config=config,
        )

        out_path = Path(output_dir)
        card_file = out_path / "README.md"
        with open(card_file, "w", encoding="utf-8") as f:
            f.write(card_content)
        logger.info(f"Model Card generated: {card_file}")

    except Exception as e:
        logger.warning(f"Model Card generation skipped: {e}")


if __name__ == "__main__":
    main()
