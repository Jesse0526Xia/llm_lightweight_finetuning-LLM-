#!/usr/bin/env python
"""
Data Preparation Script (01_data_prepare.py)
=============================================
Loads raw data, cleans it, formats to Alpaca/ShareGPT,
applies chat template, and splits into train/val/test sets.

Usage:
    python scripts/01_data_prepare.py --input data/raw/train.json --format json
    python scripts/01_data_prepare.py --use-sample
    python scripts/01_data_prepare.py --config configs/default_config.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.loader import DataLoader
from src.data_pipeline.cleaner import DataCleaner
from src.data_pipeline.formatter import DataFormatter
from src.data_pipeline.analyzer import DataAnalyzer
from src.data_pipeline.splitter import DataSplitter
from src.utils.config import ConfigManager
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare training data: load, clean, format, split",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use built-in sample dataset
  python %(prog)s --use-sample

  # Process a custom file
  python %(prog)s --input data/custom_data.jsonl --format jsonl

  # With custom config overrides
  python %(prog)s --use-sample --train-ratio 0.9 --seed 123
        """,
    )

    parser.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        help="Path to input data file (JSON/JSONL/CSV)",
    )
    parser.add_argument(
        "--format", "-f",
        type=str,
        default=None,
        choices=["json", "jsonl", "csv"],
        help="Input file format (auto-detected if not specified)",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        default=False,
        help="Use the built-in sample dataset instead of an input file",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./data/processed",
        help="Output directory for processed data (default: ./data/processed)",
    )
    parser.add_argument(
        "--target-format",
        type=str,
        default="alpaca",
        choices=["alpaca", "sharegpt"],
        help="Target instruction format (default: alpaca)",
    )
    parser.add_argument(
        "--apply-chat-template",
        action="store_true",
        default=False,
        help="Apply model-specific chat template formatting",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Model name for chat template (used with --apply-chat-template)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Maximum sequence length for filtering (default: 2048)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Training set ratio (default: 0.8)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation set ratio (default: 0.1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splitting (default: 42)",
    )
    parser.add_argument(
        "--skip-cleaning",
        action="store_true",
        default=False,
        help="Skip data cleaning step",
    )
    parser.add_argument(
        "--generate-report",
        action="store_true",
        default=True,
        help="Generate data quality report after processing",
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Path to YAML config file",
    )

    return parser.parse_args()


def main() -> None:
    """Execute the full data preparation pipeline."""
    args = parse_args()
    logger = get_logger("data_prepare")

    logger.info("=" * 60)
    logger.info("Data Preparation Pipeline Started")
    logger.info("=" * 60)

    # Load configuration if provided
    config_mgr: ConfigManager | None = None
    if args.config:
        config_mgr = ConfigManager(args.config)
        logger.info(f"Loaded config from: {args.config}")

    # === Step 1: Load Data ===
    loader = DataLoader()

    if args.use_sample:
        sample_path = PROJECT_ROOT / "data" / "sample_dataset.jsonl"
        if not sample_path.exists():
            logger.error(f"Sample dataset not found at: {sample_path}")
            sys.exit(1)
        raw_data = loader.load(str(sample_path), format="jsonl")
        logger.info(f"Loaded sample dataset: {len(raw_data)} samples")
    elif args.input:
        raw_data = loader.load(args.input, format=args.format)
        logger.info(f"Loaded input file: {len(raw_data)} samples from {args.input}")
    else:
        logger.error("No input specified. Use --input or --use-sample")
        sys.exit(1)

    # Show preview of raw data
    preview = DataLoader.get_sample_preview(raw_data, n=2)
    logger.info(f"\n{preview}")

    # === Step 2: Clean Data ===
    if not args.skip_cleaning:
        cleaner = DataCleaner(max_length=args.max_length)
        cleaned_data = cleaner.clean_all(raw_data)

        cleaning_stats = cleaner.get_stats()
        logger.info(
            f"Cleaning complete: {cleaning_stats['final_count']} / "
            f"{cleaning_stats['original_count']} samples retained "
            f"({cleaning_stats['final_count'] / max(cleaning_stats['original_count'], 1) * 100:.1f}%)"
        )
    else:
        cleaned_data = list(raw_data)
        logger.info("Skipping data cleaning (--skip-cleaning)")

    # === Step 3: Format Data ===
    formatter = DataFormatter()

    if args.target_format == "alpaca":
        formatted_data = formatter.to_alpaca(cleaned_data)
        logger.info(f"Converted to Alpaca format: {len(formatted_data)} samples")
    else:
        formatted_data = formatter.to_sharegpt(cleaned_data)
        logger.info(f"Converted to ShareGPT format: {len(formatted_data)} samples")

    # Apply training text format (### Instruction / ### Response)
    formatted_data = formatter.alpaca_to_training_format(formatted_data)
    logger.info("Applied training text format with special tokens")

    # Apply model-specific chat template if requested
    if args.apply_chat_template:
        formatted_data = formatter.apply_chat_template(
            formatted_data, args.model_name
        )
        logger.info(f"Applied chat template for: {args.model_name}")

    # === Step 4: Analyze Data ===
    if args.generate_report:
        analyzer = DataAnalyzer()
        report = analyzer.generate_report(formatted_data)
        logger.info(f"\n{report}")

        # Try to plot distribution
        output_dir = Path(args.output_dir)
        fig = analyzer.plot_distribution(
            formatted_data,
            output_path=str(output_dir / "data_distribution.png"),
        )
        if fig is None:
            logger.info("Distribution chart saved to: data_distribution.png")

    # === Step 5: Split Dataset ===
    splitter = DataSplitter(seed=args.seed)
    splits = splitter.split(
        formatted_data,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    # Save splits to files
    output_dir = Path(args.output_dir)
    splits = splitter.save_splits(splits, str(output_dir))

    # Save formatted (pre-split) data for reference
    output_dir.mkdir(parents=True, exist_ok=True)
    all_data_file = output_dir / "all_formatted.jsonl"
    with open(all_data_file, "w", encoding="utf-8") as f:
        for record in formatted_data:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(f"All formatted data saved to: {all_data_file}")

    # === Summary ===
    logger.success("=" * 60)
    logger.success("Data Preparation Pipeline Completed Successfully!")
    logger.success("=" * 60)
    logger.success(f"Total processed: {len(formatted_data)} samples")
    logger.success(f"Train: {len(splits.train):,} | Val: {len(splits.validation):,} | Test: {len(splits.test):,}")
    logger.success(f"Output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
