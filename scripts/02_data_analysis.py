#!/usr/bin/env python
"""
Data Analysis Script (02_data_analysis.py)
==========================================
Analyzes processed dataset quality: statistics, distribution,
diversity scoring, and generates visual reports.

Usage:
    python scripts/02_data_analysis.py --data data/processed/train.jsonl
    python scripts/02_data_analysis.py --all-splits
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
from src.data_pipeline.analyzer import DataAnalyzer, DataStats
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze dataset quality and generate reports",
    )

    parser.add_argument(
        "--data", "-d",
        type=str,
        default=None,
        help="Path to JSONL data file to analyze",
    )
    parser.add_argument(
        "--all-splits",
        action="store_true",
        default=False,
        help="Analyze all split files (train/val/test) in data/processed/",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./outputs/reports",
        help="Directory to save analysis outputs (default: ./outputs/reports)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        default=True,
        help="Generate distribution plots (default: True)",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        default=False,
        help="Save statistics as JSON file",
    )

    return parser.parse_args()


def analyze_single_file(
    filepath: str,
    output_dir: Path,
    logger,
    generate_plot: bool = True,
    save_json: bool = False,
) -> DataStats:
    """Analyze a single data file.

    Args:
        filepath: Path to the data file.
        output_dir: Directory for output artifacts.
        logger: Logger instance.
        generate_plot: Whether to create distribution charts.
        save_json: Whether to save stats as JSON.

    Returns:
        DataStats object with computed metrics.
    """
    path = Path(filepath)
    logger.info(f"Analyzing: {path.name}")

    # Load data
    loader = DataLoader()
    try:
        data = loader.load(str(path))
    except Exception as e:
        logger.error(f"Failed to load {path}: {e}")
        return DataStats()

    if not data:
        logger.warning(f"No data found in {path}")
        return DataStats()

    # Run analysis
    analyzer = DataAnalyzer()
    stats = analyzer.analyze(data)

    # Generate text report
    report = analyzer.generate_report(data)
    logger.info(f"\n{report}")

    # Save report to file
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    report_file = output_dir / f"{stem}_analysis.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"Report saved: {report_file}")

    # Generate distribution plot
    if generate_plot:
        plot_file = output_dir / f"{stem}_distribution.png"
        analyzer.plot_distribution(data, output_path=str(plot_file))
        logger.info(f"Distribution plot saved: {plot_file}")

    # Save stats as JSON
    if save_json:
        json_file = output_dir / f"{stem}_stats.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(stats.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"Statistics JSON saved: {json_file}")

    return stats


def main() -> None:
    """Execute data analysis pipeline."""
    args = parse_args()
    logger = get_logger("data_analysis")

    logger.info("=" * 60)
    logger.info("Data Analysis Pipeline Started")
    logger.info("=" * 60)

    output_dir = Path(args.output_dir)

    if args.all_splits:
        # Analyze all standard split files
        processed_dir = PROJECT_ROOT / "data" / "processed"
        split_files = {
            "train": processed_dir / "train.jsonl",
            "validation": processed_dir / "val.jsonl",
            "test": processed_dir / "test.jsonl",
        }

        all_stats: dict = {}
        for name, filepath in split_files.items():
            if filepath.exists():
                stats = analyze_single_file(
                    str(filepath), output_dir, logger,
                    generate_plot=args.plot, save_json=args.save_json,
                )
                all_stats[name] = stats.to_dict()
            else:
                logger.warning(f"Split file not found: {filepath}")
                all_stats[name] = None

        # Generate comparison summary
        if any(v for v in all_stats.values()):
            summary_file = output_dir / "split_comparison.json"
            with open(summary_file, "w", encoding="utf-8") as f:
                json.dump(all_stats, f, indent=2, ensure_ascii=False)
            logger.info(f"Comparison summary saved: {summary_file}")

    elif args.data:
        # Analyze single file
        analyze_single_file(
            args.data, output_dir, logger,
            generate_plot=args.plot, save_json=args.save_json,
        )
    else:
        logger.error("Please specify --data <file> or --all-splits")
        sys.exit(1)

    logger.success("\nAnalysis completed!")


if __name__ == "__main__":
    main()
