#!/usr/bin/env python
"""
Evaluation Script (05_evaluate.py)
=====================================
Runs automated evaluation metrics on a fine-tuned model
and generates a comprehensive evaluation report.

Usage:
    python scripts/05_evaluate.py --model ./outputs/models/merged_hf --test-data data/processed/test.jsonl
    python scripts/05_evaluate.py --config configs/evaluation_config.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.loader import DataLoader
from src.evaluator.metrics import Evaluator, CompareReport
from src.evaluator.human_review import HumanReview, DEFAULT_RUBRIC
from src.evaluator.report_generator import ReportGenerator
from src.utils.config import ConfigManager
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate a fine-tuned model and generate reports",
    )

    # Model paths
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="Path to fine-tuned (or merged) model")
    parser.add_argument("--base-model", "-b", type=str, default=None,
                        help="Path to base model for comparison (optional)")
    parser.add_argument("--adapter", type=str, default=None,
                        help="Path to LoRA adapter (if not merged)")

    # Data
    parser.add_argument("--test-data", "-t", type=str, default=None,
                        help="Test data JSONL file")

    # Config
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="Evaluation config YAML path")
    parser.add_argument("--output-dir", "-o", type=str,
                        default="./outputs/reports",
                        help="Output directory for reports")

    # Options
    parser.add_argument("--num-samples", "-n", type=int, default=100,
                        help="Number of test samples to evaluate")
    parser.add_argument("--skip-ppl", action="store_true",
                        help="Skip perplexity computation (faster)")
    parser.add_argument("--format", "-f", type=str, default="html",
                        choices=["html", "markdown", "json"],
                        help="Report output format")
    parser.add_argument("--human-review", action="store_true",
                        help="Start interactive human review session after auto eval")

    return parser.parse_args()


def main() -> None:
    """Execute evaluation pipeline."""
    args = parse_args()
    logger = get_logger("evaluate")

    logger.info("=" * 60)
    logger.info("Evaluation Pipeline Started")
    logger.info("=" * 60)

    # Load config
    config: dict = {}
    if args.config:
        config_mgr = ConfigManager(args.config)
        config = config_mgr.config

    output_dir = Path(args.output_dir)

    # === Step 1: Load test data ===
    test_path = args.test_data or config.get("evaluation", {}).get(
        "compare", {}).get("test_data_path"
    )
    if not test_path:
        logger.warning("No test data specified. Using sample dataset.")
        sample = PROJECT_ROOT / "data" / "sample_dataset.jsonl"
        test_path = str(sample) if sample.exists() else None

    if not test_path:
        logger.error("No test data available. Specify --test-data or --use-sample")
        sys.exit(1)

    loader = DataLoader()
    test_data = loader.load(test_path)
    logger.info(f"Loaded {len(test_data)} test samples from: {test_path}")

    # === Step 2: Initialize evaluator ===
    evaluator = Evaluator()

    # === Step 3: Compute metrics ===
    eval_results: dict = {"metrics": {}}

    if not args.skip_ppl and args.model:
        try:
            logger.info(f"Computing perplexity on model: {args.model}")
            from src.inference.model_loader import ModelLoader

            model_loader = ModelLoader(trust_remote_code=True)
            model = model_loader.load_int4(
                args.model if Path(args.model).exists() else args.model
            )
            tokenizer = model_loader.load_tokenizer(args.model)

            ppl = evaluator.calc_perplexity(model, test_data[:args.num_samples])
            eval_results["metrics"]["perplexity"] = ppl
            logger.info(f"Perplexity: {ppl:.4f}")
        except Exception as e:
            logger.warning(f"Perplexity calculation failed: {e}")

    # If we have both models, do comparison
    if args.model and args.base_model:
        try:
            from src.inference.model_loader import ModelLoader

            loader = ModelLoader(trust_remote_code=True)
            base_model = loader.load_int4(args.base_model)
            finetuned_model = loader.load_int4(args.model)

            compare_report = evaluator.compare_models(
                base_model=base_model,
                finetuned_model=finetuned_model,
                test_data=test_data,
                num_samples=args.num_samples,
            )
            eval_results["comparison"] = compare_report
        except Exception as e:
            logger.warning(f"Model comparison failed: {e}")

    # === Step 4: Generate report ===
    report_gen = ReportGenerator()

    if args.format == "html":
        report_path = report_gen.generate_html(
            eval_results, config, str(output_dir / "eval_report.html"),
        )
    elif args.format == "markdown":
        report_path = report_gen.generate_markdown(
            eval_results, config, str(output_dir / "eval_report.md"),
        )
    else:
        report_path = report_gen.generate_json(
            eval_results, config, str(output_dir / "eval_report.json"),
        )

    logger.success(f"Evaluation report saved to: {report_path}")

    # === Step 5: Optional human review ===
    if args.human_review:
        logger.info("\nStarting interactive human review session...")
        reviewer = HumanReview(rubric=DEFAULT_RUBRIC)
        reviewer.batch_rate(test_data[:min(10, len(test_data))], interactive=True)
        reviewer.export_ratings(reviewer._ratings, "csv",
                               str(output_dir / "ratings.csv"))
        stats = reviewer.get_statistics()
        logger.info(f"\nHuman Review Stats: {json.dumps(stats, indent=2)}")

    logger.success("=" * 60)
    logger.success("Evaluation Pipeline Completed!")
    logger.success("=" * 60)


if __name__ == "__main__":
    main()
