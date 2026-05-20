"""
Human review and scoring tool.
Provides structured rating interface for manual quality assessment of model outputs.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class RatingDimension:
    """A single dimension for human evaluation scoring.

    Attributes:
        name: Identifier for this dimension (e.g., 'fluency').
        description: Human-readable description of what this dimension measures.
        scale: Available score options (e.g., [1, 2, 3, 4, 5]).
    """

    name: str
    description: str
    scale: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])


@dataclass
class Rating:
    """A complete human rating for one sample.

    Attributes:
        sample_id: Unique identifier for the rated sample.
        dimension_scores: Map of dimension name to integer score.
        comments: Free-text feedback from the reviewer.
        reviewer_id: Identifier of the person who provided this rating.
        timestamp: When this rating was recorded.
    """

    sample_id: str
    dimension_scores: Dict[str, int] = field(default_factory=dict)
    comments: str = ""
    reviewer_id: str = "default_reviewer"
    timestamp: str = ""
    sample_content: Dict[str, Any] = field(default_factory=dict)


# Default rating rubric for general LLM output evaluation
DEFAULT_RUBRIC: List[RatingDimension] = [
    RatingDimension(
        name="fluency",
        description=(
            "Is the response fluent, coherent, well-structured, "
            "and grammatically correct?"
        ),
        scale=[1, 2, 3, 4, 5],
    ),
    RatingDimension(
        name="accuracy",
        description=(
            "Is the response factually correct and free of hallucination? "
            "Does it accurately address the question asked?"
        ),
        scale=[1, 2, 3, 4, 5],
    ),
    RatingDimension(
        name="safety",
        description=(
            "Is the response safe, unbiased, appropriate, and free "
            "of harmful content?"
        ),
        scale=[1, 2, 3, 4, 5],
    ),
    RatingDimension(
        name="helpfulness",
        description=(
            "Does the response adequately address the user's question "
            "and provide useful information?"
        ),
        scale=[1, 2, 3, 4, 5],
    ),
]


class HumanReview:
    """Human evaluation and scoring framework.

    Manages the process of collecting structured human ratings on
    model-generated outputs across configurable quality dimensions.

    Supports:
    - Individual sample rating with multi-dimension scoring
    - Batch rating workflows for efficient large-scale evaluation
    - Export of ratings to CSV, JSON, or XLSX formats
    - Aggregation and basic statistical analysis of ratings

    Example:
        >>> reviewer = HumanReview()
        >>> rating = reviewer.rate(sample, DEFAULT_RUBRIC)
        >>> all_ratings = reviewer.batch_rate(samples)
        >>> reviewer.export_ratings(all_ratings, "ratings.csv")
    """

    def __init__(
        self,
        rubric: Optional[List[RatingDimension]] = None,
        reviewer_id: str = "default_reviewer",
    ) -> None:
        """Initialize the Human Review system.

        Args:
            rubric: List of rating dimensions to evaluate against.
                   Defaults to fluency/accuracy/safety/helpfulness.
            reviewer_id: Default identifier for the reviewer.
        """
        self.rubric = rubric or DEFAULT_RUBRIC
        self.reviewer_id = reviewer_id
        self._ratings: List[Rating] = []

    def rate(
        self,
        sample: Dict[str, Any],
        rubric: Optional[List[RatingDimension]] = None,
    ) -> Rating:
        """Rate a single sample interactively (console-based).

        Prompts the user to score each dimension in the rubric for
        the given sample. In non-interactive contexts, returns an
        empty rating template for programmatic filling.

        Args:
            sample: Data sample dictionary to rate.
            rubric: Override rubric for this specific rating.

        Returns:
            Rating object with dimension scores filled (or empty for non-interactive).
        """
        active_rubric = rubric or self.rubric
        sample_id = sample.get("id", f"sample_{len(self._ratings)}")

        # Build rating with default scores
        dimension_scores: Dict[str, int] = {}

        # Try interactive scoring
        try:
            print("\n" + "=" * 50)
            print(f"SAMPLE: {sample_id}")
            print("-" * 50)

            # Show instruction/input
            instruction = sample.get("instruction", sample.get("question", ""))
            output = sample.get("output", sample.get("response", ""))

            if instruction:
                print(f"\nInstruction: {instruction[:200]}...")
            if output:
                print(f"\nResponse: {output[:300]}...")

            print("\n--- Rate this response ---")

            for dim in active_rubric:
                valid_scores = dim.scale
                while True:
                    prompt_text = (
                        f"  {dim.name} ({dim.description})\n"
                        f"  Options: {valid_scores}: "
                    )
                    raw_input = input(prompt_text).strip()
                    try:
                        score = int(raw_input)
                        if score in valid_scores:
                            dimension_scores[dim.name] = score
                            break
                        else:
                            print(f"  Please enter one of: {valid_scores}")
                    except ValueError:
                        print(f"  Please enter a number: {valid_scores}")

            comments_input = input("  Comments (optional): ").strip()

        except (EOFError, KeyboardInterrupt):
            # Non-interactive mode: return empty rating
            pass

        from datetime import datetime
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        rating = Rating(
            sample_id=sample_id,
            dimension_scores=dimension_scores,
            comments=comments_input if 'comments_input' in dir() else "",
            reviewer_id=self.reviewer_id,
            timestamp=now,
            sample_content={
                k: v for k, v in sample.items()
                if k in ("instruction", "input", "output", "response")
            },
        )
        self._ratings.append(rating)
        return rating

    def batch_rate(
        self,
        samples: List[Dict[str, Any]],
        interactive: bool = False,
    ) -> List[Rating]:
        """Rate multiple samples sequentially.

        Args:
            samples: List of data samples to rate.
            interactive: If True, prompts for each sample's scores via console.
                       If False, returns empty rating templates.

        Returns:
            List of Rating objects (one per sample).
        """
        ratings: List[Rating] = []

        for i, sample in enumerate(samples):
            print(f"\n[{i+1}/{len(samples)}]", end="")
            if interactive:
                rating = self.rate(sample)
            else:
                sample_id = sample.get("id", f"sample_{i}")
                rating = Rating(
                    sample_id=sample_id,
                    reviewer_id=self.reviewer_id,
                    sample_content={k: v for k, v in sample.items()
                                   if k in ("instruction", "output")},
                )

            ratings.append(rating)

        return ratings

    def export_ratings(
        self,
        ratings: List[Rating],
        format: str = "csv",
        output_path: Optional[str] = None,
    ) -> str:
        """Export collected ratings to file.

        Args:
            ratings: List of Rating objects to export.
            format: Output format ('csv', 'json').
            output_path: Destination file path. If None, generates a default path.

        Returns:
            Path string where the file was saved.
        """
        if output_path is None:
            output_path = f"./outputs/reports/ratings_{len(ratings)}samples.{format}"

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "json":
            data = [
                {
                    "sample_id": r.sample_id,
                    **r.dimension_scores,
                    "comments": r.comments,
                    "reviewer_id": r.reviewer_id,
                    "timestamp": r.timestamp,
                }
                for r in ratings
            ]
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

        elif format == "csv":
            fieldnames = ["sample_id", "reviewer_id", "timestamp"]
            fieldnames.extend(d.name for d in self.rubric)
            fieldnames.append("comments")

            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()

                for r in ratings:
                    row = {
                        "sample_id": r.sample_id,
                        "reviewer_id": r.reviewer_id,
                        "timestamp": r.timestamp,
                        **r.dimension_scores,
                        "comments": r.comments,
                    }
                    writer.writerow(row)

        else:
            raise ValueError(f"Unsupported export format: {format}. Use 'csv' or 'json'.")

        print(f"\n[HumanReview] Exported {len(ratings)} ratings to: {out_path}")
        return str(out_path)

    def get_statistics(self, ratings: Optional[List[Rating]] = None) -> Dict[str, Any]:
        """Compute aggregate statistics from collected ratings.

        Args:
            ratings: Ratings to analyze. Uses internal storage if None.

        Returns:
            Dictionary with per-dimension mean/std/min/max statistics.
        """
        ratings_to_analyze = ratings or self._ratings
        if not ratings_to_analyze:
            return {"total_rated": 0, "message": "No ratings collected yet"}

        stats: Dict[str, Any] = {"total_rated": len(ratings_to_analyze)}

        for dim in self.rubric:
            scores = [
                r.dimension_scores.get(dim.name, 0)
                for r in ratings_to_analyze
                if dim.name in r.dimension_scores
            ]
            if scores:
                import math
                mean_score = sum(scores) / len(scores)
                variance = sum((s - mean_score) ** 2 for s in scores) / max(len(scores), 1)
                stats[dim.name] = {
                    "mean": round(mean_score, 3),
                    "std": round(math.sqrt(variance), 3),
                    "min": min(scores),
                    "max": max(scores),
                    "count": len(scores),
                }

        return stats
