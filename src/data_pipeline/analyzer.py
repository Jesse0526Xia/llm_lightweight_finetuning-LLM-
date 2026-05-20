"""
Data analyzer module.
Provides statistical analysis, distribution visualization, and diversity
scoring for training datasets.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    from langdetect import detect, LangDetectException
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False


@dataclass
class DataStats:
    """Container for dataset statistical information.

    Attributes:
        total_samples: Total number of samples in the dataset.
        avg_instruction_length: Average character length of instructions.
        avg_output_length: Average character length of outputs.
        max_instruction_length: Longest instruction character count.
        min_instruction_length: Shortest instruction character count.
        avg_total_length: Average combined instruction+output length.
        language_distribution: Count per detected language.
        field_completeness: Percentage of non-empty values per field.
        estimated_tokens: Estimated token count (chars / ~1.7 for Chinese).
        diversity_score: Text uniqueness score (0-1).
    """

    total_samples: int = 0
    avg_instruction_length: float = 0.0
    avg_output_length: float = 0.0
    max_instruction_length: int = 0
    min_instruction_length: int = 0
    avg_total_length: float = 0.0
    median_instruction_length: float = 0.0
    median_output_length: float = 0.0
    std_instruction_length: float = 0.0
    std_output_length: float = 0.0
    language_distribution: Dict[str, int] = field(default_factory=dict)
    field_completeness: Dict[str, float] = field(default_factory=dict)
    estimated_tokens: int = 0
    diversity_score: float = 0.0
    duplicate_rate: float = 0.0
    empty_field_rate: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to plain dictionary for serialization."""
        return {
            "total_samples": self.total_samples,
            "avg_instruction_length": round(self.avg_instruction_length, 2),
            "avg_output_length": round(self.avg_output_length, 2),
            "max_instruction_length": self.max_instruction_length,
            "min_instruction_length": self.min_instruction_length,
            "avg_total_length": round(self.avg_total_length, 2),
            "median_instruction_length": round(self.median_instruction_length, 2),
            "median_output_length": round(self.median_output_length, 2),
            "std_instruction_length": round(self.std_instruction_length, 2),
            "std_output_length": round(self.std_output_length, 2),
            "language_distribution": self.language_distribution,
            "field_completeness": {
                k: round(v, 4) for k, v in self.field_completeness.items()
            },
            "estimated_tokens": self.estimated_tokens,
            "diversity_score": round(self.diversity_score, 4),
            "duplicate_rate": round(self.duplicate_rate, 4),
            "empty_field_rate": round(self.empty_field_rate, 4),
        }


class DataAnalyzer:
    """Data quality analyzer and statistic generator.

    Provides comprehensive analysis of training datasets including:
    - Basic counts and lengths (mean, median, min, max, std)
    - Language distribution detection
    - Field completeness checking
    - Token estimation
    - Diversity scoring (based on n-gram overlap)
    - Distribution visualization (requires matplotlib)

    Example:
        >>> analyzer = DataAnalyzer()
        >>> stats = analyzer.analyze(training_data)
        >>> print(stats.total_samples)
        >>> fig = analyzer.plot_distribution(training_data)
    """

    def __init__(self, chars_per_token: float = 1.7) -> None:
        """Initialize the Data Analyzer.

        Args:
            chars_per_token: Estimated characters per token for Chinese text.
                            Default 1.7 accounts for CJK characters.
        """
        self.chars_per_token = chars_per_token

    def analyze(self, data: List[Dict[str, Any]]) -> DataStats:
        """Perform comprehensive data analysis.

        Computes all available statistics on the input dataset.

        Args:
            data: List of data samples (dictionaries).

        Returns:
            DataStats object containing all computed metrics.
        """
        stats = DataStats(total_samples=len(data))

        if not data:
            return stats

        # Extract field lengths
        instr_lengths: List[int] = []
        output_lengths: List[int] = []
        total_lengths: List[int] = []
        all_fields: set = set()

        for record in data:
            all_fields.update(record.keys())

            # Instruction length
            instr = self._get_instruction(record)
            ilen = len(instr) if instr else 0
            instr_lengths.append(ilen)

            # Output length
            output = self._get_output(record)
            olen = len(output) if output else 0
            output_lengths.append(olen)

            # Total length
            total_lengths.append(ilen + olen)

        # Compute basic statistics
        stats.avg_instruction_length = self._mean(instr_lengths)
        stats.avg_output_length = self._mean(output_lengths)
        stats.avg_total_length = self._mean(total_lengths)
        stats.max_instruction_length = max(instr_lengths) if instr_lengths else 0
        stats.min_instruction_length = min(instr_lengths) if instr_lengths else 0
        stats.median_instruction_length = self._median(instr_lengths)
        stats.median_output_length = self._median(output_lengths)
        stats.std_instruction_length = self._std(instr_lengths)
        stats.std_output_length = self._std(output_lengths)

        # Estimated tokens
        total_chars = sum(total_lengths)
        stats.estimated_tokens = int(total_chars / self.chars_per_token)

        # Language distribution
        stats.language_distribution = self._detect_languages(data)

        # Field completeness
        stats.field_completeness = self._compute_field_completeness(data, all_fields)

        # Diversity score
        stats.diversity_score = self.check_diversity(data)

        # Duplicate rate (exact instruction match)
        if instr_instructions := [self._get_instruction(r) for r in data if self._get_instruction(r)]:
            counter = Counter(instr_instructions)
            duplicates = sum(count - 1 for count in counter.values() if count > 1)
            stats.duplicate_rate = duplicates / len(instr_instructions) if instr_instructions else 0.0

        # Empty field rate
        empty_count = sum(
            1 for r in data
            if not self._get_instruction(r) or not self._get_output(r)
        )
        stats.empty_field_rate = empty_count / len(data) if data else 0.0

        return stats

    def plot_distribution(
        self,
        data: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        figsize: tuple = (12, 8),
    ) -> Optional[Any]:
        """Plot data distribution charts.

        Generates a figure with subplots showing:
        1. Instruction length histogram
        2. Output length histogram
        3. Length scatter plot
        4. Language distribution bar chart (if applicable)

        Args:
            data: Dataset to visualize.
            output_path: Save path for the figure image. If None, returns figure.
            figsize: Figure size (width, height) in inches.

        Returns:
            Matplotlib Figure object if matplotlib is installed, else None.
        """
        if not HAS_MATPLOTLIB:
            print("[Warning] matplotlib not installed. "
                  "Install with: pip install matplotlib")
            return None

        if not data:
            return None

        instr_lengths = [len(self._get_instruction(r) or "") for r in data]
        output_lengths = [len(self._get_output(r) or "") for r in data]

        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle("Dataset Distribution Analysis", fontsize=14, fontweight="bold")

        # 1. Instruction length histogram
        ax1 = axes[0, 0]
        ax1.hist(instr_lengths, bins=30, color="#3498db", edgecolor="white", alpha=0.8)
        ax1.set_title("Instruction Length Distribution")
        ax1.set_xlabel("Character Length")
        ax1.set_ylabel("Frequency")
        ax1.axvline(self._mean(instr_lengths), color="red", linestyle="--",
                     label=f"Mean: {self._mean(instr_lengths):.0f}")
        ax1.legend(fontsize=8)

        # 2. Output length histogram
        ax2 = axes[0, 1]
        ax2.hist(output_lengths, bins=30, color="#2ecc71", edgecolor="white", alpha=0.8)
        ax2.set_title("Output Length Distribution")
        ax2.set_xlabel("Character Length")
        ax2.set_ylabel("Frequency")
        ax2.axvline(self._mean(output_lengths), color="red", linestyle="--",
                     label=f"Mean: {self._mean(output_lengths):.0f}")
        ax2.legend(fontsize=8)

        # 3. Scatter: instruction vs output length
        ax3 = axes[1, 0]
        ax3.scatter(instr_lengths, output_lengths, alpha=0.5, s=10, c="#9b59b6")
        ax3.set_title("Instruction vs Output Length")
        ax3.set_xlabel("Instruction Length")
        ax3.set_ylabel("Output Length")

        # 4. Language distribution
        ax4 = axes[1, 1]
        lang_dist = self._detect_languages(data)
        if lang_dist:
            langs = list(lang_dist.keys())
            counts = list(lang_dist.values())
            bars = ax4.bar(langs, counts, color=["#e74c3c", "#f39c12", "#3498db"])
            ax4.set_title("Language Distribution")
            ax4.set_xlabel("Language")
            ax4.set_ylabel("Count")
            for bar, count in zip(bars, counts):
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        str(count), ha="center", va="bottom", fontsize=9)
        else:
            ax4.text(0.5, 0.5, "No language data available",
                    ha="center", va="center", transform=ax4.transAxes)
            ax4.set_title("Language Distribution")

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            return None
        else:
            return fig

    def check_diversity(self, data: List[Dict[str, Any]]) -> float:
        """Calculate dataset diversity score.

        Uses bigram overlap ratio to measure text diversity.
        Score ranges from 0.0 (all identical) to 1.0 (all unique).

        Algorithm:
          1. Extract bigrams from each instruction
          2. Count unique vs total bigrams
          3. Diversity = unique_bigrams / total_bigrams

        Args:
            data: Dataset to analyze.

        Returns:
            Diversity score between 0.0 and 1.0.
        """
        if not data:
            return 0.0

        all_bigrams: set = set()
        total_bigrams: int = 0

        for record in data:
            instruction = self._get_instruction(record)
            if not instruction or len(instruction) < 2:
                continue

            words = instruction.lower().split()
            bigrams_set = set(zip(words[:-1], words[1:]))
            all_bigrams.update(bigrams_set)
            total_bigrams += len(bigrams_set)

        if total_bigrams == 0:
            return 0.0

        return len(all_bigrams) / total_bigrams

    def generate_report(self, data: List[Dict[str, Any]]) -> str:
        """Generate a human-readable text report of data statistics.

        Args:
            data: Dataset to analyze.

        Returns:
            Formatted multi-line string report.
        """
        stats = self.analyze(data)

        lines: List[str] = []
        lines.append("=" * 60)
        lines.append("DATA QUALITY ANALYSIS REPORT")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"Total Samples:           {stats.total_samples:,}")
        lines.append(f"Estimated Tokens:         {stats.estimated_tokens:,}")
        lines.append("")
        lines.append("--- Instruction Length ---")
        lines.append(f"  Mean:                   {stats.avg_instruction_length:.1f}")
        lines.append(f"  Median:                 {stats.median_instruction_length:.1f}")
        lines.append(f"  Std Dev:                {stats.std_instruction_length:.1f}")
        lines.append(f"  Min:                    {stats.min_instruction_length}")
        lines.append(f"  Max:                    {stats.max_instruction_length}")
        lines.append("")
        lines.append("--- Output Length ---")
        lines.append(f"  Mean:                   {stats.avg_output_length:.1f}")
        lines.append(f"  Median:                 {stats.median_output_length:.1f}")
        lines.append(f"  Std Dev:                {stats.std_output_length:.1f}")
        lines.append("")
        lines.append(f"Avg Total Length:         {stats.avg_total_length:.1f}")
        lines.append(f"Diversity Score:          {stats.diversity_score:.4f}")
        lines.append(f"Duplicate Rate:           {stats.duplicate_rate:.4f}")
        lines.append(f"Empty Field Rate:         {stats.empty_field_rate:.4f}")
        lines.append("")

        if stats.language_distribution:
            lines.append("--- Language Distribution ---")
            for lang, count in sorted(
                stats.language_distribution.items(), key=lambda x: -x[1]
            ):
                pct = (count / stats.total_samples) * 100
                lines.append(f"  {lang}: {count:,} ({pct:.1f}%)")
            lines.append("")

        if stats.field_completeness:
            lines.append("--- Field Completeness ---")
            for fld, completeness in sorted(
                stats.field_completeness.items(), key=lambda x: x[1]
            ):
                status = "OK" if completeness >= 0.9 else "WARN" if completeness >= 0.5 else "BAD"
                lines.append(f"  {fld}: {completeness*100:.1f}% [{status}]")
            lines.append("")

        # Quality assessment
        lines.append("--- Quality Assessment ---")
        issues: List[str] = []
        if stats.empty_field_rate > 0.1:
            issues.append(f"High empty field rate ({stats.empty_field_rate*100:.1f}%)")
        if stats.duplicate_rate > 0.05:
            issues.append(f"High duplicate rate ({stats.duplicate_rate*100:.1f}%)")
        if stats.diversity_score < 0.5:
            issues.append(f"Low diversity score ({stats.diversity_score:.2f})")
        if stats.avg_total_length > 3000:
            issues.append(f"Long average length ({stats.avg_total_length:.0f} chars)")

        if issues:
            for issue in issues:
                lines.append(f"  [!] {issue}")
        else:
            lines.append("  [OK] No significant quality issues detected")

        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)

    @staticmethod
    def _get_instruction(record: Dict[str, Any]) -> Optional[str]:
        """Extract instruction text from a record."""
        for key in ["instruction", "question", "prompt", "query", "user"]:
            if key in record and record[key]:
                return str(record[key]).strip()
        return None

    @staticmethod
    def _get_output(record: Dict[str, Any]) -> Optional[str]:
        """Extract output text from a record."""
        for key in ["output", "answer", "response", "target", "gpt", "assistant"]:
            if key in record and record[key]:
                return str(record[key]).strip()
        return None

    @staticmethod
    def _mean(values: List[int]) -> float:
        """Compute arithmetic mean."""
        if not values:
            return 0.0
        return sum(values) / len(values)

    @staticmethod
    def _median(values: List[int]) -> float:
        """Compute median value."""
        if not values:
            return 0.0
        sorted_vals = sorted(values)
        n = len(sorted_vals)
        mid = n // 2
        if n % 2 == 0:
            return (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0
        return float(sorted_vals[mid])

    @staticmethod
    def _std(values: List[int]) -> float:
        """Compute population standard deviation."""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return math.sqrt(variance)

    def _detect_languages(self, data: List[Dict[str, Any]]) -> Dict[str, int]:
        """Detect languages present in the dataset.

        Args:
            data: Dataset samples.

        Returns:
            Dictionary mapping language codes to sample counts.
        """
        if not HAS_LANGDETECT:
            return {}

        lang_counts: Dict[str, int] = {}
        for record in data:
            text = self._get_instruction(record) or self._get_output(record) or ""
            if not text or len(text) < 10:
                lang_counts.setdefault("unknown", lang_counts.get("unknown", 0) + 1)
                continue

            try:
                lang = detect(text)
                lang_counts[lang] = lang_counts.get(lang, 0) + 1
            except LangDetectException:
                lang_counts.setdefault("unknown", lang_counts.get("unknown", 0) + 1)

        return lang_counts

    def _compute_field_completeness(
        self, data: List[Dict[str, Any]], all_fields: set
    ) -> Dict[str, float]:
        """Compute non-empty rate per field across the dataset.

        Args:
            data: Dataset samples.
            all_fields: Set of all field names seen in the data.

        Returns:
            Dictionary mapping field names to completeness ratios (0-1).
        """
        completeness: Dict[str, float] = {}
        n = len(data)
        if n == 0:
            return completeness

        # Skip internal/meta fields
        skip_prefixes = ("_meta_", "_detected_", "_lang_", "_template_")

        for field_name in sorted(all_fields):
            if any(field_name.startswith(p) for p in skip_prefixes):
                continue

            non_empty = sum(
                1 for r in data
                if field_name in r
                and r[field_name] is not None
                and str(r[field_name]).strip()
            )
            completeness[field_name] = non_empty / n

        return completeness
