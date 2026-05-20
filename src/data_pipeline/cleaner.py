"""
Data cleaning engine.
Provides deduplication, length filtering, empty field filtering,
and sensitive content filtering for training data quality control.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Set


class DataCleaner:
    """Data cleaning engine for training dataset quality control.

    Performs multiple cleaning operations sequentially:
      1. Remove duplicates based on instruction text
      2. Filter out overly long samples (exceeding sequence length limits)
      3. Filter out empty or whitespace-only fields
      4. Filter out samples containing sensitive/harmful content
      5. Language detection and tagging

    Example:
        >>> cleaner = DataCleaner(max_length=2048)
        >>> clean_data = cleaner.deduplicate(raw_data)
        >>> clean_data = cleaner.filter_length(clean_data, max_len=2000)
        >>> clean_data = cleaner.filter_empty(clean_data)
    """

    # Common Chinese+English sensitive words/patterns for basic filtering
    DEFAULT_SENSITIVE_PATTERNS: List[str] = [
        r"(?i)(?:hack|exploit|vulnerability|0day|shellcode|malware)",
        r"(?i)(?:password|passwd|credential|secret_key)\s*[:=]",
        r"(?:暴力|破解|入侵|攻击|漏洞|黑客|挂马|木马|钓鱼)",
    ]

    def __init__(
        self,
        max_length: int = 2048,
        target_language: Optional[str] = None,
        custom_sensitive_words: Optional[List[str]] = None,
    ) -> None:
        """Initialize the Data Cleaner.

        Args:
            max_length: Maximum allowed character length for instruction+output.
                         Samples exceeding this will be filtered out.
            target_language: Target language code (e.g., 'zh', 'en').
                             Non-target language samples will be flagged.
            custom_sensitive_words: Additional sensitive word patterns to filter.
        """
        self.max_length = max_length
        self.target_language = target_language
        self.sensitive_patterns = list(self.DEFAULT_SENSITIVE_PATTERNS)
        if custom_sensitive_words:
            self.sensitive_patterns.extend(custom_sensitive_words)

        # Statistics tracking
        self.stats: Dict[str, int] = {
            "original_count": 0,
            "duplicates_removed": 0,
            "length_filtered": 0,
            "empty_filtered": 0,
            "sensitive_filtered": 0,
            "final_count": 0,
        }

    def deduplicate(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate samples based on instruction field content.

        Uses MD5 hash of normalized instruction text for efficient comparison.
        Preserves the first occurrence of each unique instruction.

        Args:
            data: Input list of data samples.

        Returns:
            Deduplicated data list with first occurrence preserved.
        """
        seen_hashes: Set[str] = set()
        unique_data: List[Dict[str, Any]] = []
        duplicate_count = 0

        for record in data:
            # Extract instruction field for hashing
            instruction = self._extract_instruction(record)
            if not instruction:
                # If no instruction field, use full record hash
                record_hash = hashlib.md5(
                    str(record).encode("utf-8")
                ).hexdigest()
            else:
                record_hash = hashlib.md5(
                    instruction.strip().lower().encode("utf-8")
                ).hexdigest()

            if record_hash not in seen_hashes:
                seen_hashes.add(record_hash)
                unique_data.append(record)
            else:
                duplicate_count += 1

        self.stats["duplicates_removed"] = duplicate_count
        return unique_data

    def filter_length(
        self,
        data: List[Dict[str, Any]],
        max_len: Optional[int] = None,
        threshold_ratio: float = 0.95,
    ) -> List[Dict[str, Any]]:
        """Filter out samples that exceed maximum length threshold.

        Checks combined length of instruction and output fields against
        the limit. The threshold ratio allows some slack (default 95% of max).

        Args:
            data: Input list of data samples.
            max_len: Maximum allowed length. Uses instance default if None.
            threshold_ratio: Fraction of max_len to use as effective threshold.

        Returns:
            Filtered data list within length constraints.
        """
        effective_max = (max_len or self.max_length) * threshold_ratio
        filtered_data: List[Dict[str, Any]] = []
        removed_count = 0

        for record in data:
            combined_text = self._get_combined_text(record)
            if len(combined_text) <= effective_max:
                filtered_data.append(record)
            else:
                removed_count += 1

        self.stats["length_filtered"] += removed_count
        return filtered_data

    def filter_empty(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter out records with empty or whitespace-only fields.

        A record is removed if its instruction or output field is empty,
        contains only whitespace, or has null/None values.

        Args:
            data: Input list of data samples.

        Returns:
            Filtered data list without empty records.
        """
        filtered_data: List[Dict[str, Any]] = []
        removed_count = 0

        for record in data:
            if self._has_valid_fields(record):
                filtered_data.append(record)
            else:
                removed_count += 1

        self.stats["empty_filtered"] += removed_count
        return filtered_data

    def filter_sensitive(self, data: List[Dict[str, Any]]) -> List[Dict[str,Any]]:
        """Filter out samples matching sensitive content patterns.

        Scans instruction and output fields against configured regex
        patterns for potentially harmful or inappropriate content.

        Args:
            data: Input list of data samples.

        Returns:
            Filtered data list without sensitive content matches.
        """
        compiled_patterns = [
            re.compile(p) for p in self.sensitive_patterns
        ]
        filtered_data: List[Dict[str, Any]] = []
        removed_count = 0

        for record in data:
            text_to_check = self._get_combined_text(record)
            is_sensitive = False

            for pattern in compiled_patterns:
                if pattern.search(text_to_check):
                    is_sensitive = True
                    break

            if not is_sensitive:
                filtered_data.append(record)
            else:
                removed_count += 1

        self.stats["sensitive_filtered"] += removed_count
        return filtered_data

    def detect_language(self, data: List[Dict[str, Any]]) -> List[Dict[str,Any]]:
        """Detect language of each sample and tag non-target language entries.

        Adds a '_detected_lang' field to each record. Records where the
        detected language differs from target_language are flagged but NOT
        removed (only tagged with '_lang_warning').

        Args:
            data: Input list of data samples.

        Returns:
            Data list with language detection fields added.
        """
        try:
            from langdetect import detect, LangDetectException
        except ImportError:
            print("[Warning] langdetect not installed. "
                  "Install with: pip install langdetect")
            return data

        for record in data:
            text = self._extract_instruction(record) or ""
            if not text:
                record["_detected_lang"] = "unknown"
                continue

            try:
                detected = detect(text)
                record["_detected_lang"] = detected

                if (
                    self.target_language
                    and detected != self.target_language
                ):
                    record["_lang_warning"] = (
                        f"Expected {self.target_language}, got {detected}"
                    )
            except LangDetectException:
                record["_detected_lang"] = "unknown"

        return data

    def clean_all(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run the full cleaning pipeline on the data.

        Applies all cleaning operations in order:
          1. Deduplication
          2. Empty field filtering
          3. Length filtering
          4. Sensitive content filtering
          5. Language detection (tagging only)

        Updates internal statistics after all operations.

        Args:
            data: Raw input data samples.

        Returns:
            Fully cleaned data list.
        """
        self.stats["original_count"] = len(data)

        # Apply cleaning pipeline in order
        result = self.deduplicate(data)
        result = self.filter_empty(result)
        result = self.filter_length(result)
        result = self.filter_sensitive(result)
        result = self.detect_language(result)

        self.stats["final_count"] = len(result)
        self._print_summary()

        return result

    def get_stats(self) -> Dict[str, int]:
        """Return the cleaning statistics dictionary."""
        return dict(self.stats)

    def _extract_instruction(self, record: Dict[str, Any]) -> Optional[str]:
        """Extract instruction text from a record.

        Supports multiple common field names: instruction, question,
        prompt, input, query, user.

        Args:
            record: Data record dictionary.

        Returns:
            Instruction text string, or None if no instruction field found.
        """
        instruction_keys = [
            "instruction", "question", "prompt",
            "input", "query", "user", "human",
        ]
        for key in instruction_keys:
            if key in record and record[key]:
                return str(record[key]).strip()
        return None

    def _get_combined_text(self, record: Dict[str, Any]) -> str:
        """Combine instruction and output text for length checking.

        Args:
            record: Data record dictionary.

        Returns:
            Combined text of instruction and output fields.
        """
        parts: List[str] = []

        # Get instruction
        instruction = self._extract_instruction(record)
        if instruction:
            parts.append(instruction)

        # Get output / answer / response
        output_keys = ["output", "answer", "response", "target", "gpt", "assistant"]
        for key in output_keys:
            if key in record and record[key]:
                parts.append(str(record[key]).strip())
                break

        return " ".join(parts)

    def _has_valid_fields(self, record: Dict[str, Any]) -> bool:
        """Check if a record has non-empty required fields.

        A valid record must have a non-empty instruction AND output field.

        Args:
            record: Data record dictionary.

        Returns:
            True if the record passes validation.
        """
        instruction = self._extract_instruction(record)
        if not instruction or not instruction.strip():
            return False

        output_keys = ["output", "answer", "response", "target", "gpt", "assistant"]
        for key in output_keys:
            if key in record and record[key]:
                val = str(record[key]).strip()
                if val:
                    return True

        return False

    def _print_summary(self) -> None:
        """Print a summary of cleaning statistics to console."""
        print("\n" + "=" * 50)
        print("Data Cleaning Summary")
        print("=" * 50)
        print(f"Original samples:     {self.stats['original_count']}")
        print(f"Duplicates removed:   {self.stats['duplicates_removed']}")
        print(f"Empty records removed:{self.stats['empty_filtered']}")
        print(f"Length-filtered:      {self.stats['length_filtered']}")
        print(f"Sensitive-filtered:   {self.stats['sensitive_filtered']}")
        print("-" * 50)
        print(f"Final samples:        {self.stats['final_count']}")
        retention = (
            (self.stats['final_count'] / max(self.stats['original_count'], 1)) * 100
        )
        print(f"Retention rate:       {retention:.1f}%")
        print("=" * 50 + "\n")
