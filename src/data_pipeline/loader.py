"""
Multi-format data loader.
Supports JSON, JSONL, and CSV file formats for training data ingestion.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class DataLoader:
    """Multi-format data loader for raw training data.

    Supports loading from JSON, JSONL (JSON Lines), and CSV formats.
    Automatically detects file format based on extension when not specified.

    Example:
        >>> loader = DataLoader()
        >>> data = loader.load("data/raw/train.jsonl", format="jsonl")
        >>> print(f"Loaded {len(data)} samples")
    """

    # Supported format extensions mapping
    FORMAT_EXTENSIONS: Dict[str, List[str]] = {
        "json": [".json"],
        "jsonl": [".jsonl", ".jsonlines"],
        "csv": [".csv"],
    }

    def load(self, path: str, format: Optional[str] = None) -> List[Dict[str, Any]]:
        """Load raw data from a file.

        Args:
            path: Path to the data file.
            format: File format ('json', 'jsonl', 'csv'). If None,
                    auto-detected from file extension.

        Returns:
            List of dictionaries representing each data sample.

        Raises:
            FileNotFoundError: If the input file does not exist.
            ValueError: If the file format is not supported or cannot be detected.
            json.JSONDecodeError: If JSON/JSONL parsing fails.
            csv.Error: If CSV parsing fails.
        """
        filepath = Path(path)
        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        # Auto-detect format if not specified
        if format is None:
            format = self.detect_format(str(filepath))

        # Dispatch to the appropriate loading method
        loaders = {
            "json": self._load_json,
            "jsonl": self._load_jsonl,
            "csv": self._load_csv,
        }
        if format not in loaders:
            supported = ", ".join(loaders.keys())
            raise ValueError(
                f"Unsupported format: '{format}'. Supported formats: {supported}"
            )

        data = loaders[format](filepath)
        return data

    def detect_format(self, path: str) -> str:
        """Auto-detect file format from file extension.

        Args:
            path: Path to the file.

        Returns:
            Detected format string ('json', 'jsonl', or 'csv').

        Raises:
            ValueError: If the file extension does not match any supported format.
        """
        ext = Path(path).suffix.lower()

        for fmt, extensions in self.FORMAT_EXTENSIONS.items():
            if ext in extensions:
                return fmt

        raise ValueError(
            f"Cannot detect file format for '{path}'. "
            f"Supported formats: json (.json), jsonl (.jsonl), csv (.csv)"
        )

    def _load_json(self, path: Path) -> List[Dict[str, Any]]:
        """Load data from a JSON file (array of objects).

        Args:
            path: Path to the JSON file.

        Returns:
            List of data records.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            # Handle single object or dict-of-lists format
            if all(isinstance(v, list) for v in data.values()):
                # Dict of lists (columnar format) - convert to row format
                keys = list(data.keys())
                num_rows = len(data[keys[0]])
                return [
                    {k: data[k][i] for k in keys}
                    for i in range(num_rows)
                ]
            else:
                # Single object - wrap in list
                return [data]
        else:
            raise ValueError(
                f"JSON file must contain an array or object, got: {type(data)}"
            )

    def _load_jsonl(self, path: Path) -> List[Dict[str, Any]]:
        """Load data from a JSON Lines file.

        Each line is a separate JSON object. Empty lines are skipped.
        Lines that fail to parse generate warnings but do not stop loading.

        Args:
            path: Path to the JSONL file.

        Returns:
            List of data records, one per line.
        """
        data: List[Dict[str, Any]] = []
        line_num = 0

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line_num += 1
                line = line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                    data.append(record)
                except json.JSONDecodeError as e:
                    # Log warning but continue loading remaining lines
                    print(
                        f"[Warning] Skipping invalid JSON at line {line_num}: {e}"
                    )

        return data

    def _load_csv(self, path: Path) -> List[Dict[str, Any]]:
        """Load data from a CSV file.

        Uses the first row as header names. All values are loaded as strings;
        type conversion should be handled downstream by the formatter.

        Args:
            path: Path to the CSV file.

        Returns:
            List of data records with column headers as keys.
        """
        data: List[Dict[str, Any]] = []

        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Strip whitespace from values and skip empty rows
                cleaned_row = {
                    k.strip(): v.strip() if v else ""
                    for k, v in row.items()
                }
                if any(cleaned_row.values()):  # Skip completely empty rows
                    data.append(cleaned_row)

        return data

    def batch_load(self, paths: List[str]) -> List[Dict[str, Any]]:
        """Load and merge multiple data files.

        Loads all specified files and concatenates their contents into a
        single dataset. Files can be mixed formats.

        Args:
            paths: List of file paths to load.

        Returns:
            Merged list of all data records from all files.
        """
        all_data: List[Dict[str, Any]] = []

        for path_str in paths:
            path = Path(path_str)
            if not path.exists():
                print(f"[Warning] Skipping non-existent file: {path}")
                continue

            try:
                file_data = self.load(str(path))
                all_data.extend(file_data)
                print(f"[Info] Loaded {len(file_data)} records from {path.name}")
            except Exception as e:
                print(f"[Error] Failed to load {path}: {e}")

        return all_data

    @staticmethod
    def get_sample_preview(data: List[Dict[str, Any]], n: int = 3) -> str:
        """Get a formatted preview of the first N samples.

        Args:
            data: Data records to preview.
            n: Number of samples to show.

        Returns:
            Formatted string preview of the samples.
        """
        preview_lines = [f"=== Sample Preview (showing {min(n, len(data))} of {len(data)} total) ==="]
        for i, record in enumerate(data[:n]):
            preview_lines.append(f"\n--- Sample {i + 1} ---")
            for key, value in record.items():
                value_str = str(value)
                if len(value_str) > 100:
                    value_str = value_str[:100] + "..."
                preview_lines.append(f"  {key}: {value_str}")

        return "\n".join(preview_lines)
