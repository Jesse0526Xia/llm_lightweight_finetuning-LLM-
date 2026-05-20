"""
Data splitter module.
Handles train/validation/test splitting with stratification support.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class DatasetSplit:
    """Container holding split dataset references.

    Attributes:
        train: Training subset of the data.
        validation: Validation subset of the data.
        test: Test subset of the data.
        train_path: File path for saved training split.
        val_path: File path for saved validation split.
        test_path: File path for saved test split.
    """

    train: List[Dict[str, Any]]
    validation: List[Dict[str, Any]]
    test: List[Dict[str, Any]]
    train_path: Optional[str] = None
    val_path: Optional[str] = None
    test_path: Optional[str] = None

    @property
    def total_size(self) -> int:
        """Total number of samples across all splits."""
        return len(self.train) + len(self.validation) + len(self.test)

    @property
    def split_ratios(self) -> Dict[str, float]:
        """Ratio of each split relative to total size."""
        t = self.total_size or 1
        return {
            "train": len(self.train) / t,
            "validation": len(self.validation) / t,
            "test": len(self.test) / t,
        }

    def summary(self) -> str:
        """Return a human-readable summary of the split."""
        lines: List[str] = []
        lines.append("Dataset Split Summary")
        lines.append("-" * 40)
        lines.append(f"  Total:  {self.total_size:,} samples")
        lines.append(f"  Train:  {len(self.train):,} ({len(self.train)/self.total_size*100:.1f}%)")
        lines.append(f"  Val:    {len(self.validation):,} ({len(self.validation)/self.total_size*100:.1f}%)")
        lines.append(f"  Test:   {len(self.test):,} ({len(self.test)/self.total_size*100:.1f}%)")
        if self.train_path:
            lines.append(f"\n  Train path:  {self.train_path}")
            lines.append(f"  Val path:    {self.val_path}")
            lines.append(f"  Test path:   {self.test_path}")
        return "\n".join(lines)


class DataSplitter:
    """Train/validation/test dataset splitter.

    Splits processed data into training, validation, and test sets
    with configurable ratios and random seed for reproducibility.

    Supports:
    - Random splitting (default)
    - Stratified splitting by a categorical field
    - Saving splits to JSONL files

    Example:
        >>> splitter = DataSplitter(seed=42)
        >>> splits = splitter.split(data, train_ratio=0.8, val_ratio=0.1)
        >>> print(splits.summary())
        >>> splitter.save_splits(splits, output_dir="./data/processed/")
    """

    def __init__(self, seed: int = 42) -> None:
        """Initialize the Data Splitter.

        Args:
            seed: Random seed for reproducible splitting.
        """
        self.seed = seed
        self.rng = random.Random(seed)

    def split(
        self,
        data: List[Dict[str, Any]],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: Optional[float] = None,
        stratify_field: Optional[str] = None,
        shuffle: bool = True,
    ) -> DatasetSplit:
        """Split data into train/validation/test sets.

        Args:
            data: Full dataset to split.
            train_ratio: Proportion for training set (0-1).
            val_ratio: Proportion for validation set (0-1).
            test_ratio: Proportion for test set. Default: 1-train-val.
            stratify_field: Field name for stratified splitting.
                           Attempts balanced class distribution.
            shuffle: Whether to shuffle before splitting.

        Returns:
            DatasetSplit object with the three subsets.

        Raises:
            ValueError: If ratios don't sum to approximately 1.0.
        """
        if test_ratio is None:
            test_ratio = round(1.0 - train_ratio - val_ratio, 6)

        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got: {total:.6f} "
                f"(train={train_ratio}, val={val_ratio}, test={test_ratio})"
            )

        if not data:
            return DatasetSplit(train=[], validation=[], test=[])

        # Optionally shuffle
        working_data = list(data)
        if shuffle:
            self.rng.shuffle(working_data)

        # Stratified or random split
        if stratify_field:
            return self._stratified_split(
                working_data, train_ratio, val_ratio, test_ratio,
                stratify_field,
            )
        else:
            return self._random_split(
                working_data, train_ratio, val_ratio, test_ratio,
            )

    def save_splits(
        self,
        splits: DatasetSplit,
        output_dir: str,
        prefix: str = "",
    ) -> DatasetSplit:
        """Save dataset splits to JSONL files.

        Args:
            splits: DatasetSplit object containing the split data.
            output_dir: Directory to save the split files.
            prefix: Optional filename prefix.

        Returns:
            Updated DatasetSplit with file paths populated.
        """
        import json

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        pfx = f"{prefix}_" if prefix else ""

        # Write train split
        train_file = out_path / f"{pfx}train.jsonl"
        self._write_jsonl(train_file, splits.train)
        splits.train_path = str(train_file)

        # Write validation split
        val_file = out_path / f"{pfx}val.jsonl"
        self._write_jsonl(val_file, splits.validation)
        splits.val_path = str(val_file)

        # Write test split
        test_file = out_path / f"{pfx}test.jsonl"
        self._write_jsonl(test_file, splits.test)
        splits.test_path = str(test_file)

        print(splits.summary())
        print(f"\nSplits saved to: {out_path}")
        return splits

    def _random_split(
        self,
        data: List[Dict[str, Any]],
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
    ) -> DatasetSplit:
        """Perform random splitting.

        Args:
            data: Shuffled data list.
            train_ratio: Train proportion.
            val_ratio: Validation proportion.
            test_ratio: Test proportion.

        Returns:
            DatasetSplit with randomly divided data.
        """
        n = len(data)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        return DatasetSplit(
            train=data[:train_end],
            validation=data[train_end:val_end],
            test=data[val_end:],
        )

    def _stratified_split(
        self,
        data: List[Dict[str, Any]],
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        stratify_field: str,
    ) -> DatasetSplit:
        """Perform stratified splitting by a categorical field.

        Groups data by the stratify field value, then splits each group
        independently according to the specified ratios. This ensures
        proportional representation of each category in every split.

        Args:
            data: Shuffled data list.
            train_ratio: Train proportion.
            val_ratio: Validation proportion.
            test_ratio: Test proportion.
            stratify_field: Field name to stratify on.

        Returns:
            DatasetSplit with stratified divisions.
        """
        from collections import defaultdict

        # Group by stratify field
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        unclassified: List[Dict[str, Any]] = []

        for record in data:
            value = record.get(stratify_field)
            if value is not None:
                groups[str(value)].append(record)
            else:
                unclassified.append(record)

        train: List[Dict[str, Any]] = []
        validation: List[Dict[str, Any]] = []
        test: List[Dict[str, Any]] = []

        # Split each group
        for group_data in groups.values():
            group_split = self._random_split(
                group_data, train_ratio, val_ratio, test_ratio,
            )
            train.extend(group_split.train)
            validation.extend(group_split.validation)
            test.extend(group_split.test)

        # Add unclassified to train (or distribute if needed)
        train.extend(unclassified)

        # Shuffle final results (within-group ordering was preserved)
        self.rng.shuffle(train)
        self.rng.shuffle(validation)
        self.rng.shuffle(test)

        return DatasetSplit(train=train, validation=validation, test=test)

    @staticmethod
    def _write_jsonl(filepath: Path, data: List[Dict[str, Any]]) -> None:
        """Write data list to a JSON Lines file.

        Args:
            filepath: Destination file path.
            data: List of records to write.
        """
        import json

        with open(filepath, "w", encoding="utf-8") as f:
            for record in data:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"  Written {len(data)} records to {filepath.name}")
