"""
Test suite for DataSplitter module.
Tests train/validation/test splitting functionality.
"""

import json
import sys
from pathlib import Path

import pytest

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_pipeline.splitter import DataSplitter, DatasetSplit


class TestDataSplitter:
    """Test cases for DataSplitter class."""

    @pytest.fixture
    def splitter(self):
        """Create a DataSplitter instance."""
        return DataSplitter(seed=42)

    @pytest.fixture
    def sample_data(self):
        """Sample data for splitting."""
        return [
            {"id": i, "category": ["A", "B", "C"][i % 3]}
            for i in range(100)
        ]

    # === Basic Split Tests ===

    def test_split_ratios_sum_to_one(self, splitter, sample_data):
        """Test that split ratios sum to 1.0."""
        result = splitter.split(sample_data, train_ratio=0.7, val_ratio=0.2)

        ratios = result.split_ratios
        total = sum(ratios.values())
        assert abs(total - 1.0) < 0.01

    def test_split_proportions_approximately_correct(self, splitter, sample_data):
        """Test that split proportions are approximately correct."""
        result = splitter.split(sample_data, train_ratio=0.8, val_ratio=0.1)

        assert len(result.train) == 80
        assert len(result.validation) == 10
        assert len(result.test) == 10

    def test_split_respects_custom_ratios(self, splitter):
        """Test split with custom ratio configuration."""
        data = list(range(1000))
        result = splitter.split(data, train_ratio=0.6, val_ratio=0.3)

        assert len(result.train) == 600
        assert len(result.validation) == 300
        assert len(result.test) == 100

    def test_split_empty_data(self, splitter):
        """Test splitting empty data."""
        result = splitter.split([], train_ratio=0.8, val_ratio=0.1)

        assert len(result.train) == 0
        assert len(result.validation) == 0
        assert len(result.test) == 0

    # === Shuffle Tests ===

    def test_split_without_shuffle(self, splitter, sample_data):
        """Test splitting without shuffling preserves order."""
        result = splitter.split(sample_data, train_ratio=0.8, val_ratio=0.1, shuffle=False)

        # First item should be id=0 in train
        assert result.train[0]["id"] == 0

    def test_split_with_shuffle(self, splitter, sample_data):
        """Test that shuffling produces different order."""
        # Use different seed for second call
        splitter2 = DataSplitter(seed=123)
        result1 = splitter.split(sample_data, train_ratio=0.8, val_ratio=0.1, shuffle=True)
        result2 = splitter2.split(sample_data, train_ratio=0.8, val_ratio=0.1, shuffle=True)

        # Order should be different
        # Note: Could fail by chance, but unlikely with 100 items
        assert result1.train != result2.train

    # === Stratified Split Tests ===

    def test_stratified_split_balances_categories(self, splitter):
        """Test that stratified split maintains category proportions."""
        # Create data with known distribution
        data = (
            [{"category": "A"}] * 50
            + [{"category": "B"}] * 30
            + [{"category": "C"}] * 20
        )

        result = splitter.split(
            data, train_ratio=0.7, val_ratio=0.15, stratify_field="category"
        )

        # Count categories in train
        train_cats = [r["category"] for r in result.train]
        train_a_count = train_cats.count("A")
        train_b_count = train_cats.count("B")
        train_c_count = train_cats.count("C")

        # Should be roughly proportional (7:3:2 ratio * 70 total train)
        assert 30 <= train_a_count <= 40
        assert 15 <= train_b_count <= 25
        assert 10 <= train_c_count <= 18

    def test_stratified_split_handles_missing_field(self, splitter):
        """Test stratified split handles missing stratify field."""
        data = [
            {"category": "A"},
            {"category": "B"},
            {"other": "value"},  # Missing category
        ]

        result = splitter.split(
            data, train_ratio=0.7, val_ratio=0.15, stratify_field="category"
        )

        # Records without the field go to train
        # With 3 samples, only 1 missing category -> at least 1 in train
        assert len(result.train) >= 1
        assert result.total_size == 3

    # === Validation Tests ===

    def test_split_raises_on_invalid_ratios(self, splitter, sample_data):
        """Test that invalid ratios raise ValueError."""
        # Provide explicit test_ratio to avoid auto-calculation
        with pytest.raises(ValueError, match="Split ratios must sum to 1.0"):
            splitter.split(sample_data, train_ratio=0.6, val_ratio=0.3, test_ratio=0.3)

    def test_split_handles_small_dataset(self, splitter):
        """Test splitting very small dataset."""
        data = [{"id": i} for i in range(5)]
        result = splitter.split(data, train_ratio=0.6, val_ratio=0.2)

        assert result.total_size == 5
        # All should have at least some data
        assert len(result.train) >= 2

    # === DatasetSplit Properties Tests ===

    def test_total_size_property(self, splitter, sample_data):
        """Test total_size property."""
        result = splitter.split(sample_data)
        assert result.total_size == 100

    def test_split_ratios_property(self, splitter, sample_data):
        """Test split_ratios property."""
        result = splitter.split(sample_data, train_ratio=0.8, val_ratio=0.1)
        ratios = result.split_ratios

        assert ratios["train"] == pytest.approx(0.8, rel=0.1)
        assert ratios["validation"] == pytest.approx(0.1, rel=0.1)
        assert ratios["test"] == pytest.approx(0.1, rel=0.1)

    def test_summary_text(self, splitter, sample_data):
        """Test summary text generation."""
        result = splitter.split(sample_data)
        summary = result.summary()

        assert "Dataset Split Summary" in summary
        assert "100" in summary  # Total
        assert "Train" in summary
        assert "Val" in summary


class TestDataSplitterSave:
    """Tests for save_splits functionality."""

    @pytest.fixture
    def splitter(self):
        return DataSplitter(seed=42)

    @pytest.fixture
    def temp_output_dir(self, tmp_path):
        """Temporary output directory."""
        return tmp_path / "output"

    def test_save_splits_creates_files(self, splitter, temp_output_dir, sample_data):
        """Test that save_splits creates JSONL files."""
        splits = splitter.split(sample_data, train_ratio=0.8, val_ratio=0.1)
        result = splitter.save_splits(splits, str(temp_output_dir))

        assert result.train_path is not None
        assert result.val_path is not None
        assert result.test_path is not None

        assert (temp_output_dir / "train.jsonl").exists()
        assert (temp_output_dir / "val.jsonl").exists()
        assert (temp_output_dir / "test.jsonl").exists()

    def test_save_splits_with_prefix(self, splitter, temp_output_dir, sample_data):
        """Test save_splits with custom prefix."""
        splits = splitter.split(sample_data)
        splitter.save_splits(splits, str(temp_output_dir), prefix="data")

        assert (temp_output_dir / "data_train.jsonl").exists()
        assert (temp_output_dir / "data_val.jsonl").exists()
        assert (temp_output_dir / "data_test.jsonl").exists()

    def test_saved_data_content(self, splitter, temp_output_dir):
        """Test that saved files contain correct data."""
        data = [
            {"id": 1, "text": "train item"},
            {"id": 2, "text": "val item"},
            {"id": 3, "text": "test item"},
        ]

        # Manually set splits
        splits = DatasetSplit(
            train=[data[0]],
            validation=[data[1]],
            test=[data[2]],
        )

        splitter.save_splits(splits, str(temp_output_dir))

        with open(temp_output_dir / "train.jsonl") as f:
            loaded = json.loads(f.readline())
            assert loaded["id"] == 1

        with open(temp_output_dir / "val.jsonl") as f:
            loaded = json.loads(f.readline())
            assert loaded["id"] == 2


class TestDataSplitterEdgeCases:
    """Edge case tests for DataSplitter."""

    @pytest.fixture
    def splitter(self):
        return DataSplitter(seed=42)

    def test_split_single_item(self, splitter):
        """Test splitting with single item."""
        data = [{"id": 1}]
        result = splitter.split(data, train_ratio=0.7, val_ratio=0.2)
        assert result.total_size == 1
        # Single item handling - with int(1 * 0.7) = 0, item goes to test
        assert result.total_size == 1

    def test_split_all_same_category(self, splitter):
        """Test stratified split with single category."""
        data = [{"category": "A"}] * 10
        result = splitter.split(data, train_ratio=0.7, val_ratio=0.2, stratify_field="category")

        assert result.total_size == 10
        # All should be in train since only one category
        assert len(result.train) == 7
        assert len(result.validation) == 2

    def test_split_zero_train_ratio(self, splitter):
        """Test splitting with zero train ratio."""
        data = [{"id": i} for i in range(10)]
        result = splitter.split(data, train_ratio=0.0, val_ratio=0.5)

        assert len(result.train) == 0
        assert len(result.validation) == 5
        assert len(result.test) == 5
