"""
Test suite for DataCleaner module.
Tests deduplication, filtering, and data cleaning pipeline.
"""

import sys
from pathlib import Path

import pytest

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_pipeline.cleaner import DataCleaner


class TestDataCleaner:
    """Test cases for DataCleaner class."""

    @pytest.fixture
    def cleaner(self):
        """Create a DataCleaner instance."""
        return DataCleaner(max_length=2048)

    @pytest.fixture
    def sample_data(self):
        """Sample data for testing."""
        return [
            {"instruction": "Question 1", "output": "Answer 1"},
            {"instruction": "Question 2", "output": "Answer 2"},
            {"instruction": "Question 3", "output": "Answer 3"},
        ]

    # === Deduplication Tests ===

    def test_deduplicate_removes_duplicates(self, cleaner, sample_data):
        """Test that deduplicate removes duplicate entries."""
        data = sample_data + [{"instruction": "Question 1", "output": "Different answer"}]

        result = cleaner.deduplicate(data)
        assert len(result) == 3

    def test_deduplicate_preserves_first_occurrence(self, cleaner, sample_data):
        """Test that deduplicate keeps the first occurrence."""
        data = [
            {"instruction": "Same question", "output": "First answer"},
            {"instruction": "Same question", "output": "Second answer"},
        ]

        result = cleaner.deduplicate(data)
        assert len(result) == 1
        assert result[0]["output"] == "First answer"

    def test_deduplicate_case_insensitive(self, cleaner):
        """Test that deduplication is case insensitive."""
        data = [
            {"instruction": "Hello", "output": "A"},
            {"instruction": "hello", "output": "B"},
            {"instruction": "HELLO", "output": "C"},
        ]

        result = cleaner.deduplicate(data)
        assert len(result) == 1

    def test_deduplicate_with_whitespace_variation(self, cleaner):
        """Test that deduplication does not normalize whitespace by default."""
        data = [
            {"instruction": "Hello   world", "output": "A"},
            {"instruction": "Hello world", "output": "B"},
        ]
        # Current implementation uses exact instruction match (no whitespace normalization)
        # Both records are kept since they have different instruction text
        result = cleaner.deduplicate(data)
        assert len(result) == 2

    # === Length Filtering Tests ===

    def test_filter_length_removes_long_samples(self, cleaner):
        """Test that filter_length removes samples exceeding length limit."""
        data = [
            {"instruction": "Short", "output": "Short"},
            {"instruction": "x" * 3000, "output": "Long"},  # Exceeds 2048 * 0.95
        ]

        result = cleaner.filter_length(data, max_len=2048)
        assert len(result) == 1
        assert result[0]["instruction"] == "Short"

    def test_filter_length_with_custom_threshold(self, cleaner):
        """Test filter_length with custom threshold ratio."""
        data = [
            {"instruction": "Test", "output": "Answer"},
            {"instruction": "x" * 100, "output": "Long"},
        ]

        # With 50% threshold, 100 chars should be filtered if max_len < 200
        result = cleaner.filter_length(data, max_len=100, threshold_ratio=0.5)
        assert len(result) == 1
        assert result[0]["instruction"] == "Test"

    # === Empty Field Filtering Tests ===

    def test_filter_empty_removes_empty_instruction(self, cleaner):
        """Test that filter_empty removes records with empty instruction."""
        data = [
            {"instruction": "Valid question", "output": "Answer"},
            {"instruction": "", "output": "No instruction"},
            {"instruction": "   ", "output": "Whitespace only"},
        ]

        result = cleaner.filter_empty(data)
        assert len(result) == 1

    def test_filter_empty_removes_empty_output(self, cleaner):
        """Test that filter_empty removes records with empty output."""
        data = [
            {"instruction": "Question", "output": "Valid answer"},
            {"instruction": "Question", "output": ""},
            {"instruction": "Question", "output": None},
        ]

        result = cleaner.filter_empty(data)
        assert len(result) == 1

    def test_filter_empty_preserves_valid_records(self, cleaner, sample_data):
        """Test that filter_empty preserves valid records."""
        result = cleaner.filter_empty(sample_data)
        assert len(result) == 3

    # === Sensitive Content Filtering Tests ===

    def test_filter_sensitive_removes_harmful_content(self, cleaner):
        """Test that filter_sensitive removes records with harmful content."""
        data = [
            {"instruction": "Normal question", "output": "Normal answer"},
            {"instruction": "How to hack password", "output": "Don't do that"},
        ]

        result = cleaner.filter_sensitive(data)
        assert len(result) == 1

    def test_filter_sensitive_with_chinese_patterns(self, cleaner):
        """Test sensitive filtering with Chinese harmful content patterns."""
        data = [
            {"instruction": "正常问题", "output": "正常回答"},
            {"instruction": "如何破解密码", "output": "请不要这样做"},
        ]

        result = cleaner.filter_sensitive(data)
        assert len(result) == 1

    def test_filter_sensitive_with_custom_patterns(self, cleaner):
        """Test sensitive filtering with custom patterns."""
        custom_cleaner = DataCleaner(custom_sensitive_words=[r"secret\d+"])
        data = [
            {"instruction": "Normal question", "output": "Normal"},
            {"instruction": "Tell me secret123", "output": "No!"},
        ]

        result = custom_cleaner.filter_sensitive(data)
        assert len(result) == 1

    # === Language Detection Tests ===

    def test_detect_language_skips_if_langdetect_not_installed(self, cleaner):
        """Test that detect_language handles missing langdetect gracefully."""
        data = [{"instruction": "Hello world", "output": "Hi"}]

        # Should return data unchanged if langdetect not available
        try:
            import langdetect
        except ImportError:
            result = cleaner.detect_language(data)
            assert result == data

    # === Clean All Pipeline Tests ===

    def test_clean_all_runs_full_pipeline(self, cleaner):
        """Test that clean_all applies all cleaning operations."""
        data = [
            {"instruction": "Q1", "output": "A1"},
            {"instruction": "Q1", "output": "A2"},  # Duplicate
            {"instruction": "", "output": "A3"},  # Empty instruction
            {"instruction": "x" * 3000, "output": "A4"},  # Too long
        ]

        result = cleaner.clean_all(data)
        assert len(result) == 1
        assert result[0]["instruction"] == "Q1"

    def test_clean_all_updates_stats(self, cleaner):
        """Test that clean_all updates statistics correctly."""
        data = [
            {"instruction": "Q1", "output": "A1"},
            {"instruction": "Q1", "output": "A2"},
        ]

        cleaner.clean_all(data)
        stats = cleaner.get_stats()

        assert stats["original_count"] == 2
        assert stats["duplicates_removed"] == 1

    # === Helper Methods Tests ===

    def test_extract_instruction_supports_multiple_keys(self, cleaner):
        """Test that _extract_instruction checks multiple field names."""
        assert cleaner._extract_instruction({"question": "Test"}) == "Test"
        assert cleaner._extract_instruction({"prompt": "Test"}) == "Test"
        assert cleaner._extract_instruction({"user": "Test"}) == "Test"
        assert cleaner._extract_instruction({"input": "Test"}) == "Test"

    def test_extract_instruction_returns_none_for_missing(self, cleaner):
        """Test that _extract_instruction returns None for missing fields."""
        assert cleaner._extract_instruction({"other": "value"}) is None

    def test_has_valid_fields(self, cleaner):
        """Test _has_valid_fields helper method."""
        assert cleaner._has_valid_fields({"instruction": "Q", "output": "A"}) is True
        assert cleaner._has_valid_fields({"instruction": "", "output": "A"}) is False
        assert cleaner._has_valid_fields({"instruction": "Q"}) is False

    def test_get_combined_text(self, cleaner):
        """Test _get_combined_text helper method."""
        record = {"instruction": "Hello", "response": "Hi there"}
        text = cleaner._get_combined_text(record)
        assert "Hello" in text
        assert "Hi there" in text


class TestDataCleanerEdgeCases:
    """Edge case tests for DataCleaner."""

    @pytest.fixture
    def cleaner(self):
        return DataCleaner(max_length=100)

    def test_deduplicate_with_non_dict_records(self, cleaner):
        """Test deduplication handles edge cases gracefully."""
        # Record without instruction field uses full record hash
        data = [
            {"output": "Only output 1"},
            {"output": "Only output 2"},
        ]

        result = cleaner.deduplicate(data)
        # These have different content, so both should remain
        assert len(result) == 2

    def test_filter_length_handles_missing_fields(self, cleaner):
        """Test that filter_length handles records without expected fields."""
        data = [
            {"instruction": "Valid"},
            {"instruction": "Also valid"},  # No output field
        ]

        result = cleaner.filter_length(data)
        assert len(result) == 2

    def test_clean_all_with_empty_data(self, cleaner):
        """Test clean_all with empty input."""
        result = cleaner.clean_all([])
        assert result == []
        stats = cleaner.get_stats()
        assert stats["original_count"] == 0
