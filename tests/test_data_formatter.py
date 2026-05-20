"""
Test suite for DataFormatter module.
Tests format conversion between Alpaca, ShareGPT, and custom formats.
"""

import sys
from pathlib import Path

import pytest

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_pipeline.formatter import DataFormatter


class TestDataFormatter:
    """Test cases for DataFormatter class."""

    @pytest.fixture
    def formatter(self):
        """Create a DataFormatter instance."""
        return DataFormatter()

    @pytest.fixture
    def sample_alpaca_data(self):
        """Sample Alpaca format data."""
        return [
            {
                "instruction": "What is AI?",
                "input": "Context for the question",
                "output": "AI stands for Artificial Intelligence",
                "system": "You are a helpful assistant",
            },
            {
                "instruction": "Define ML",
                "input": "",
                "output": "ML is Machine Learning",
            },
        ]

    # === Alpaca Format Conversion Tests ===

    def test_to_alpaca_from_various_formats(self, formatter):
        """Test converting various input formats to Alpaca."""
        data = [
            {"question": "Test Q", "answer": "Test A"},
            {"prompt": "Another Q", "response": "Another A"},
        ]

        result = formatter.to_alpaca(data)
        assert len(result) == 2
        assert result[0]["instruction"] == "Test Q"
        assert result[0]["output"] == "Test A"
        assert result[1]["instruction"] == "Another Q"
        assert result[1]["output"] == "Another A"

    def test_to_alpaca_preserves_extra_fields(self, formatter):
        """Test that to_alpaca preserves extra metadata fields."""
        data = [
            {"instruction": "Q", "output": "A", "category": "tech", "difficulty": "easy"},
        ]

        result = formatter.to_alpaca(data)
        assert result[0]["_meta_category"] == "tech"
        assert result[0]["_meta_difficulty"] == "easy"

    def test_to_alpaca_maps_all_fields(self, formatter):
        """Test that all Alpaca fields are properly mapped."""
        data = [
            {
                "instruction": "Inst",
                "input": "Inp",
                "output": "Out",
                "system": "Sys",
            }
        ]

        result = formatter.to_alpaca(data)[0]
        assert result["instruction"] == "Inst"
        assert result["input"] == "Inp"
        assert result["output"] == "Out"
        assert result["system"] == "Sys"

    def test_to_alpaca_empty_fields_for_missing_data(self, formatter):
        """Test that missing fields default to empty strings."""
        data = [{"instruction": "Q"}]

        result = formatter.to_alpaca(data)[0]
        assert result["input"] == ""
        assert result["output"] == ""
        assert result["system"] == ""

    # === ShareGPT Format Conversion Tests ===

    def test_to_sharegpt_basic_conversion(self, formatter, sample_alpaca_data):
        """Test basic Alpaca to ShareGPT conversion."""
        result = formatter.to_sharegpt(sample_alpaca_data)

        assert len(result) == 2
        assert "conversations" in result[0]
        assert result[0]["conversations"][0]["from"] == "system"
        assert result[0]["conversations"][1]["from"] == "human"

    def test_to_sharegpt_with_context(self, formatter):
        """Test ShareGPT conversion includes context in user message."""
        data = [
            {
                "instruction": "Question",
                "input": "Context info",
                "output": "Answer",
            }
        ]

        result = formatter.to_sharegpt(data)
        # User message is at index 0 (no system message in this case)
        user_message = result[0]["conversations"][0]["value"]
        assert "Question" in user_message
        assert "Context info" in user_message

    def test_to_sharegpt_without_system_message(self, formatter):
        """Test ShareGPT conversion works without system message."""
        data = [{"instruction": "Q", "output": "A"}]

        result = formatter.to_sharegpt(data)
        # First conversation should be human (not system)
        assert result[0]["conversations"][0]["from"] == "human"

    def test_to_sharegpt_preserves_id(self, formatter):
        """Test that to_sharegpt preserves record IDs."""
        data = [{"id": "custom_id_123", "instruction": "Q", "output": "A"}]

        result = formatter.to_sharegpt(data)
        assert result[0]["id"] == "custom_id_123"

    def test_to_sharegpt_generates_id_if_missing(self, formatter):
        """Test that to_sharegpt generates ID if not present."""
        data = [{"instruction": "Q", "output": "A"}]

        result = formatter.to_sharegpt(data)
        assert result[0]["id"].startswith("identity_")

    # === Custom Template Tests ===

    def test_to_custom_with_template(self, formatter):
        """Test custom template formatting."""
        data = [
            {"instruction": "Hello", "output": "Hi"},
        ]

        template = "### Question: {instruction}\n### Answer: {output}"
        result = formatter.to_custom(data, template, output_field="formatted")

        assert "### Question: Hello" in result[0]["formatted"]
        assert "### Answer: Hi" in result[0]["formatted"]

    def test_to_custom_handles_missing_fields(self, formatter):
        """Test custom template handles missing fields gracefully."""
        data = [{"instruction": "Hello"}]

        template = "Q: {instruction}\nA: {output}"
        result = formatter.to_custom(data, template, output_field="text")

        # Missing field should be filled with empty string
        assert "Q: Hello" in result[0]["text"]
        assert "A: " in result[0]["text"]

    # === Training Format Tests ===

    def test_alpaca_to_training_format(self, formatter):
        """Test Alpaca to training text format conversion."""
        data = [
            {
                "instruction": "What is 2+2?",
                "input": "",
                "output": "4",
            }
        ]

        result = formatter.alpaca_to_training_format(data)
        assert "### Instruction:" in result[0]["text"]
        assert "What is 2+2?" in result[0]["text"]
        assert "### Response:" in result[0]["text"]
        assert "4" in result[0]["text"]

    def test_alpaca_to_training_with_context(self, formatter):
        """Test training format includes input context."""
        data = [
            {
                "instruction": "Translate",
                "input": "Hello",
                "output": "你好",
            }
        ]

        result = formatter.alpaca_to_training_format(data)
        text = result[0]["text"]
        assert "### Input:" in text
        assert "Hello" in text

    def test_alpaca_to_training_without_special_tokens(self, formatter):
        """Test training format without special tokens."""
        data = [{"instruction": "Q", "input": "", "output": "A"}]

        result = formatter.alpaca_to_training_format(data, add_special_tokens=False)
        assert "### Instruction:" not in result[0]["text"]

    # === Helper Method Tests ===

    def test_safe_get_returns_first_match(self, formatter):
        """Test _safe_get returns value from first matching key."""
        record = {"a": "1", "b": "2", "c": "3"}
        assert formatter._safe_get(record, ["a", "b", "c"]) == "1"

    def test_safe_get_returns_default_for_missing(self, formatter):
        """Test _safe_get returns default when no key matches."""
        record = {"other": "value"}
        assert formatter._safe_get(record, ["a", "b"], "default") == "default"

    def test_safe_get_skips_empty_values(self, formatter):
        """Test _safe_get skips empty string values."""
        record = {"a": "", "b": "valid"}
        assert formatter._safe_get(record, ["a", "b"]) == "valid"

    def test_safe_get_handles_none_values(self, formatter):
        """Test _safe_get handles None values."""
        record = {"a": None, "b": "valid"}
        assert formatter._safe_get(record, ["a", "b"]) == "valid"

    def test_alpaca_to_conversations(self, formatter):
        """Test _alpaca_to_conversations helper."""
        record = {
            "system": "You are helpful",
            "instruction": "Hello",
            "input": "Context",
            "output": "Hi there",
        }

        conv = formatter._alpaca_to_conversations(record)
        assert conv[0] == {"from": "system", "value": "You are helpful"}
        assert conv[1]["from"] == "human"
        assert "Hello" in conv[1]["value"]
        assert "Context" in conv[1]["value"]
        assert conv[2] == {"from": "gpt", "value": "Hi there"}

    def test_fallback_template(self, formatter):
        """Test fallback template generation."""
        conversations = [
            {"from": "system", "value": "Sys"},
            {"from": "human", "value": "User"},
            {"from": "gpt", "value": "Bot"},
        ]

        result = formatter._fallback_template(conversations)
        assert "[System]:" in result
        assert "[User]:" in result
        assert "[Assistant]:" in result


class TestDataFormatterEdgeCases:
    """Edge case tests for DataFormatter."""

    @pytest.fixture
    def formatter(self):
        return DataFormatter()

    def test_empty_data_list(self, formatter):
        """Test conversion with empty data list."""
        assert formatter.to_alpaca([]) == []
        assert formatter.to_sharegpt([]) == []

    def test_to_custom_with_empty_data(self, formatter):
        """Test custom template with empty data."""
        result = formatter.to_custom([], "Template {field}", "text")
        assert result == []

    def test_alpaca_to_conversations_without_optional_fields(self, formatter):
        """Test conversation conversion without optional fields."""
        record = {"instruction": "Q"}

        conv = formatter._alpaca_to_conversations(record)
        assert len(conv) == 1
        assert conv[0]["from"] == "human"

    def test_to_sharegpt_with_empty_output(self, formatter):
        """Test ShareGPT conversion handles empty output."""
        data = [{"instruction": "Question only", "output": ""}]

        result = formatter.to_sharegpt(data)
        # Should still have human turn but no gpt turn
        assert result[0]["conversations"][-1]["from"] == "human"
