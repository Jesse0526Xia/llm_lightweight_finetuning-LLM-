"""
Test suite for DataLoader module.
Tests JSON, JSONL, and CSV file loading functionality.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_pipeline.loader import DataLoader


class TestDataLoader:
    """Test cases for DataLoader class."""

    @pytest.fixture
    def loader(self):
        """Create a DataLoader instance."""
        return DataLoader()

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for test files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.fixture
    def sample_json_data(self):
        """Sample JSON data for testing."""
        return [
            {"instruction": "Hello", "output": "Hi there"},
            {"instruction": "How are you?", "output": "I'm fine"},
        ]

    @pytest.fixture
    def sample_jsonl_data(self):
        """Sample JSONL data for testing."""
        return [
            {"instruction": "Test 1", "output": "Answer 1"},
            {"instruction": "Test 2", "output": "Answer 2"},
        ]

    # === Format Detection Tests ===

    def test_detect_format_json(self, loader, temp_dir):
        """Test format detection for .json files."""
        json_file = temp_dir / "test.json"
        json_file.write_text("{}")

        assert loader.detect_format(str(json_file)) == "json"

    def test_detect_format_jsonl(self, loader, temp_dir):
        """Test format detection for .jsonl files."""
        jsonl_file = temp_dir / "test.jsonl"
        jsonl_file.write_text('{"key": "value"}')

        assert loader.detect_format(str(jsonl_file)) == "jsonl"

    def test_detect_format_csv(self, loader, temp_dir):
        """Test format detection for .csv files."""
        csv_file = temp_dir / "test.csv"
        csv_file.write_text("col1,col2\nval1,val2")

        assert loader.detect_format(str(csv_file)) == "csv"

    def test_detect_format_unsupported(self, loader, temp_dir):
        """Test format detection raises error for unsupported formats."""
        txt_file = temp_dir / "test.txt"
        txt_file.write_text("some text")

        with pytest.raises(ValueError, match="Cannot detect file format"):
            loader.detect_format(str(txt_file))

    # === JSON Loading Tests ===

    def test_load_json_array(self, loader, temp_dir, sample_json_data):
        """Test loading a JSON file containing an array."""
        json_file = temp_dir / "data.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(sample_json_data, f)

        result = loader.load(str(json_file))
        assert len(result) == 2
        assert result[0]["instruction"] == "Hello"

    def test_load_json_object(self, loader, temp_dir):
        """Test loading a JSON file containing a single object."""
        json_file = temp_dir / "single.json"
        json_file.write_text('{"key": "value", "num": 42}')

        result = loader.load(str(json_file))
        assert len(result) == 1
        assert result[0]["key"] == "value"

    def test_load_json_columnar_format(self, loader, temp_dir):
        """Test loading a JSON file in columnar/dict-of-lists format."""
        json_file = temp_dir / "columnar.json"
        columnar_data = {
            "instruction": ["Q1", "Q2"],
            "output": ["A1", "A2"],
        }
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(columnar_data, f)

        result = loader.load(str(json_file))
        assert len(result) == 2
        assert result[0]["instruction"] == "Q1"
        assert result[1]["output"] == "A2"

    # === JSONL Loading Tests ===

    def test_load_jsonl(self, loader, temp_dir, sample_jsonl_data):
        """Test loading a JSONL file."""
        jsonl_file = temp_dir / "data.jsonl"
        with open(jsonl_file, "w", encoding="utf-8") as f:
            for record in sample_jsonl_data:
                f.write(json.dumps(record) + "\n")

        result = loader.load(str(jsonl_file))
        assert len(result) == 2
        assert result[0]["instruction"] == "Test 1"

    def test_load_jsonl_with_empty_lines(self, loader, temp_dir):
        """Test that JSONL loading skips empty lines."""
        jsonl_file = temp_dir / "with_empty.jsonl"
        content = '{"a": 1}\n\n{"b": 2}\n\n\n{"c": 3}\n'
        jsonl_file.write_text(content)

        result = loader.load(str(jsonl_file))
        assert len(result) == 3

    # === CSV Loading Tests ===

    def test_load_csv(self, loader, temp_dir):
        """Test loading a CSV file."""
        csv_file = temp_dir / "data.csv"
        csv_content = """instruction,output,category
"What is AI?","AI is artificial intelligence","tech"
"Define ML","ML is machine learning","tech"
"""
        csv_file.write_text(csv_content, encoding="utf-8")

        result = loader.load(str(csv_file))
        assert len(result) == 2
        assert result[0]["instruction"] == "What is AI?"
        assert result[1]["output"] == "ML is machine learning"

    def test_load_csv_strips_whitespace(self, loader, temp_dir):
        """Test that CSV loader strips whitespace from values."""
        csv_file = temp_dir / "whitespace.csv"
        csv_content = "instruction,output\n  hello  ,  world  \n"
        csv_file.write_text(csv_content, encoding="utf-8")

        result = loader.load(str(csv_file))
        assert result[0]["instruction"] == "hello"
        assert result[0]["output"] == "world"

    # === Error Handling Tests ===

    def test_load_nonexistent_file(self, loader):
        """Test that loading a non-existent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Data file not found"):
            loader.load("/nonexistent/path/data.json")

    def test_load_unsupported_format(self, loader, temp_dir):
        """Test that unsupported format raises ValueError."""
        txt_file = temp_dir / "data.txt"
        txt_file.write_text("some text")

        with pytest.raises(ValueError, match="Unsupported format"):
            loader.load(str(txt_file), format="txt")

    # === Batch Loading Tests ===

    def test_batch_load(self, loader, temp_dir):
        """Test loading multiple files at once."""
        # Create two JSON files
        json1 = temp_dir / "file1.json"
        json2 = temp_dir / "file2.json"
        json1.write_text('[{"id": 1}]')
        json2.write_text('[{"id": 2}]')

        result = loader.batch_load([str(json1), str(json2)])
        assert len(result) == 2
        assert result[0]["id"] == 1
        assert result[1]["id"] == 2

    def test_batch_load_skips_nonexistent(self, loader, temp_dir):
        """Test that batch_load skips non-existent files with warning."""
        real_file = temp_dir / "real.json"
        real_file.write_text('[{"id": 1}]')

        result = loader.batch_load([str(real_file), str(temp_dir / "fake.json")])
        assert len(result) == 1

    # === Preview Tests ===

    def test_get_sample_preview(self, loader, sample_json_data):
        """Test sample preview generation."""
        preview = loader.get_sample_preview(sample_json_data, n=2)
        assert "Sample Preview" in preview
        assert "Sample 1" in preview
        assert "Hello" in preview

    def test_get_sample_preview_truncates_long_values(self, loader):
        """Test that preview truncates very long values."""
        data = [{"instruction": "x" * 200}]
        preview = loader.get_sample_preview(data)
        assert "..." in preview
        assert ("x" * 100) in preview  # Truncated part


class TestDataLoaderEdgeCases:
    """Edge case tests for DataLoader."""

    @pytest.fixture
    def loader(self):
        return DataLoader()

    def test_load_json_with_special_characters(self, loader, tmp_path):
        """Test loading JSON with special characters."""
        json_file = tmp_path / "special.json"
        content = '{"text": "你好世界 🌍 \\n新行"}'
        json_file.write_text(content, encoding="utf-8")

        result = loader.load(str(json_file))
        assert "你好世界" in result[0]["text"]

    def test_load_jsonl_with_malformed_lines(self, loader, tmp_path):
        """Test that JSONL handles malformed lines gracefully."""
        jsonl_file = tmp_path / "malformed.jsonl"
        content = '{"valid": 1}\ninvalid json\n{"valid": 2}\n'
        jsonl_file.write_text(content, encoding="utf-8")

        # Should skip invalid lines and continue
        result = loader.load(str(jsonl_file))
        assert len(result) == 2
        assert result[0]["valid"] == 1
        assert result[1]["valid"] == 2

    def test_load_empty_json_array(self, loader, tmp_path):
        """Test loading an empty JSON array."""
        json_file = tmp_path / "empty.json"
        json_file.write_text("[]")

        result = loader.load(str(json_file))
        assert result == []

    def test_load_csv_with_quoted_commas(self, loader, tmp_path):
        """Test loading CSV with commas inside quoted fields."""
        csv_file = tmp_path / "quoted.csv"
        csv_file.write_text('instruction,output\n"Hello, world","Say goodbye"', encoding="utf-8")

        result = loader.load(str(csv_file))
        assert result[0]["instruction"] == "Hello, world"
        assert result[0]["output"] == "Say goodbye"
