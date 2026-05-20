"""
Pytest configuration and shared fixtures.
"""

import sys
from pathlib import Path

import pytest

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture
def sample_data():
    """Sample data for testing."""
    return [
        {"instruction": "Question 1", "output": "Answer 1"},
        {"instruction": "Question 2", "output": "Answer 2"},
        {"instruction": "Question 3", "output": "Answer 3"},
    ]


@pytest.fixture
def sample_alpaca_data():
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


@pytest.fixture
def temp_json_file(tmp_path, sample_data):
    """Create a temporary JSON file with sample data."""
    import json

    json_file = tmp_path / "test.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(sample_data, f)
    return json_file


@pytest.fixture
def temp_jsonl_file(tmp_path, sample_data):
    """Create a temporary JSONL file with sample data."""
    import json

    jsonl_file = tmp_path / "test.jsonl"
    with open(jsonl_file, "w", encoding="utf-8") as f:
        for record in sample_data:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return jsonl_file


@pytest.fixture
def temp_csv_file(tmp_path):
    """Create a temporary CSV file with sample data."""
    csv_file = tmp_path / "test.csv"
    csv_content = """instruction,output,category
"What is AI?","AI is artificial intelligence","tech"
"Define ML","ML is machine learning","tech"
"""
    csv_file.write_text(csv_content, encoding="utf-8")
    return csv_file


@pytest.fixture
def temp_config_yaml(tmp_path):
    """Create a temporary YAML config file."""
    import yaml

    config_data = {
        "model": {"name": "Qwen/Qwen2.5-7B", "type": "causal"},
        "training": {
            "learning_rate": 0.0001,
            "epochs": 3,
            "batch_size": 4,
        },
        "lora": {"rank": 16, "alpha": 32},
    }
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config_data, f)
    return config_path
