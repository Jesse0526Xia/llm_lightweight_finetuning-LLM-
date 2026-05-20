"""
Test suite for ConfigManager module.
Tests YAML configuration loading, saving, and CLI argument merging.
"""

import sys
from pathlib import Path

import pytest
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import ConfigManager


class TestConfigManager:
    """Test cases for ConfigManager class."""

    @pytest.fixture
    def temp_config_file(self, tmp_path):
        """Create a temporary YAML config file."""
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

    # === Initialization Tests ===

    def test_init_without_path(self):
        """Test initialization without config path."""
        manager = ConfigManager()
        assert manager.config == {}

    def test_init_with_path(self, temp_config_file):
        """Test initialization with config path loads file."""
        manager = ConfigManager(str(temp_config_file))
        assert "model" in manager.config
        assert manager.get("model.name") == "Qwen/Qwen2.5-7B"

    # === Load Tests ===

    def test_load_yaml_file(self, temp_config_file):
        """Test loading YAML configuration file."""
        manager = ConfigManager()
        config = manager.load(str(temp_config_file))

        assert "model" in config
        assert config["model"]["name"] == "Qwen/Qwen2.5-7B"

    def test_load_nonexistent_file_raises_error(self):
        """Test that loading non-existent file raises FileNotFoundError."""
        manager = ConfigManager()

        with pytest.raises(FileNotFoundError, match="Configuration file not found"):
            manager.load("/nonexistent/config.yaml")

    # === Get Tests ===

    def test_get_simple_key(self, temp_config_file):
        """Test getting top-level config value."""
        manager = ConfigManager(str(temp_config_file))

        assert manager.get("model") == {"name": "Qwen/Qwen2.5-7B", "type": "causal"}

    def test_get_nested_key(self, temp_config_file):
        """Test getting nested config value with dot notation."""
        manager = ConfigManager(str(temp_config_file))

        assert manager.get("model.name") == "Qwen/Qwen2.5-7B"
        assert manager.get("training.learning_rate") == 0.0001

    def test_get_deeply_nested_key(self, temp_config_file):
        """Test getting deeply nested config value."""
        manager = ConfigManager(str(temp_config_file))

        assert manager.get("lora.rank") == 16

    def test_get_nonexistent_key_returns_default(self, temp_config_file):
        """Test that getting non-existent key returns default."""
        manager = ConfigManager(str(temp_config_file))

        assert manager.get("nonexistent") is None
        assert manager.get("nonexistent", "default") == "default"
        assert manager.get("model.nonexistent") is None

    # === Set Tests ===

    def test_set_simple_key(self):
        """Test setting a top-level config value."""
        manager = ConfigManager()
        manager.set("key", "value")

        assert manager.get("key") == "value"

    def test_set_nested_key(self):
        """Test setting a nested config value."""
        manager = ConfigManager()
        manager.set("model.name", "TestModel")

        assert manager.get("model.name") == "TestModel"

    def test_set_creates_intermediate_dicts(self):
        """Test that set creates intermediate dictionaries."""
        manager = ConfigManager()
        manager.set("a.b.c", "value")

        assert manager.get("a.b.c") == "value"
        assert isinstance(manager.get("a"), dict)
        assert isinstance(manager.get("a.b"), dict)

    # === Save Tests ===

    def test_save_config(self, tmp_path):
        """Test saving configuration to file."""
        manager = ConfigManager()
        manager.set("key", "value")
        output_path = tmp_path / "output.yaml"

        manager.save(manager.config, str(output_path))

        assert output_path.exists()
        with open(output_path) as f:
            saved = yaml.safe_load(f)
            assert saved["key"] == "value"

    def test_save_creates_parent_directories(self, tmp_path):
        """Test that save creates parent directories."""
        manager = ConfigManager()
        manager.set("key", "value")
        output_path = tmp_path / "nested" / "dir" / "config.yaml"

        manager.save(manager.config, str(output_path))

        assert output_path.exists()

    # === Merge Tests ===

    def test_merge_with_cli_overrides(self, temp_config_file):
        """Test that CLI arguments override file config."""
        manager = ConfigManager(str(temp_config_file))

        merged = manager.merge_with_cli({"training.epochs": 5, "custom.key": "value"})

        assert merged["training"]["epochs"] == 5  # CLI override
        assert merged["training"]["learning_rate"] == 0.0001  # Preserved
        assert merged["custom"]["key"] == "value"  # Added

    def test_merge_ignores_none_values(self, temp_config_file):
        """Test that merge ignores None CLI values."""
        manager = ConfigManager(str(temp_config_file))

        merged = manager.merge_with_cli({"training.epochs": None})

        # Should keep original value
        assert merged["training"]["epochs"] == 3

    def test_merge_handles_nested_overrides(self, temp_config_file):
        """Test merging with nested dot notation."""
        manager = ConfigManager(str(temp_config_file))

        merged = manager.merge_with_cli({"model.name": "NewModel"})

        assert merged["model"]["name"] == "NewModel"

    # === Section Tests ===

    def test_get_section(self, temp_config_file):
        """Test getting entire config section."""
        manager = ConfigManager(str(temp_config_file))

        section = manager.get_section("training")

        assert section["learning_rate"] == 0.0001
        assert section["epochs"] == 3

    def test_get_nonexistent_section(self, temp_config_file):
        """Test getting non-existent section returns empty dict."""
        manager = ConfigManager(str(temp_config_file))

        section = manager.get_section("nonexistent")
        assert section == {}


class TestConfigManagerValidation:
    """Test cases for ConfigManager validation."""

    @pytest.fixture
    def valid_config_file(self, tmp_path):
        """Create a valid config file."""
        config_data = {
            "model": {"name": "Qwen/Qwen2.5-7B"},
            "training": {
                "learning_rate": 0.0001,
                "epochs": 3,
                "batch_size": 4,
            },
            "lora": {"rank": 16, "alpha": 32},
        }
        config_path = tmp_path / "valid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)
        return config_path

    def test_validate_training_config_success(self, valid_config_file):
        """Test validation passes for valid config."""
        manager = ConfigManager(str(valid_config_file))

        result = manager.validate_training_config()
        assert result is True

    def test_validate_training_config_missing_field(self, tmp_path):
        """Test validation fails for missing required field."""
        config_data = {
            "model": {"name": "Qwen/Qwen2.5-7B"},
            "training": {
                "learning_rate": 0.0001,
                # Missing epochs
            },
            "lora": {"rank": 16, "alpha": 32},
        }
        config_path = tmp_path / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        manager = ConfigManager(str(config_path))

        with pytest.raises(ValueError, match="Missing required configuration"):
            manager.validate_training_config()

    def test_validate_invalid_learning_rate_too_high(self, tmp_path):
        """Test validation fails for learning rate > 10."""
        config_data = {
            "model": {"name": "Qwen/Qwen2.5-7B"},
            "training": {
                "learning_rate": 15.0,  # Invalid
                "epochs": 3,
                "batch_size": 4,
            },
            "lora": {"rank": 16, "alpha": 32},
        }
        config_path = tmp_path / "invalid_lr.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        manager = ConfigManager(str(config_path))

        with pytest.raises(ValueError, match="learning_rate must be positive"):
            manager.validate_training_config()

    def test_validate_invalid_learning_rate_zero(self, tmp_path):
        """Test validation fails for zero learning rate."""
        config_data = {
            "model": {"name": "Qwen/Qwen2.5-7B"},
            "training": {
                "learning_rate": 0,
                "epochs": 3,
                "batch_size": 4,
            },
            "lora": {"rank": 16, "alpha": 32},
        }
        config_path = tmp_path / "zero_lr.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        manager = ConfigManager(str(config_path))

        with pytest.raises(ValueError, match="learning_rate must be positive"):
            manager.validate_training_config()

    def test_validate_invalid_rank_zero(self, tmp_path):
        """Test validation fails for zero rank."""
        config_data = {
            "model": {"name": "Qwen/Qwen2.5-7B"},
            "training": {
                "learning_rate": 0.0001,
                "epochs": 3,
                "batch_size": 4,
            },
            "lora": {"rank": 0, "alpha": 32},
        }
        config_path = tmp_path / "zero_rank.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        manager = ConfigManager(str(config_path))

        with pytest.raises(ValueError, match="lora.rank must be a positive integer"):
            manager.validate_training_config()

    def test_validate_invalid_epochs_zero(self, tmp_path):
        """Test validation fails for zero epochs."""
        config_data = {
            "model": {"name": "Qwen/Qwen2.5-7B"},
            "training": {
                "learning_rate": 0.0001,
                "epochs": 0,
                "batch_size": 4,
            },
            "lora": {"rank": 16, "alpha": 32},
        }
        config_path = tmp_path / "zero_epochs.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        manager = ConfigManager(str(config_path))

        with pytest.raises(ValueError, match="training.epochs must be a positive integer"):
            manager.validate_training_config()


class TestConfigManagerEdgeCases:
    """Edge case tests for ConfigManager."""

    def test_config_property_returns_copy(self):
        """Test that config property returns a copy, not reference."""
        manager = ConfigManager()
        manager.set("key", "value")

        config1 = manager.config
        config2 = manager.config

        config1["key"] = "modified"

        # Original should be unchanged
        assert manager.get("key") == "value"

    def test_merge_with_empty_dict(self, tmp_path):
        """Test merging with empty CLI dict."""
        config_data = {"key": "value"}
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        manager = ConfigManager(str(config_path))
        merged = manager.merge_with_cli({})

        assert merged["key"] == "value"

    def test_get_with_empty_key_returns_whole_config(self, tmp_path):
        """Test that get with empty key returns None (empty key is invalid)."""
        config_data = {"key": "value"}
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        manager = ConfigManager(str(config_path))
        # Empty key is invalid, returns default (None)
        result = manager.get("")

        assert result is None
        # But config property returns the full config
        assert manager.config == config_data

    def test_repr(self, tmp_path):
        """Test ConfigManager string representation."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("key: value")

        manager = ConfigManager(str(config_path))

        repr_str = repr(manager)
        assert "ConfigManager" in repr_str
        assert "config.yaml" in repr_str
