"""
Test suite for LoRA configuration module.
Tests LoRA configuration creation, presets, and PEFT integration.
"""

import sys
from pathlib import Path

import pytest

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.trainer.lora_config import LoRAConfig, LoRAConfigManager


class TestLoRAConfig:
    """Test cases for LoRAConfig dataclass."""

    @pytest.fixture
    def config(self):
        """Create a LoRAConfig instance."""
        return LoRAConfig(
            rank=32,
            alpha=64,
            dropout=0.1,
            target_modules=["q_proj", "k_proj", "v_proj"],
        )

    # === Initialization Tests ===

    def test_default_values(self):
        """Test LoRAConfig default values."""
        config = LoRAConfig()

        assert config.rank == 32
        assert config.alpha == 32
        assert config.dropout == 0.05
        assert "q_proj" in config.target_modules
        assert config.use_rslora is False
        assert config.use_dora is False

    def test_custom_values(self, config):
        """Test LoRAConfig with custom values."""
        assert config.rank == 32
        assert config.alpha == 64
        assert config.dropout == 0.1
        assert len(config.target_modules) == 3

    # === Scaling Property Tests ===

    def test_scaling_calculation(self, config):
        """Test scaling factor calculation."""
        # scaling = alpha / rank
        assert config.scaling == pytest.approx(2.0)

    def test_scaling_with_zero_rank(self):
        """Test scaling handles zero rank gracefully."""
        config = LoRAConfig(rank=0, alpha=32)
        # Should use max(rank, 1) to avoid division by zero
        assert config.scaling == 32.0

    def test_scaling_equal_rank_alpha(self):
        """Test scaling when rank equals alpha."""
        config = LoRAConfig(rank=16, alpha=16)
        assert config.scaling == 1.0

    # === PEFT Config Conversion Tests ===

    def test_to_peft_config_dict(self, config):
        """Test conversion to PEFT-compatible dictionary."""
        peft_dict = config.to_peft_config_dict()

        assert peft_dict["r"] == 32
        assert peft_dict["lora_alpha"] == 64
        assert peft_dict["lora_dropout"] == 0.1
        assert peft_dict["target_modules"] == ["q_proj", "k_proj", "v_proj"]
        assert peft_dict["use_rslora"] is False
        assert peft_dict["use_dora"] is False
        assert peft_dict["task_type"] == "CAUSAL_LM"
        assert peft_dict["bias"] == "none"

    def test_to_peft_config_dict_with_loftq(self):
        """Test PEFT config includes loftq_config when present."""
        config = LoRAConfig(loftq_config={"some_option": True})
        peft_dict = config.to_peft_config_dict()

        assert peft_dict["loftq_config"] == {"some_option": True}

    # === Trainable Parameters Tests ===

    def test_get_trainable_parameters_info(self, config):
        """Test trainable parameters estimation."""
        info = config.get_trainable_parameters_info(total_params=7_000_000_000)

        assert "total_params" in info
        assert "estimated_lora_params" in info
        assert "trainable_percentage" in info
        assert "frozen_params" in info
        assert info["total_params"] == 7_000_000_000
        # Frozen params should be a significant majority (LoRA is lightweight)
        assert info["frozen_params"] > info["total_params"] * 0.9

    def test_trainable_percentage_calculation(self, config):
        """Test trainable percentage is calculated correctly."""
        info = config.get_trainable_parameters_info(total_params=1_000_000)

        # Should be a small percentage (less than 1% typically)
        assert 0 <= info["trainable_percentage"] <= 100


class TestLoRAConfigManager:
    """Test cases for LoRAConfigManager class."""

    # === Preset Tests ===

    def test_from_preset_default(self):
        """Test loading default preset."""
        config = LoRAConfigManager.from_preset("default")

        assert config.rank == 32
        assert config.alpha == 32
        assert config.dropout == 0.05
        assert len(config.target_modules) == 7  # All projection layers

    def test_from_preset_efficient(self):
        """Test loading efficient preset."""
        config = LoRAConfigManager.from_preset("efficient")

        assert config.rank == 16
        assert config.alpha == 16
        assert len(config.target_modules) == 4

    def test_from_preset_high_capacity(self):
        """Test loading high_capacity preset."""
        config = LoRAConfigManager.from_preset("high_capacity")

        assert config.rank == 64
        assert config.alpha == 64

    def test_from_preset_minimal(self):
        """Test loading minimal preset."""
        config = LoRAConfigManager.from_preset("minimal")

        assert config.rank == 8
        assert config.alpha == 8
        assert config.dropout == 0.0
        assert len(config.target_modules) == 2  # Only q_proj, v_proj

    def test_from_preset_invalid_name(self):
        """Test that invalid preset name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown preset"):
            LoRAConfigManager.from_preset("invalid_preset")

    def test_from_preset_lists_available(self):
        """Test that error message lists available presets."""
        with pytest.raises(ValueError) as exc_info:
            LoRAConfigManager.from_preset("invalid")

        assert "Available:" in str(exc_info.value)
        assert "default" in str(exc_info.value)
        assert "efficient" in str(exc_info.value)

    # === From Dict Tests ===

    def test_from_dict(self):
        """Test creating config from dictionary."""
        config_dict = {
            "rank": 16,
            "alpha": 32,
            "target_modules": ["q_proj", "v_proj"],
        }

        config = LoRAConfigManager.from_dict(config_dict)
        assert config.rank == 16
        assert config.alpha == 32
        assert config.target_modules == ["q_proj", "v_proj"]

    def test_from_dict_with_extra_fields(self):
        """Test that extra dict fields are ignored."""
        config_dict = {
            "rank": 16,
            "extra_field": "ignored",
        }

        config = LoRAConfigManager.from_dict(config_dict)
        assert config.rank == 16

    # === YAML Section Tests ===

    def test_from_yaml_section(self):
        """Test creating config from YAML section."""
        section = {
            "rank": 8,
            "alpha": 16,
            "dropout": 0.1,
        }

        config = LoRAConfigManager.from_yaml_section(section)
        assert config.rank == 8
        assert config.alpha == 16
        assert config.dropout == 0.1

    # === PEFT Creation Tests ===

    def test_create_peft_lora_config(self):
        """Test creating actual PEFT LoraConfig object."""
        lora_cfg = LoRAConfig(rank=8, alpha=8)

        # This test will fail if PEFT is not installed
        try:
            peft_config = LoRAConfigManager.create_peft_lora_config(lora_cfg)
            assert peft_config.r == 8
            assert peft_config.lora_alpha == 8
        except ImportError:
            pytest.skip("PEFT not installed")


class TestLoRAConfigPresets:
    """Verify consistency across all presets."""

    @pytest.mark.parametrize("preset_name", ["default", "efficient", "high_capacity", "minimal"])
    def test_presets_have_valid_rank(self, preset_name):
        """Test that all presets have valid rank values."""
        config = LoRAConfigManager.from_preset(preset_name)
        assert config.rank >= 1
        assert isinstance(config.rank, int)

    @pytest.mark.parametrize("preset_name", ["default", "efficient", "high_capacity", "minimal"])
    def test_presets_have_valid_alpha(self, preset_name):
        """Test that all presets have valid alpha values."""
        config = LoRAConfigManager.from_preset(preset_name)
        assert config.alpha >= 1
        assert isinstance(config.alpha, int)

    @pytest.mark.parametrize("preset_name", ["default", "efficient", "high_capacity", "minimal"])
    def test_presets_have_valid_dropout(self, preset_name):
        """Test that all presets have valid dropout values."""
        config = LoRAConfigManager.from_preset(preset_name)
        assert 0.0 <= config.dropout <= 1.0

    @pytest.mark.parametrize("preset_name", ["default", "efficient", "high_capacity", "minimal"])
    def test_presets_have_target_modules(self, preset_name):
        """Test that all presets have target_modules defined."""
        config = LoRAConfigManager.from_preset(preset_name)
        assert len(config.target_modules) > 0

    @pytest.mark.parametrize("preset_name", ["default", "efficient", "high_capacity", "minimal"])
    def test_presets_produce_valid_peft_dict(self, preset_name):
        """Test that all presets produce valid PEFT config dict."""
        config = LoRAConfigManager.from_preset(preset_name)
        peft_dict = config.to_peft_config_dict()

        assert peft_dict["r"] == config.rank
        assert peft_dict["lora_alpha"] == config.alpha
        assert peft_dict["task_type"] == "CAUSAL_LM"


class TestLoRAConfigEdgeCases:
    """Edge case tests for LoRAConfig."""

    def test_empty_target_modules(self):
        """Test config with empty target_modules list."""
        config = LoRAConfig(target_modules=[])
        assert config.target_modules == []

    def test_custom_target_modules(self):
        """Test config with custom target modules."""
        custom = ["my_custom_proj", "another_layer"]
        config = LoRAConfig(target_modules=custom)
        assert config.target_modules == custom

    def test_scaling_with_large_rank(self):
        """Test scaling calculation with large rank."""
        config = LoRAConfig(rank=128, alpha=64)
        assert config.scaling == 0.5

    def test_multiple_conversions_consistent(self):
        """Test that multiple conversions produce consistent results."""
        config = LoRAConfig(rank=16, alpha=32)
        dict1 = config.to_peft_config_dict()
        dict2 = config.to_peft_config_dict()

        assert dict1 == dict2
