"""
LoRA configuration management.
Creates and manages LoRA adapter configurations for PEFT integration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LoRAConfig:
    """Configuration for a LoRA (Low-Rank Adaptation) adapter.

    Attributes:
        rank: Rank of the low-rank decomposition matrices (r).
        alpha: Scaling factor for the LoRA layers. Effective scaling = alpha/rank.
        dropout: Dropout probability applied to LoRA layers.
        target_modules: List of module names to apply LoRA adapters to.
        use_rslora: Whether to use rank-stabilized LoRA scaling.
        use_dora: Whether to use weight-decomposed LoRA (DoRA).
        loftq_config: Configuration for LoFTQ (LoRA Fine-tuning Quantization).
    """

    rank: int = 32
    alpha: int = 32
    dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    use_rslora: bool = False
    use_dora: bool = False
    loftq_config: Optional[Dict[str, Any]] = None

    @property
    def scaling(self) -> float:
        """Compute effective LoRA scaling factor."""
        return self.alpha / max(self.rank, 1)

    def to_peft_config_dict(self) -> Dict[str, Any]:
        """Convert to PEFT LoraConfig-compatible dictionary.

        Returns:
            Dictionary suitable for creating peft.LoraConfig.
        """
        return {
            "r": self.rank,
            "lora_alpha": self.alpha,
            "lora_dropout": self.dropout,
            "target_modules": self.target_modules,
            "use_rslora": self.use_rslora,
            "use_dora": self.use_dora,
            "loftq_config": self.loftq_config,
            "task_type": "CAUSAL_LM",
            "bias": "none",  # No bias training for efficiency
        }

    def get_trainable_parameters_info(self, total_params: int) -> Dict[str, Any]:
        """Estimate trainable vs total parameters with this LoRA config.

        Args:
            total_params: Total parameter count of the base model.

        Returns:
            Dictionary with parameter statistics.
        """
        # Rough estimate: LoRA adds ~2 * r * (d_in + d_out) per target module
        # For a 7B model with default settings, typically ~0.1% parameters are trainable
        lora_params_per_module = 2 * self.rank  # Simplified estimate
        estimated_lora_params = (
            lora_params_per_module * len(self.target_modules)
            * (total_params // (len(self.target_modules) * 1000))
        )

        return {
            "total_params": total_params,
            "estimated_lora_params": estimated_lora_params,
            "trainable_percentage": (
                (estimated_lora_params / max(total_params, 1)) * 100
            ),
            "frozen_params": total_params - estimated_lora_params,
        }


class LoRAConfigManager:
    """Factory and manager for LoRA configurations.

    Provides predefined configs for common scenarios and supports
    loading from dictionaries or YAML config sections.
    """

    # Predefined presets
    PRESETS: Dict[str, Dict[str, Any]] = {
        "default": {
            "rank": 32,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        },
        "efficient": {
            "rank": 16,
            "alpha": 16,
            "dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        },
        "high_capacity": {
            "rank": 64,
            "alpha": 64,
            "dropout": 0.05,
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        },
        "minimal": {
            "rank": 8,
            "alpha": 8,
            "dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
        },
    }

    @classmethod
    def from_preset(cls, preset_name: str) -> LoRAConfig:
        """Create LoRA config from a predefined preset.

        Args:
            preset_name: Name of the preset ('default', 'efficient',
                        'high_capacity', 'minimal').

        Returns:
            LoRAConfig instance.

        Raises:
            ValueError: If the preset name is not recognized.
        """
        if preset_name not in cls.PRESETS:
            available = ", ".join(cls.PRESETS.keys())
            raise ValueError(
                f"Unknown preset '{preset_name}'. Available: {available}"
            )
        return LoRAConfig(**cls.PRESETS[preset_name])

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> LoRAConfig:
        """Create LoRA config from a dictionary.

        Args:
            config_dict: Dictionary containing LoRA configuration keys.

        Returns:
            LoRAConfig instance.
        """
        # Filter to only known fields from the dataclass
        valid_fields = set(LoRAConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in config_dict.items() if k in valid_fields}
        return LoRAConfig(**filtered)

    @classmethod
    def from_yaml_section(cls, section: Dict[str, Any]) -> LoRAConfig:
        """Create LoRA config from a YAML config's 'lora' section.

        Args:
            section: The 'lora' key's value from a loaded YAML config.

        Returns:
            LoRAConfig instance.
        """
        return cls.from_dict(section)

    @staticmethod
    def create_peft_lora_config(lora_cfg: LoRAConfig):
        """Create an actual PEFT LoraConfig object.

        Args:
            lora_cfg: LoRAConfig instance with desired settings.

        Returns:
            peft.LoraConfig ready for model preparation.
        """
        try:
            from peft import LoraConfig

            return LoraConfig(**lora_cfg.to_peft_config_dict())
        except ImportError as e:
            raise ImportError(
                f"PEFT library required. Install with: pip install peft. Error: {e}"
            )
