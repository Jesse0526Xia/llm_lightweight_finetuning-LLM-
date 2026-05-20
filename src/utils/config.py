"""
Configuration management module.
Handles YAML configuration loading, saving, and CLI argument merging.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class ConfigManager:
    """Manages YAML-based project configuration with CLI override support.

    Provides methods for loading, saving, and merging configuration files.
    Supports nested key access via dot notation.
    """

    def __init__(self, config_path: Optional[str] = None) -> None:
        """Initialize ConfigManager.

        Args:
            config_path: Path to a YAML configuration file. If None,
                         loads default configuration.
        """
        self._config: Dict[str, Any] = {}
        self._config_path: Optional[Path] = (
            Path(config_path) if config_path else None
        )
        if self._config_path and self._config_path.exists():
            self.load(self._config_path)

    def load(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from a YAML file.

        Args:
            config_path: Path to the YAML configuration file.

        Returns:
            Loaded configuration dictionary.

        Raises:
            FileNotFoundError: If the configuration file does not exist.
            yaml.YAMLError: If the YAML parsing fails.
        """
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f) or {}
        self._config_path = path
        return self._config

    def save(self, config: Dict[str, Any], output_path: str) -> None:
        """Save configuration to a YAML file.

        Args:
            config: Configuration dictionary to save.
            output_path: Destination file path.
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(
                config,
                f,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
                indent=2,
            )

    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value using dot notation.

        Supports nested access like 'model.name' or 'training.learning_rate'.

        Args:
            key: Dot-separated key path (e.g., 'model.name').
            default: Default value if key is not found.

        Returns:
            The configuration value, or default if not found.
        """
        keys = key.split(".")
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def set(self, key: str, value: Any) -> None:
        """Set a configuration value using dot notation.

        Args:
            key: Dot-separated key path (e.g., 'model.name').
            value: Value to set.
        """
        keys = key.split(".")
        target = self._config
        for k in keys[:-1]:
            if k not in target or not isinstance(target[k], dict):
                target[k] = {}
            target = target[k]
        target[keys[-1]] = value

    @property
    def config(self) -> Dict[str, Any]:
        """Return the full configuration dictionary."""
        return copy.deepcopy(self._config)

    def merge_with_cli(self, cli_args: Dict[str, Any]) -> Dict[str,Any]:
        """Merge CLI arguments into the configuration.

        CLI arguments take precedence over file-based configuration.
        Supports dot-notation keys in CLI args for nested overrides.

        Args:
            cli_args: Dictionary of CLI arguments to merge.

        Returns:
            Merged configuration dictionary.
        """
        merged = copy.deepcopy(self._config)
        for key, value in cli_args.items():
            if value is None:
                continue
            keys = key.split(".")
            target = merged
            for k in keys[:-1]:
                if k not in target or not isinstance(target[k], dict):
                    target[k] = {}
                target = target[k]
            target[keys[-1]] = value
        return merged

    def get_section(self, section: str) -> Dict[str, Any]:
        """Get an entire configuration section.

        Args:
            section: Top-level section name (e.g., 'model', 'training').

        Returns:
            Section configuration dictionary, or empty dict if not found.
        """
        return self._config.get(section, {})

    def validate_training_config(self) -> bool:
        """Validate that required training configuration fields are present.

        Returns:
            True if all required fields are present and valid.

        Raises:
            ValueError: If required configuration is missing or invalid.
        """
        required_fields = [
            "model.name",
            "lora.rank",
            "lora.alpha",
            "training.learning_rate",
            "training.epochs",
            "training.batch_size",
        ]
        missing = []
        for field in required_fields:
            if self.get(field) is None:
                missing.append(field)

        if missing:
            raise ValueError(f"Missing required configuration fields: {missing}")

        # Validate numeric ranges
        lr = self.get("training.learning_rate", 0)
        if not isinstance(lr, (int, float)) or lr <= 0 or lr > 10:
            raise ValueError(
                f"learning_rate must be positive and <= 10, got: {lr}"
            )

        rank = self.get("lora.rank", 0)
        if not isinstance(rank, int) or rank < 1:
            raise ValueError(f"lora.rank must be a positive integer, got: {rank}")

        epochs = self.get("training.epochs", 0)
        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError(
                f"training.epochs must be a positive integer, got: {epochs}"
            )

        return True

    def __repr__(self) -> str:
        return f"ConfigManager(config_path={self._config_path!r})"
