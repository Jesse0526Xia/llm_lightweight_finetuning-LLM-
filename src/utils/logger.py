"""
Logging utility module.
Provides structured logging with multi-backend support (console, file, WandB).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger


def get_logger(
    name: str = "llm_finetuning",
    level: str = "INFO",
    log_to_file: bool = False,
    log_dir: Optional[str] = None,
) -> "Logger":
    """Factory function to create a Logger instance.

    Args:
        name: Logger name/identifier.
        level: Log level (DEBUG, INFO, WARNING, ERROR).
        log_to_file: Whether to also log to a file.
        log_dir: Directory for log files.

    Returns:
        Configured Logger instance.
    """
    return Logger(name=name, level=level, log_to_file=log_to_file, log_dir=log_dir)


class Logger:
    """Structured logging wrapper with multi-backend support.

    Provides unified logging interface that writes to console, file,
    and optionally to WandB for experiment tracking.

    Attributes:
        name: Logger identifier.
        use_wandb: Whether WandB integration is enabled.
    """

    def __init__(
        self,
        name: str = "llm_finetuning",
        level: str = "INFO",
        log_to_file: bool = False,
        log_dir: Optional[str] = None,
        use_wandb: bool = False,
    ) -> None:
        """Initialize the Logger.

        Args:
            name: Logger identifier for namespacing.
            level: Minimum log level to display.
            log_to_file: Enable file logging.
            log_dir: Directory for log output files.
            use_wandb: Enable WandB backend integration.
        """
        self.name = name
        self.use_wandb = use_wandb
        self._wandb_run: Any = None

        # Remove default handler to avoid duplicate logs
        logger.remove()

        # Add console handler with custom format
        log_format = (
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level><bold>{level:<8}</bold></level> | "
            "<cyan>{name}</cyan> | "
            "{message}"
        )
        logger.add(
            sys.stderr,
            level=level.upper(),
            format=log_format,
            colorize=True,
            enqueue=True,
        )

        # Add file handler if requested
        if log_to_file:
            log_path = Path(log_dir or "./outputs/logs")
            log_path.mkdir(parents=True, exist_ok=True)
            log_file = log_path / f"{name}.log"
            file_format = (
                "{time:YYYY-MM-DD HH:mm:ss} | "
                "{level:<8} | "
                "{name} | "
                "{message}"
            )
            logger.add(
                str(log_file),
                level="DEBUG",
                format=file_format,
                rotation="50 MB",
                retention="7 days",
                encoding="utf-8",
                enqueue=True,
            )

        # Initialize WandB if enabled
        if use_wandb:
            self._init_wandb()

        self._logger = logger.bind(name=self.name)

    def _init_wandb(self) -> None:
        """Initialize WandB integration."""
        try:
            import wandb

            wandb.ensure_configured()
            self._wandb_run = wandb.run
            self._logger.info("WandB integration initialized")
        except ImportError:
            self.use_wandb = False
            self._logger.warning(
                "WandB not installed. Install with: pip install wandb"
            )
        except Exception as e:
            self.use_wandb = False
            self._logger.warning(f"WandB initialization failed: {e}")

    def debug(self, message: str, **kwargs: Any) -> None:
        """Log a DEBUG level message."""
        self._logger.debug(message, **kwargs)

    def info(self, message: str, **kwargs: Any) -> None:
        """Log an INFO level message."""
        self._logger.info(message, **kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        """Log a WARNING level message."""
        self._logger.warning(message, **kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        """Log an ERROR level message."""
        self._logger.error(message, **kwargs)

    def success(self, message: str, **kwargs: Any) -> None:
        """Log a SUCCESS level message (custom level)."""
        self._logger.success(message, **kwargs)

    def log_metrics(self, metrics: Dict[str, float], step: int = 0) -> None:
        """Record training/inference metrics.

        Logs metrics to both console/file logger and optionally to WandB.

        Args:
            metrics: Dictionary of metric names to values.
            step: Training step number.
        """
        metrics_str = ", ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in metrics.items()
        )
        self.info(f"Step {step} metrics: {metrics_str}")

        if self.use_wandb and self._wandb_run is not None:
            try:
                import wandb

                wandb.log(metrics, step=step)
            except Exception as e:
                self.warning(f"Failed to log to WandB: {e}")

    def log_table(
        self, columns: list, data: list, title: str = "table"
    ) -> None:
        """Log tabular data for review.

        Args:
            columns: List of column names.
            data: List of row lists.
            title: Table title for WandB.
        """
        if self.use_wandb and self._wandb_run is not None:
            try:
                import wandb

                table = wandb.Table(columns=columns, data=data)
                wandb.log({title: table})
            except Exception as e:
                self.warning(f"Failed to log table to WandB: {e}")

    def __repr__(self) -> str:
        return f"Logger(name={self.name!r}, use_wandb={self.use_wandb})"
