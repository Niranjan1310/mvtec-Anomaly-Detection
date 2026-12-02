"""Console + file logging setup."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = "mvtec_ad",
    log_dir: str = "results/logs",
    level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """Create a logger that writes to both console and file.

    Args:
        name: Logger name.
        log_dir: Directory for log files.
        level: Logging level.
        log_file: Optional specific log file name.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    if log_file is None:
        log_file = f"{name}.log"
    file_handler = logging.FileHandler(
        os.path.join(log_dir, log_file), mode="a"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
