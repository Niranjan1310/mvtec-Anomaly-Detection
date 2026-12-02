"""Load and validate the YAML configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str = "configs/default.yaml") -> Dict[str, Any]:
    """Load a YAML config file and resolve project-relative paths."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    root = Path(config["project"]["root"])
    for key in ("data_dir", "checkpoint_dir", "results_dir", "log_dir"):
        config["project"][key] = str(root / config["project"][key])

    return config


def validate_config(config: Dict[str, Any]) -> None:
    """Validate required configuration sections and value ranges."""
    for section in ("project", "seed", "hardware", "data"):
        if section not in config:
            raise ValueError(f"Missing required config section: '{section}'")

    if config["data"]["image_size"] not in (128, 224, 256, 320):
        raise ValueError(
            f"image_size must be 128, 224, 256, or 320, got {config['data']['image_size']}"
        )

    if not 0 < config["data"]["val_split"] < 1:
        raise ValueError(f"val_split must be between 0 and 1, got {config['data']['val_split']}")

    if config["data"]["batch_size"] < 1:
        raise ValueError(f"batch_size must be >= 1, got {config['data']['batch_size']}")
