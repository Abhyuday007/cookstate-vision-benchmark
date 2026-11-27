from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration and validate the required top-level sections."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {"project", "data", "models", "training", "evaluation", "export", "benchmark"}
    missing = required - set(config or {})
    if missing:
        raise ValueError(f"Missing config sections: {sorted(missing)}")
    return config

