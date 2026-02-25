from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load YAML config and resolve relative paths."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_dir = cfg_path.parent
    cfg["paths"] = _normalize_paths(cfg.get("paths", {}), base_dir)
    cfg.setdefault("release_lags", {})
    cfg.setdefault("processing", {})
    cfg.setdefault("estimation", {})
    cfg.setdefault("model", {})
    cfg.setdefault("series", {})
    cfg.setdefault("target", {})
    cfg.setdefault("nowcast", {})
    return cfg


def _normalize_paths(paths: Dict[str, Any], base_dir: Path) -> Dict[str, Path]:
    defaults = {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "output_dir": "output",
        "logs_dir": "logs",
        "release_calendar_path": "data/release_calendar.yaml",
    }
    for key, default in defaults.items():
        paths.setdefault(key, default)

    resolved: Dict[str, Path] = {}
    for key, value in paths.items():
        value_path = Path(str(value))
        if not value_path.is_absolute():
            value_path = (base_dir / value_path).resolve()
        resolved[key] = value_path

    resolved["root_dir"] = base_dir.resolve()
    return resolved
