"""Configuration loading and command-line overrides."""

from __future__ import annotations

import ast
import copy
import importlib.util
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    spec = importlib.util.spec_from_file_location("frkd_user_config", config_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load configuration from {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "CONFIG") or not isinstance(module.CONFIG, dict):
        raise ValueError(f"{config_path} must define a CONFIG dictionary")
    return copy.deepcopy(module.CONFIG)


def apply_overrides(config: dict[str, Any], values: list[str]) -> dict[str, Any]:
    result = copy.deepcopy(config)
    for value in values:
        if "=" not in value:
            raise ValueError(f"override must use KEY=VALUE syntax: {value!r}")
        key, raw = value.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError("override key cannot be empty")
        try:
            parsed = ast.literal_eval(raw.strip())
        except (ValueError, SyntaxError):
            parsed = raw.strip()
        result[key] = parsed
    return result
