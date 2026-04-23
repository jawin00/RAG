"""YAML-backed config loader."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Dict with attribute access and path helpers."""

    def __getattr__(self, key: str) -> Any:
        try:
            val = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        if isinstance(val, dict):
            return Config(val)
        return val

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return Config(raw)


def resolve_paths(cfg: Config, root_override: str | None = None) -> Config:
    """Expand relative paths against root or override (e.g., /kaggle/working)."""
    root = root_override or cfg.paths.root
    cfg.paths.root = str(Path(root).resolve())
    for key in ("corpus", "indexes", "probes", "seeds", "rl_root", "eval"):
        rel = cfg.paths[key]
        if not os.path.isabs(rel):
            cfg.paths[key] = str((Path(root) / Path(rel).name).resolve())
    for k, v in cfg.paths.items():
        Path(v).mkdir(parents=True, exist_ok=True)
    return cfg
