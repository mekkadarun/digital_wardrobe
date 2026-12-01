"""Load settings from configs/config.yaml."""
# Owner: Avery
# In:   path to YAML
# Out:  dict of settings

# Usage:
#   from wardrobe.common.config import load_config, get
#   cfg = load_config()
#   iters = cfg["level1"]["grabcut_iters"]          # 5
#   iters = get(cfg, "level1.grabcut_iters")        # same thing, dotted key
#   raw_dir = cfg["paths"]["raw_data"]              # absolute Path to <repo>/data/raw

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# src/wardrobe/common/config.py -> parents[3] is the repo root
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"

# Settings outside the "paths" section that are also file paths.
# Every value inside "paths" is resolved automatically.
EXTRA_PATH_KEYS = (
    ("level2", "pose_model"),
    ("level2", "sam_checkpoint"),
    ("evaluation", "labels"),
)


def _resolve(value: Any) -> Any:
    """Turn a repo-relative path string into an absolute Path. Leaves absolute paths alone."""
    if not isinstance(value, str):
        return value
    p = Path(value).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


@lru_cache(maxsize=None)
def _load_cached(path_str: str) -> dict:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping at the top level")

    # Resolve every entry in the "paths" section
    for key, value in (cfg.get("paths") or {}).items():
        cfg["paths"][key] = _resolve(value)

    # Resolve the other known path settings
    for section, key in EXTRA_PATH_KEYS:
        if section in cfg and key in (cfg[section] or {}):
            cfg[section][key] = _resolve(cfg[section][key])

    return cfg


def load_config(path: str | Path | None = None) -> dict:
    """Load the YAML config and return a dict.

    The file is read once and cached. Each call returns its own copy, so a caller
    can change its dict without affecting other modules.
    """
    path = Path(path).resolve() if path is not None else DEFAULT_CONFIG_PATH
    return copy.deepcopy(_load_cached(str(path)))


def get(cfg: dict, dotted_key: str, default: Any = ...) -> Any:
    """Look up a nested value, e.g. get(cfg, "level1.morph_kernel").

    Raises KeyError if the key is missing and no default is given.
    """
    node: Any = cfg
    for part in dotted_key.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif default is not ...:
            return default
        else:
            raise KeyError(f"Missing config key: {dotted_key!r} (stopped at {part!r})")
    return node
