"""Tests for wardrobe.common.color (owner: Avery). Uses only tests/fixtures, no other module needed."""

from pathlib import Path
from wardrobe.common.config import load_config, get, REPO_ROOT

def test_loads_level1_values():
    cfg = load_config()
    assert cfg["level1"]["grabcut_iters"] == 5
    assert get(cfg, "level1.white_balance") in ("none", "gray_world")

def test_paths_are_absolute_under_repo():
    cfg = load_config()
    assert isinstance(cfg["paths"]["raw_data"], Path)
    assert cfg["paths"]["raw_data"] == REPO_ROOT / "data" / "raw"
    assert cfg["level2"]["sam_checkpoint"].is_absolute()

def test_copies_are_independent():
    a = load_config(); a["level1"]["grabcut_iters"] = 99
    assert load_config()["level1"]["grabcut_iters"] == 5