"""Project configuration and paths."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict:
    p = Path(path) if path else ROOT / "configs" / "project.yaml"
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def results_dir() -> Path:
    """Results go to $GEOTABFM_RESULTS (e.g. Google Drive on Colab) or ./results."""
    d = Path(os.environ.get("GEOTABFM_RESULTS", ROOT / "results"))
    for sub in ["tables", "figures", "preds", "runs"]:
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def processed_dir() -> Path:
    d = ROOT / load_config()["processed_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def profile(name: str) -> dict:
    cfg = load_config()
    if name not in cfg["profiles"]:
        raise KeyError(f"unknown profile {name!r}; choose from {list(cfg['profiles'])}")
    return cfg["profiles"][name]


def resolve_basins(basin: str, profile_name: str) -> list[str]:
    """`target` -> configured target basin, or the profile's proxy basins while it is unset."""
    cfg = load_config()
    if basin != "target":
        return [b.strip() for b in basin.split(",")]
    if cfg.get("target_basin"):
        return [cfg["target_basin"]]
    proxies = profile(profile_name)["proxy_basins"]
    print(f"[config] target_basin is null -> using profile proxy basins {proxies}")
    return list(proxies)
