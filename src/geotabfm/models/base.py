"""Model registry. Every model is a function

    fn(kind, Xtr, ytr, Xte, ctx) -> dict(pred=..., q05=..., ..., info={})        (regression)
                                  -> dict(proba=..., info={})                      (classification)

`ctx` carries coordinates, seeds, the profile and (for some adaptation rungs) the full national table.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REGISTRY: dict[str, callable] = {}


class SkipModel(Exception):
    """Raised when a model cannot run in this environment (missing licence, no GPU, ...). Logged as `skipped`."""


def register(name):
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


@dataclass
class Ctx:
    seed: int = 0
    quantiles: list = field(default_factory=lambda: [0.05, 0.1, 0.5, 0.9, 0.95])
    latlon_tr: np.ndarray | None = None
    latlon_te: np.ndarray | None = None
    groups_tr: np.ndarray | None = None
    profile: dict = field(default_factory=dict)
    all_df: pd.DataFrame | None = None      # national table (for cross-basin rungs)
    basin: str = ""
    task: object = None


def qkey(q: float) -> str:
    return f"q{int(round(q * 100)):02d}"


def get_model(name: str):
    # import side-effect registers the models
    from geotabfm.models import adapt, baselines, tfm  # noqa: F401
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}")
    return REGISTRY[name]
