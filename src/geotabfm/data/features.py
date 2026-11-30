"""Feature engineering and task definitions (T1 regression, T2 classification, T3 exploratory)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from geotabfm.config import load_config

DTWL = ["dtwl_jan", "dtwl_apr", "dtwl_aug", "dtwl_nov"]
CATEGORICAL = ["soil_texture", "rock", "lulc"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # rotated coordinates let trees cut space along oblique directions (Moller et al. 2020)
    for deg in (30, 60, 120, 150):
        t = np.deg2rad(deg)
        df[f"rot{deg}"] = df["lon"] * np.cos(t) + df["lat"] * np.sin(t)
    df["dtwl_mean"] = df[DTWL].mean(axis=1)
    df["dtwl_fluct"] = df["dtwl_apr"] - df["dtwl_nov"]  # pre- minus post-monsoon depth = seasonal recharge
    df["log_pop_density"] = np.log1p(df["pop_density"].clip(lower=0))
    df["soil_texture"] = df["soil_texture_raw"].round()
    df["rock"] = df["rock_raw"].round()
    return df


@dataclass
class Task:
    name: str
    kind: str          # "regression" | "classification"
    target: str
    features: list[str]

    def xy(self, df: pd.DataFrame):
        d = df[df[self.target].notna()] if self.kind == "regression" else df
        return d[self.features].astype(float), d[self.target].astype(float).values, d


def feature_list(raw_only: bool = False) -> list[str]:
    cfg = load_config()
    feats = list(cfg["raw_features"])
    if not raw_only:
        feats += cfg["engineered_features"] + ["soil_texture", "rock"]
    return feats


def get_task(name: str, raw_only: bool = False) -> Task:
    cfg = load_config()
    feats = feature_list(raw_only)
    if name == "T1":
        return Task("T1", "regression", "log_ec", feats)
    if name == "T2":
        return Task("T2", "classification", "high_ec", feats)
    if name == "T3":
        # exploratory: seasonal water-table fluctuation from non-groundwater covariates
        drop = set(DTWL) | {"dtwl_fluct", "dtwl_mean"}
        return Task("T3", "regression", "dtwl_fluct", [f for f in feats if f not in drop])
    raise KeyError(name)


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    thr = load_config()["high_ec_threshold"]
    df["high_ec"] = (df["ec"] > thr).astype(int)
    return df
