"""Load the yearly sheets of the CGWB-style workbook into one long table with harmonised column names."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from geotabfm.config import ROOT, load_config

# normalised header (lowercase, alphanumerics only) -> canonical name
COLUMN_MAP = {
    "longitude": "lon",
    "latitude": "lat",
    "ecuscm": "ec",
    "ecµscm": "ec",
    "mintavgc": "tmin",
    "maxtavgc": "tmax",
    "annsumrainmm": "rain",
    "annavgrainmm": "rain_monthly_avg",
    "jandtwlmbgl": "dtwl_jan",
    "aprdtwlmbgl": "dtwl_apr",
    "augdtwlmbgl": "dtwl_aug",
    "novdtwlmbgl": "dtwl_nov",
    "ai": "ai_given",
    "lulc": "lulc",
    "petmmday": "pet",
    "popdensity": "pop_density",
    "sand": "sand",
    "silt": "silt",
    "clay": "clay",
    "soiltexture": "soil_texture_raw",
    "rock": "rock_raw",
    "distancefromshorelinekm": "shore_km_given",
    "riverbasinname": "basin_name",
    "subbasin": "sub_basin",
    "elevationm": "elevation",
}
DROP_COLS = {"sno", "2020ll", "with2021ll", "year"}
CANONICAL = sorted(set(COLUMN_MAP.values()))


def _norm(h: str) -> str:
    h = str(h).lower().replace("°", "").replace("(%)", "")
    return re.sub(r"[^a-z0-9µ]", "", h)


def harmonise(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    rename, dropped = {}, []
    for c in df.columns:
        n = _norm(c)
        if n in COLUMN_MAP:
            rename[c] = COLUMN_MAP[n]
        else:
            dropped.append(str(c))
    out = df.rename(columns=rename)[list(rename.values())]
    missing = [c for c in CANONICAL if c not in out.columns]
    for c in missing:
        out[c] = np.nan
    return out[CANONICAL], dropped, missing


def raw_path() -> Path:
    return ROOT / load_config()["data_path"]


def load_raw(use_cache: bool = True) -> tuple[pd.DataFrame, list[dict]]:
    """Return the stacked raw table (one row per sheet row) and a list of audit records."""
    cfg = load_config()
    cache = ROOT / cfg["interim_dir"] / "raw_stacked.parquet"
    audit_cache = cache.with_suffix(".audit.csv")
    if use_cache and cache.exists() and audit_cache.exists():
        return pd.read_parquet(cache), pd.read_csv(audit_cache).to_dict("records")

    sheets = pd.read_excel(raw_path(), sheet_name=[str(y) for y in cfg["ec_years"]], engine="openpyxl")
    frames, audit = [], []
    for year, df in sheets.items():
        df = df.dropna(how="all")
        h, dropped, missing = harmonise(df)
        h["year"] = int(year)
        audit.append(dict(step="load_sheet", year=str(year), rows_before=len(df), rows_after=len(h), affected=0,
                          note=f"dropped cols={dropped}; missing cols={missing}"))
        frames.append(h.dropna(axis=1, how="all") if h.notna().any().any() else h)
    raw = pd.concat([f.reindex(columns=CANONICAL + ["year"]) for f in frames], ignore_index=True)
    for c in raw.columns:
        if c not in ("basin_name", "sub_basin", "ec"):
            raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw["ec"] = raw["ec"].astype(str)
    raw["basin_name"] = raw["basin_name"].astype("string")
    raw["sub_basin"] = raw["sub_basin"].astype("string")
    cache.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(cache, index=False)
    pd.DataFrame(audit).to_csv(audit_cache, index=False)
    return raw, audit
