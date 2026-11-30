"""Cleaning steps. Every step appends a before/after record to the audit log so nothing is dropped silently."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

INDIA_BBOX = dict(lat=(6.0, 37.5), lon=(68.0, 97.5))
NUMERIC = ["lat", "lon", "tmin", "tmax", "rain", "dtwl_jan", "dtwl_apr", "dtwl_aug", "dtwl_nov", "ai_given",
           "pet", "pop_density", "sand", "silt", "clay", "shore_km_given", "elevation"]


def basin_slug(name) -> str:
    """Map the free-text basin label to a short slug (several labels differ between years)."""
    if name is None or (isinstance(name, float) and np.isnan(name)) or pd.isna(name) or not str(name).strip():
        return ""
    s = str(name).lower().replace("&", "and")
    rules = [
        (("mahanadi", "godavari"), "efr_mahanadi_godavari"),
        (("godavari", "krishna"), "efr_godavari_krishna"),
        (("pennar", "cauvery"), "efr_pennar_cauvery"),
        (("south of cauvery",), "efr_south_of_cauvery"),
        (("south of tapi",), "wfr_south_of_tapi"),
        (("north of tapi",), "wfr_north_of_tapi"),
        (("kutch",), "wfr_kutch_saurashtra"),
        (("bangladesh",), "minor_to_bangladesh"),
        (("myanmar",), "minor_to_myanmar"),
        (("krishna",), "krishna_pennar"),
        (("pennar",), "krishna_pennar"),
    ]
    for keys, slug in rules:
        if all(k in s for k in keys):
            return slug
    for b in ["ganga", "indus", "brahmaputra", "barak", "godavari", "mahanadi", "cauvery", "narmada", "tapi",
              "mahi", "sabarmati", "subernarekha", "brahmani", "andaman", "lakshadweep"]:
        if b in s:
            return b
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")[:30]


class Auditor:
    def __init__(self, records=None):
        self.records = list(records or [])

    def log(self, step, year, before, after, affected, note=""):
        self.records.append(dict(step=step, year=str(year), rows_before=int(before), rows_after=int(after),
                                 affected=int(affected), note=note))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)


def clean_year(df: pd.DataFrame, year, aud: Auditor) -> pd.DataFrame:
    df = df.copy()
    n0 = len(df)
    # 1. EC: non-numeric, missing and non-positive values are dropped
    ec_str = df["ec"].astype(str).str.strip()
    missing = ec_str.isin(["nan", "None", "", "<NA>"])
    ec = pd.to_numeric(ec_str, errors="coerce")
    nonnum = ec.isna() & ~missing
    nonpos = ec.notna() & (ec <= 0)
    df["ec"] = ec
    df = df[ec.notna() & (ec > 0)]
    aud.log("drop_invalid_ec", year, n0, len(df), n0 - len(df),
            f"non-numeric={int(nonnum.sum())}, missing={int(missing.sum())}, <=0={int(nonpos.sum())}")

    # 2. sentinel values
    num = df[NUMERIC]
    sentinel = num <= -999
    df[NUMERIC] = num.mask(sentinel)
    aud.log("sentinel_-9999_to_nan", year, len(df), len(df), int(sentinel.any(axis=1).sum()), "values <= -999 set to NaN")

    # 3. latitude/longitude swapped in the source (lat looks like a lon and vice versa)
    swap = df["lat"].between(*INDIA_BBOX["lon"]) & df["lon"].between(*INDIA_BBOX["lat"])
    df.loc[swap, ["lat", "lon"]] = df.loc[swap, ["lon", "lat"]].values
    aud.log("swap_lat_lon", year, len(df), len(df), int(swap.sum()), "lat/lon columns swapped in source")

    # 4. coordinates outside India
    ok = df["lat"].between(*INDIA_BBOX["lat"]) & df["lon"].between(*INDIA_BBOX["lon"])
    b = len(df)
    df = df[ok]
    aud.log("drop_out_of_bbox_coords", year, b, len(df), b - len(df), "e.g. (0,0) or lon=793")

    # 5. zeros that really mean "missing"
    soil0 = (df[["sand", "silt", "clay"]].fillna(0) == 0).all(axis=1) & df[["sand", "silt", "clay"]].notna().all(axis=1)
    df.loc[soil0, ["sand", "silt", "clay"]] = np.nan
    z = soil0.copy()
    for c in ["rain", "pet", "ai_given"]:
        zc = df[c] == 0
        df.loc[zc, c] = np.nan
        z |= zc
    aud.log("zeros_to_nan", year, len(df), len(df), int(z.sum()), "sand=silt=clay=0, rain=0, PET=0, AI=0")

    # 6. implausible shoreline distances
    far = df["shore_km_given"] > 1600
    df.loc[far, "shore_km_given"] = np.nan
    aud.log("shore_given_gt_1600km_to_nan", year, len(df), len(df), int(far.sum()), "implausible for India")
    return df


def recompute_aridity(df: pd.DataFrame) -> pd.DataFrame:
    """AI = annual rain / annual PET. The 2023 sheet's AI column is on a different scale, so we recompute for all years."""
    df["ai"] = df["rain"] / (df["pet"] * 365.0)
    df.loc[~np.isfinite(df["ai"]), "ai"] = np.nan
    return df


def add_site_id(df: pd.DataFrame, decimals: int) -> pd.DataFrame:
    df["site_id"] = df["lat"].round(decimals).map(lambda v: f"{v:.{decimals}f}") + "_" + \
        df["lon"].round(decimals).map(lambda v: f"{v:.{decimals}f}")
    return df


def dedupe_site_year(df: pd.DataFrame, aud: Auditor) -> pd.DataFrame:
    b = len(df)
    num_cols = [c for c in df.columns if c not in ("site_id", "year", "basin_name", "sub_basin", "basin")
                and pd.api.types.is_numeric_dtype(df[c])]
    agg = {c: "median" for c in num_cols}
    agg.update({c: "first" for c in ("basin_name", "sub_basin", "basin") if c in df.columns})
    out = df.groupby(["site_id", "year"], as_index=False).agg(agg)
    aud.log("dedupe_site_year", "all", b, len(out), b - len(out), "rows sharing (site_id, year) aggregated (median EC)")
    return out


def recover_blank_basin(df: pd.DataFrame, aud: Auditor, max_km: float = 25.0) -> pd.DataFrame:
    blank = df["basin"] == ""
    n_blank = int(blank.sum())
    # (a) from the sub-basin label: the most common basin among rows with the same sub_basin
    sub_map = (df[~blank & df["sub_basin"].notna()].groupby("sub_basin")["basin"]
               .agg(lambda s: s.value_counts().index[0]))
    from_sub = blank & df["sub_basin"].map(sub_map).notna()
    df.loc[from_sub, "basin"] = df.loc[from_sub, "sub_basin"].map(sub_map)
    # (b) nearest labelled well within max_km
    blank = df["basin"] == ""
    n_nn = 0
    if blank.any():
        lab = df[~blank]
        tree = BallTree(np.radians(lab[["lat", "lon"]].values), metric="haversine")
        d, i = tree.query(np.radians(df.loc[blank, ["lat", "lon"]].values), k=1)
        d_km = d[:, 0] * 6371.0
        close = d_km <= max_km
        idx = df.index[blank][close]
        df.loc[idx, "basin"] = lab["basin"].values[i[close, 0]]
        n_nn = int(close.sum())
    still = df["basin"] == ""
    df.loc[still, "basin"] = "unknown"
    aud.log("recover_blank_basin", "all", len(df), len(df), n_blank,
            json.dumps(dict(blank_before=n_blank, filled_from_sub_basin=int(from_sub.sum()),
                            filled_from_nearest_neighbour=n_nn, still_blank_set_unknown=int(still.sum()))))
    return df


def clean_all(raw: pd.DataFrame, load_audit: list[dict], site_round: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    aud = Auditor(load_audit)
    parts = [clean_year(g, y, aud) for y, g in raw.groupby("year", sort=True)]
    df = pd.concat(parts, ignore_index=True)
    df = recompute_aridity(df)
    df["shore_km"] = df["shore_km_given"]
    df["basin"] = df["basin_name"].map(basin_slug).fillna("")
    df = add_site_id(df, site_round)
    df = dedupe_site_year(df, aud)
    df = recover_blank_basin(df, aud)
    df["log_ec"] = np.log1p(df["ec"])
    return df.sort_values(["basin", "year", "site_id"]).reset_index(drop=True), aud.frame()
