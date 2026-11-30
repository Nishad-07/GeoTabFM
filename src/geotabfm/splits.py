"""Leakage-safe validation splits.

S1 random, grouped by well (site_id)        S2 spatial-block CV (block size from the variogram range)
S3 temporal (train on earlier years)         S4 transfer from other basins into the target basin
S5 sample-efficiency (subsets of an S2 training fold)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold

from geotabfm import spatial
from geotabfm.config import load_config

N_FOLDS = 5


@dataclass
class Fold:
    split: str
    fold_id: str
    train: pd.DataFrame
    test: pd.DataFrame
    meta: dict = field(default_factory=dict)


def _group_kfold(groups, n_splits, seed):
    """GroupKFold with a shuffled group order so different seeds give different folds."""
    uniq = pd.unique(groups)
    rng = np.random.default_rng(seed)
    perm = {g: i for i, g in enumerate(rng.permutation(uniq))}
    codes = np.array([perm[g] for g in groups])
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=codes))


def s1_random(df, n_folds, seeds):
    out = []
    for s in seeds:
        for k, (tr, te) in enumerate(_group_kfold(df["site_id"].values, N_FOLDS, s)[:n_folds]):
            fid = f"seed{s}" if n_folds == 1 else f"seed{s}_f{k}"
            out.append(Fold("S1", fid, df.iloc[tr], df.iloc[te]))
    return out


def spatial_blocks(df, target="log_ec"):
    cfg = load_config()
    xy = spatial.to_km(df["lat"], df["lon"])
    c, g, _ = spatial.empirical_variogram(xy, df[target].values)
    rng_km = spatial.fit_range_km(c, g)
    block = float(np.clip(rng_km, cfg["block_km_min"], cfg["block_km_max"]))
    bx = np.floor(xy[:, 0] / block).astype(int)
    by = np.floor(xy[:, 1] / block).astype(int)
    blocks = pd.Series(bx).astype(str).values + "_" + pd.Series(by).astype(str).values
    method = "grid"
    if len(np.unique(blocks)) < 2 * N_FOLDS:
        # basin too small for the grid: fall back to k-means clusters of coordinates
        n_cl = min(2 * N_FOLDS, max(N_FOLDS, len(df) // 50))
        blocks = KMeans(n_cl, n_init=10, random_state=0).fit_predict(xy).astype(str)
        method = "kmeans"
    return blocks, dict(method=method, block_km=round(block), variogram_range_km=round(rng_km))


def s2_spatial(df, n_folds):
    blocks, info = spatial_blocks(df)
    folds = list(GroupKFold(n_splits=N_FOLDS).split(np.zeros(len(df)), groups=blocks))
    out = [Fold("S2", str(k), df.iloc[tr], df.iloc[te], info) for k, (tr, te) in enumerate(folds[:n_folds])]
    return out, info


def s3_temporal(df, n_folds):
    specs = [("holdout2023", 2023), ("roll2020", 2020), ("roll2021", 2021), ("roll2022", 2022)]
    out, skipped = [], []
    for name, y in (specs[:1] if n_folds == 1 else specs):
        tr, te = df[df["year"] < y], df[df["year"] == y]
        if len(te) < 30 or len(tr) < 100:
            skipped.append(name)
            continue
        out.append(Fold("S3", name, tr, te))
    return out, skipped


def s4_transfer(all_df, basin, k_list, repeats, source_rows, seed0=0):
    """Train on other basins (+ k wells of the target basin); test on the remaining target wells."""
    src_all = all_df[(all_df["basin"] != basin) & (all_df["basin"] != "unknown")]
    tgt = all_df[all_df["basin"] == basin]
    out = []
    for r in range(repeats):
        rng = np.random.default_rng(seed0 + r)
        src = src_all.iloc[rng.choice(len(src_all), min(source_rows, len(src_all)), replace=False)]
        sites = tgt["site_id"].unique()
        for k in k_list:
            if k == 0:
                out.append(Fold("S4", f"k0__r{r}__src", src, tgt, dict(k=0, mode="src", repeat=r)))
                continue
            pick = rng.choice(sites, min(k, len(sites) - 1), replace=False)
            tgt_tr = tgt[tgt["site_id"].isin(pick)]
            tgt_te = tgt[~tgt["site_id"].isin(pick)]
            out.append(Fold("S4", f"k{k}__r{r}__src+tgt", pd.concat([src, tgt_tr]), tgt_te,
                            dict(k=k, mode="src+tgt", repeat=r)))
            out.append(Fold("S4", f"k{k}__r{r}__tgt", tgt_tr, tgt_te, dict(k=k, mode="tgt", repeat=r)))
    return out


def s5_curves(df, sizes, repeats):
    base, _ = s2_spatial(df, 1)
    f0 = base[0]
    out = []
    for n in sizes:
        if n >= len(f0.train):
            continue
        for r in range(repeats):
            sub = f0.train.sample(n=n, random_state=r)
            out.append(Fold("S5", f"0__n{n}__r{r}", sub, f0.test, dict(n_sub=n, repeat=r)))
    return out


def main_folds(df, prof):
    """S1 + S2 + S3 folds for the main benchmark."""
    s2, info = s2_spatial(df, prof["n_folds"])
    s3, skipped = s3_temporal(df, prof["n_folds"])
    return s1_random(df, prof["n_folds"], prof["seeds"]) + s2 + s3, info, skipped
