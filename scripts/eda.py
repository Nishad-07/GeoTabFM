"""Exploratory figures of the cleaned national table."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from geotabfm.config import results_dir  # noqa: E402
from geotabfm.data.features import feature_list  # noqa: E402
from geotabfm.runner import load_processed  # noqa: E402


def main():
    df = load_processed()
    fig_dir = results_dir() / "figures"

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(df["ec"].clip(upper=10000), bins=80, color="#4C72B0")
    ax[0].set(xlabel="EC (uS/cm, clipped at 10,000)", ylabel="site-years", title="EC distribution")
    ax[1].hist(df["log_ec"], bins=80, color="#55A868")
    ax[1].axvline(np.log1p(2000), color="k", ls="--", lw=1, label="EC = 2000")
    ax[1].set(xlabel="log1p(EC)", title="Modelling target (T1)")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(fig_dir / "eda_ec_distribution.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 7))
    s = ax.scatter(df["lon"], df["lat"], c=df["log_ec"], s=1.5, cmap="viridis", vmin=5, vmax=9)
    for b in ["narmada", "mahi"]:
        d = df[df["basin"] == b]
        ax.text(d["lon"].median(), d["lat"].median(), b.capitalize(), fontsize=10, weight="bold", color="crimson")
    fig.colorbar(s, ax=ax, label="log1p(EC)", shrink=0.7)
    ax.set(xlabel="longitude", ylabel="latitude", title="Groundwater EC at all wells, 2016-2023")
    ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_ec_map.png", dpi=150); plt.close(fig)

    rows = df.pivot_table(index="basin", columns="year", values="ec", aggfunc="size", fill_value=0)
    rows = rows.loc[rows.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(rows.values, aspect="auto", cmap="Blues")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows.index, fontsize=8)
    ax.set_xticks(range(rows.shape[1])); ax.set_xticklabels(rows.columns)
    fig.colorbar(im, ax=ax, label="rows"); ax.set_title("Rows per basin and year")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_rows_basin_year.png", dpi=150); plt.close(fig)

    feats = feature_list()
    miss = df.groupby("year")[feats].apply(lambda d: d.isna().mean() * 100)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    im = ax.imshow(miss.values, aspect="auto", cmap="Reds", vmin=0, vmax=100)
    ax.set_xticks(range(len(feats))); ax.set_xticklabels(feats, rotation=75, fontsize=7)
    ax.set_yticks(range(len(miss))); ax.set_yticklabels(miss.index)
    fig.colorbar(im, ax=ax, label="% missing"); ax.set_title("Missingness by year")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_missingness.png", dpi=150); plt.close(fig)

    corr = df[feats + ["log_ec"]].corr(method="spearman")["log_ec"].drop("log_ec").sort_values()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.barh(corr.index, corr.values, color=np.where(corr.values > 0, "#C44E52", "#4C72B0"))
    ax.set(xlabel="Spearman correlation with log EC", title="Feature correlations (national)")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_correlations.png", dpi=150); plt.close(fig)
    print(f"[eda] figures written to {fig_dir}")


if __name__ == "__main__":
    main()
