"""Basin helper: list basins, fuzzy-match a name, or print a summary card for one basin."""
import argparse
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geotabfm.config import results_dir  # noqa: E402
from geotabfm.runner import load_processed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--match", default=None)
    ap.add_argument("--basin", default=None)
    a = ap.parse_args()
    df = load_processed()
    if a.list:
        names = df.groupby("basin")["basin_name"].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else "")
        for b, n in df["basin"].value_counts().items():
            print(f"{b:25s} {n:6d}  {names.get(b, '')}")
    if a.match:
        q = a.match.lower()
        scores = {b: difflib.SequenceMatcher(None, q, b.replace('_', ' ')).ratio() for b in df["basin"].unique()}
        print(f"Best matches for {a.match!r}")
        for b, s in sorted(scores.items(), key=lambda kv: -kv[1])[:5]:
            print(f"  {b:24s} score={s:.3f}")
        sub = df[df["sub_basin"].fillna("").str.lower().str.contains(q)]
        if len(sub):
            print("Sub-basins containing that word (it may be a sub-basin):")
            print(sub.groupby(["basin", "sub_basin"]).size().to_string())
    if a.basin:
        d = df[df["basin"] == a.basin]
        yr = d.groupby("year").agg(rows=("ec", "size"), median_ec=("ec", "median"),
                                   pct_gt2000=("ec", lambda s: round((s > 2000).mean(), 3)))
        miss = (100 * d[["elevation", "tmin", "tmax", "rain", "pet", "ai", "dtwl_jan", "dtwl_apr", "dtwl_aug", "dtwl_nov",
                         "sand", "silt", "clay", "pop_density", "shore_km"]].isna().mean()).round(1).to_frame("pct_missing")
        txt = [f"# Basin card: {a.basin}\n",
               f"- rows (site-years): {len(d):,}; unique sites: {d['site_id'].nunique():,}",
               f"- extent: lat {d['lat'].min():.2f}-{d['lat'].max():.2f}, lon {d['lon'].min():.2f}-{d['lon'].max():.2f}",
               f"- EC uS/cm: median {d['ec'].median():.0f}, p90 {d['ec'].quantile(0.9):.0f}, max {d['ec'].max():.0f}",
               f"- share EC > 2000: {100 * (d['ec'] > 2000).mean():.1f} %; EC > 3000: {100 * (d['ec'] > 3000).mean():.1f} %",
               f"- sub-basins: {d['sub_basin'].nunique()}\n", "## Rows per year\n", yr.to_markdown(), "",
               "## Missingness (% of rows)\n", miss.to_markdown()]
        out = "\n".join(txt)
        print(out)
        (results_dir() / "tables" / f"basin_card_{a.basin}.md").write_text(out, encoding="utf-8")


if __name__ == "__main__":
    main()
