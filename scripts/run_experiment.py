"""Run one or more experiment groups.

    python scripts/run_experiment.py --group baselines --basin target --profile smoke
    python scripts/run_experiment.py --group tfm,curves,transfer --basin mahi --profile quick
    python scripts/run_experiment.py --group interpret --basin narmada --profile full
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geotabfm.config import resolve_basins  # noqa: E402
from geotabfm.runner import load_processed, run_group  # noqa: E402

GROUPS = ["baselines", "tfm", "curves", "transfer", "adapt", "t3", "interpret"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, help=f"comma list of {GROUPS} or 'all'")
    ap.add_argument("--basin", default="target")
    ap.add_argument("--profile", default="smoke")
    ap.add_argument("--models", default=None, help="comma list to restrict the models of the group")
    ap.add_argument("--force", action="store_true", help="re-run cached runs")
    a = ap.parse_args()
    groups = GROUPS if a.group == "all" else a.group.split(",")
    models = a.models.split(",") if a.models else None
    for basin in resolve_basins(a.basin, a.profile):
        for g in groups:
            if g == "interpret":
                from geotabfm.interpret import run_importance
                print(f"\n===== group=interpret basin={basin} profile={a.profile} =====")
                run_importance(basin, a.profile, load_processed())
                continue
            run_group(g, basin, a.profile, models=models, force=a.force)


if __name__ == "__main__":
    main()
