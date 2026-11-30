"""Experiment runner: builds folds for an experiment group, runs every model, caches metrics + predictions.

Each run is stored as  results/runs/<basin>/<group>/<run_id>.json  (+ predictions as parquet). A run whose json
says ok/skipped is not repeated, so a crashed or disconnected session can simply be restarted.
"""
from __future__ import annotations

import json
import time
import traceback

import numpy as np
import pandas as pd

from geotabfm import splits
from geotabfm.config import load_config, processed_dir, profile, results_dir
from geotabfm.data.features import get_task
from geotabfm.metrics import classification_metrics, regression_metrics
from geotabfm.models.base import Ctx, SkipModel, get_model


def load_processed() -> pd.DataFrame:
    p = processed_dir() / "geotab.parquet"
    if not p.exists():
        raise FileNotFoundError("run `python scripts/build_data.py` first")
    return pd.read_parquet(p)


def _vram_reset():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _vram_peak():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 2**20
    except Exception:
        pass
    return 0.0


def run_one(model, task, fold, prof, all_df, basin, seed=0, raw_only=False):
    """Fit/predict one model on one fold and return (record, predictions DataFrame)."""
    cfg = load_config()
    Xtr, ytr, dtr = task.xy(fold.train)
    Xte, yte, dte = task.xy(fold.test)
    ctx = Ctx(seed=seed, quantiles=cfg["quantiles"], latlon_tr=dtr[["lat", "lon"]].values,
              latlon_te=dte[["lat", "lon"]].values, groups_tr=dtr["site_id"].values, profile=prof,
              all_df=all_df, basin=basin, task=task)
    fn = get_model(model)
    _vram_reset()
    t0 = time.time()
    out = fn(task.kind, Xtr, ytr, Xte, ctx)
    total = time.time() - t0
    fit_s = float(out.get("info", {}).pop("fit_s", total)) if isinstance(out.get("info"), dict) else total
    rec = dict(n_train=len(ytr), n_test=len(yte), fit_s=round(fit_s, 3), predict_s=round(max(total - fit_s, 0), 3),
               peak_vram_mb=round(_vram_peak(), 1), n_context=int(out.get("info", {}).get("n_context", len(ytr))),
               info=out.get("info", {}))
    if task.kind == "classification":
        rec["metrics"] = classification_metrics(yte, out, float(np.mean(ytr)))
    else:
        rec["metrics"] = regression_metrics(yte, out, cfg["quantiles"], log_target=task.target == "log_ec")
    pred = pd.DataFrame({"site_id": dte["site_id"].values, "year": dte["year"].values, "lat": dte["lat"].values,
                         "lon": dte["lon"].values, "y": yte})
    for k, v in out.items():
        if k != "info":
            pred[k] = np.asarray(v, float)
    return rec, pred


def folds_for(group, basin, prof, df_basin, all_df):
    """(task name, fold list, extra info) for one experiment group."""
    if group in ("baselines", "tfm"):
        folds, info, skipped = splits.main_folds(df_basin, prof)
        return [("T1", folds), ("T2", folds)], dict(s2=info, s3_skipped=skipped)
    if group == "curves":
        return [("T1", splits.s5_curves(df_basin, prof["curve_sizes"], prof["curve_repeats"]))], {}
    if group == "transfer":
        return [("T1", splits.s4_transfer(all_df, basin, prof["transfer_k"], prof["transfer_repeats"],
                                          prof["source_rows"]))], {}
    if group == "t3":
        s2, info = splits.s2_spatial(df_basin, prof["n_folds"])
        return [("T3", s2)], dict(s2=info)
    if group == "adapt":
        s2, info = splits.s2_spatial(df_basin, prof["n_folds"])
        s4 = splits.s4_transfer(all_df, basin, [0, 50], 1, prof["source_rows"])
        return [("T1", s2), ("T1-S4", s4)], dict(s2=info)
    raise KeyError(group)


def run_group(group, basin, profile_name, models=None, force=False):
    cfg = load_config()
    prof = profile(profile_name)
    res = results_dir()
    all_df = load_processed()
    df_basin = all_df[all_df["basin"] == basin].reset_index(drop=True)
    if df_basin.empty:
        raise ValueError(f"basin {basin!r} has no rows; see scripts/basin_card.py --list")
    models = models or cfg["groups"][group]
    print(f"\n===== group={group} basin={basin} profile={profile_name} =====")
    plan, extra = folds_for(group, basin, prof, df_basin, all_df)
    run_dir = res / "runs" / basin / group
    pred_dir = res / "preds" / basin / group
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    counts = dict(ok=0, cached=0, skipped=0, failed=0)
    for task_name, folds in plan:
        task_key = task_name.split("-")[0]
        for fold in folds:
            for model in models:
                if group == "adapt":
                    # cross-basin fine-tuning only makes sense on transfer folds, everything else on S2
                    if (task_name == "T1-S4") != (model == "tabpfn_xbft"):
                        continue
                raw_only = model.endswith("_rawfeat")
                base_model = model.replace("_rawfeat", "") if raw_only else model
                task = get_task(task_key, raw_only=raw_only)
                run_id = f"{model}__{task_key}__{fold.split}__{fold.fold_id}"
                jpath = run_dir / f"{run_id}.json"
                if jpath.exists() and not force:
                    st = json.loads(jpath.read_text()).get("status")
                    if st in ("ok", "skipped"):
                        counts["cached"] += 1
                        continue
                print(f"  [{basin}/{group}] {run_id}  n_train={len(fold.train)} n_test={len(fold.test)}", flush=True)
                seed = int(fold.fold_id.split("_")[0].replace("seed", "")) if fold.fold_id.startswith("seed") else 0
                rec = dict(run_id=run_id, basin=basin, group=group, model=model, task=task_key, split=fold.split,
                           fold=fold.fold_id, meta=fold.meta, profile=profile_name)
                try:
                    r, pred = run_one(base_model, task, fold, prof, all_df, basin, seed=seed, raw_only=raw_only)
                    rec.update(r, status="ok")
                    pred.to_parquet(pred_dir / f"{run_id}.parquet", index=False)
                    m = r["metrics"]
                    key = "rmse" if "rmse" in m else "roc_auc"
                    print(f"      ok  {key}={m[key]:.4f}  fit {r['fit_s']:.1f}s  pred {r['predict_s']:.1f}s", flush=True)
                    counts["ok"] += 1
                except SkipModel as e:
                    rec.update(status="skipped", error=str(e))
                    print(f"      skipped: {e}")
                    counts["skipped"] += 1
                except Exception as e:  # never drop a failure silently
                    rec.update(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
                    print(f"      FAILED: {type(e).__name__}: {e}")
                    counts["failed"] += 1
                jpath.write_text(json.dumps(rec, indent=1, default=str))
    print(f"[{basin}/{group}] " + " ".join(f"{k}={v}" for k, v in counts.items()))
    return counts, extra


def collect_runs(res=None) -> pd.DataFrame:
    res = res or results_dir()
    rows = []
    for p in (res / "runs").rglob("*.json"):
        r = json.loads(p.read_text())
        base = {k: r.get(k) for k in ("run_id", "basin", "group", "model", "task", "split", "fold", "status", "error",
                                      "n_train", "n_test", "fit_s", "predict_s", "peak_vram_mb", "n_context")}
        base.update({f"meta_{k}": v for k, v in (r.get("meta") or {}).items()})
        info = r.get("info") or {}
        base["weights"] = info.get("weights", "")
        base["fallback"] = info.get("fallback", "")
        base.update(r.get("metrics") or {})
        rows.append(base)
    return pd.DataFrame(rows)
