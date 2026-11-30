"""Build every table and figure from the cached runs in results/. Nothing here re-trains a model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from geotabfm import stats  # noqa: E402
from geotabfm.config import results_dir  # noqa: E402
from geotabfm.runner import collect_runs  # noqa: E402

GBMS = ["lgbm", "xgb", "catboost"]
FMS = ["tabpfn", "tabicl", "tabfm", "tabfm_ens"]


def md(df, floatfmt=".3f"):
    return df.to_markdown(floatfmt=floatfmt) if len(df) else "_no runs_"


def main_table(r, task):
    d = r[(r["task"] == task) & (r["group"].isin(["baselines", "tfm"])) & (r["status"] == "ok")]
    cols = {"T1": ["rmse", "r2", "mae_uS", "spearman", "cov80", "cov90", "width90", "pinball"],
            "T2": ["roc_auc", "pr_auc", "brier", "f1_prev"], "T3": ["rmse", "r2", "mae", "spearman"]}[task]
    cols = [c for c in cols if c in d.columns]
    g = d.groupby(["split", "model"])
    t = g[cols].mean()
    for c in ("rmse", "roc_auc"):
        if c in cols:
            t[c + "_std"] = g[c].std()
    t["n_folds"] = g.size()
    return t


def pooled_t2(res, basin, r):
    """AUCs on pooled out-of-fold predictions (a single spatial fold may contain almost no saline wells)."""
    rows = []
    d = r[(r["task"] == "T2") & (r["status"] == "ok") & (r["basin"] == basin)]
    for (split, model), g in d.groupby(["split", "model"]):
        parts = []
        for _, row in g.iterrows():
            p = res / "preds" / basin / row["group"] / f"{row['run_id']}.parquet"
            if p.exists():
                parts.append(pd.read_parquet(p))
        if not parts:
            continue
        pp = pd.concat(parts)
        if pp["y"].nunique() < 2:
            continue
        rows.append(dict(split=split, model=model, roc_auc=roc_auc_score(pp["y"], pp["proba"]),
                         pr_auc=average_precision_score(pp["y"], pp["proba"]), prevalence=pp["y"].mean(), n=len(pp)))
    return pd.DataFrame(rows).set_index(["split", "model"]) if rows else pd.DataFrame()


def fig_bars(t, basin, fig_dir):
    t = t.reset_index()
    models = [m for m in ["mean", "ridge", "idw", "knn_geo", "rf", "lgbm", "xgb", "catboost", "tabicl", "tabpfn",
                          "tabfm", "tabfm_ens"] if m in t["model"].unique()]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / 3
    for j, s in enumerate(["S1", "S2", "S3"]):
        v = t[t["split"] == s].set_index("model").reindex(models)
        ax.bar(np.arange(len(models)) + (j - 1) * w, v["rmse"], w, yerr=v.get("rmse_std"), label=s, capsize=2)
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=30)
    ax.set_ylim(0.3, None); ax.set_ylabel("RMSE of log1p(EC)"); ax.legend(title="split")
    ax.set_title(f"T1 regression, {basin}: mean +- sd over folds")
    fig.tight_layout(); fig.savefig(fig_dir / f"main_T1_{basin}.png", dpi=150); plt.close(fig)


def fig_curves(r, basin, fig_dir):
    d = r[(r["group"] == "curves") & (r["status"] == "ok") & (r["basin"] == basin)].copy()
    if d.empty:
        return pd.DataFrame()
    t = d.groupby(["meta_n_sub", "model"])["rmse"].mean().unstack()
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for m in t.columns:
        ax.plot(t.index, t[m], marker="o", label=m)
    ax.set(xscale="log", xlabel="training rows (S2 fold 0)", ylabel="RMSE", title=f"Sample efficiency, {basin}")
    ax.legend(); fig.tight_layout(); fig.savefig(fig_dir / f"learning_curves_{basin}.png", dpi=150); plt.close(fig)
    return t


def fig_transfer(r, basin, fig_dir):
    d = r[(r["group"] == "transfer") & (r["status"] == "ok") & (r["basin"] == basin)].copy()
    if d.empty:
        return pd.DataFrame()
    t = d.groupby(["model", "meta_mode", "meta_k"])[["rmse", "r2"]].mean()
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for m, g in d[d["meta_mode"] != "tgt"].groupby("model"):
        s = g.groupby("meta_k")["rmse"].mean()
        ax.plot(s.index, s.values, marker="o", label=f"{m} (other basins + k)")
    for m, g in d[d["meta_mode"] == "tgt"].groupby("model"):
        s = g.groupby("meta_k")["rmse"].mean()
        ax.plot(s.index, s.values, ls="--", marker="x", alpha=0.7, label=f"{m} (k target only)")
    ax.set(xlabel="k target-basin wells in training", ylabel="RMSE", title=f"Transfer into {basin}")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(fig_dir / f"transfer_{basin}.png", dpi=150); plt.close(fig)
    return t


def coverage(r, basin):
    d = r[(r["task"] == "T1") & (r["split"] == "S2") & (r["status"] == "ok") & (r["basin"] == basin)]
    if "cov90" not in d:
        return pd.DataFrame()
    return d.dropna(subset=["cov90"]).groupby("model")[["cov80", "cov90", "width80", "width90"]].mean()


def adaptation(r, basin):
    d = r[(r["basin"] == basin) & (r["status"] == "ok") & (r["task"] == "T1")]
    a = d[d["group"] == "adapt"]
    if a.empty:
        return pd.DataFrame()
    rung = {"tabpfn_ret_geo512": "A1-retrieval", "tabpfn_rand512": "A1-retrieval", "tabpfn_xbaug2000": "A1-xbasin",
            "tabpfn_rawfeat": "A1-features", "lgbm_default_rawfeat": "A1-features", "tabpfn_ft": "A2-finetune",
            "tabicl_ft_icl_only": "A3-lite-finetune", "tabpfn_xbft": "A4-xbasin-finetune", "stack_tabpfn+lgbm": "A5-stacking"}
    ref = {"lgbm_default_rawfeat": "lgbm_default", "tabicl_ft_icl_only": "tabicl"}
    rows = []
    for m, g in a.groupby("model"):
        base = d[(d["model"] == ref.get(m, "tabpfn")) & (d["group"] != "adapt")]
        if m == "tabpfn_xbft":
            base = d[(d["model"] == "tabpfn") & (d["group"] == "transfer")]
        merged = g.merge(base[["split", "fold", "rmse"]], on=["split", "fold"], suffixes=("", "_A0"))
        if merged.empty:
            continue
        rows.append(dict(rung=rung.get(m, "?"), model=m, rmse=merged["rmse"].mean(), rmse_A0=merged["rmse_A0"].mean(),
                         delta=(merged["rmse"] - merged["rmse_A0"]).mean(), folds=len(merged), fit_s=g["fit_s"].median()))
    return pd.DataFrame(rows).set_index(["rung", "model"]).sort_index() if rows else pd.DataFrame()


def fig_importance(basin, res, fig_dir):
    p = res / "tables" / f"importance_{basin}.csv"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p)
    t = d.groupby(["model", "kind", "feature"])["importance"].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (key, title) in zip(axes, [(("lgbm", "mean_abs_shap"), "LightGBM mean |SHAP|"),
                                       (("tabpfn", "permutation_rmse"), "TabPFN permutation (RMSE increase)")]):
        s = t[(t["model"] == key[0]) & (t["kind"] == key[1])].nlargest(12, "importance").iloc[::-1]
        ax.barh(s["feature"], s["importance"], color="#4C72B0"); ax.set_title(title, fontsize=10)
    fig.suptitle(f"Feature importance on spatial-block folds, {basin}")
    fig.tight_layout(); fig.savefig(fig_dir / f"importance_{basin}.png", dpi=150); plt.close(fig)
    return t.sort_values("importance", ascending=False).head(15).set_index(["model", "kind", "feature"])


def main():
    res = results_dir()
    fig_dir, tab = res / "figures", res / "tables"
    r = collect_runs(res)
    if r.empty:
        print("no runs yet"); return
    bad = r[r["status"] != "ok"][["basin", "group", "run_id", "status", "error"]]
    bad.to_csv(tab / "failed_or_skipped_runs.csv", index=False)
    out = ["# Results summary (generated by scripts/make_report.py)\n",
           f"**{len(r[r.status == 'ok'])} runs ok, {len(bad)} failed or skipped** (see failed_or_skipped_runs.csv).\n"]
    for basin in sorted(r["basin"].unique()):
        rb = r[r["basin"] == basin]
        out.append(f"\n## Basin: {basin}\n")
        for task in ("T1", "T2", "T3"):
            t = main_table(rb, task)
            t.to_csv(tab / f"main_{task}_{basin}.csv")
            out += [f"### {task} (mean over folds/seeds)\n", md(t), ""]
            if task == "T1" and len(t):
                fig_bars(t, basin, fig_dir)
        pt = pooled_t2(res, basin, r)
        if len(pt):
            pt.to_csv(tab / f"pooled_T2_{basin}.csv")
            out += ["### T2 pooled out-of-fold AUCs\n", md(pt), ""]
        pt1 = stats.paired_table(rb[(rb["task"] == "T1") & rb["group"].isin(["baselines", "tfm"])])
        if len(pt1) and set(GBMS) & set(pt1.columns):
            ref = min([g for g in GBMS if g in pt1.columns], key=lambda g: pt1[g].mean())
            w = stats.wilcoxon_vs(pt1, ref)
            w["p_holm"] = stats.holm(w["p_value"]).values
            ranks = stats.avg_ranks(pt1)
            cd = stats.nemenyi_cd(pt1.shape[1], pt1.shape[0])
            w.to_csv(tab / f"wilcoxon_T1_{basin}.csv", index=False)
            ranks.to_frame("rank").to_csv(tab / f"ranks_T1_{basin}.csv")
            out += [f"### Statistics: Wilcoxon vs best GBM ({ref}), paired over {pt1.shape[0]} split-folds\n",
                    w.to_markdown(index=False, floatfmt=".4f"), "",
                    f"Average ranks (Nemenyi CD = {cd:.2f})\n", ranks.to_frame("rank").to_markdown(floatfmt=".2f"), ""]
        for name, t in [("adaptation_ladder", adaptation(r, basin)), ("transfer", fig_transfer(r, basin, fig_dir)),
                        ("learning_curves", fig_curves(r, basin, fig_dir)), ("coverage_T1_S2", coverage(r, basin)),
                        ("importance_top", fig_importance(basin, res, fig_dir))]:
            if len(t):
                t.to_csv(tab / f"{name}_{basin}.csv")
                out += [f"### {name.replace('_', ' ')}\n", md(t, ".4f"), ""]
        cost = rb[rb.status == "ok"].groupby("model")[["fit_s", "predict_s", "peak_vram_mb", "n_context"]].median()
        cost.to_csv(tab / f"cost_{basin}.csv")
        out += ["### Cost (median per run)\n", md(cost.sort_values("fit_s"), ".2f"), ""]
    (tab / "results_summary.md").write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {tab / 'results_summary.md'}")


if __name__ == "__main__":
    main()
