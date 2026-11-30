"""Feature importance: LightGBM TreeSHAP (mean |SHAP|) and permutation importance (RMSE increase) for LightGBM and
TabPFN, computed on the spatial-block (S2) test folds."""
from __future__ import annotations

import numpy as np
import pandas as pd

from geotabfm import splits
from geotabfm.config import load_config, profile, results_dir
from geotabfm.data.features import get_task
from geotabfm.models.base import Ctx
from geotabfm.models.tfm import make_tabpfn


def _perm(predict, X, y, rng, repeats=3):
    base = np.sqrt(np.mean((predict(X) - y) ** 2))
    imp = {}
    for c in X.columns:
        scores = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].values)
            scores.append(np.sqrt(np.mean((predict(Xp) - y) ** 2)) - base)
        imp[c] = (float(np.mean(scores)), float(np.std(scores)))
    return imp


def run_importance(basin, profile_name, all_df):
    import lightgbm as lgb
    prof = profile(profile_name)
    task = get_task("T1")
    df = all_df[all_df["basin"] == basin].reset_index(drop=True)
    folds, _ = splits.s2_spatial(df, prof["n_folds"])
    rng = np.random.default_rng(0)
    rows = []
    for k, f in enumerate(folds):
        Xtr, ytr, _ = task.xy(f.train)
        Xte, yte, _ = task.xy(f.test)
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, verbose=-1, random_state=0).fit(Xtr, ytr)
        shap = m.predict(Xte, pred_contrib=True)[:, :-1]
        for c, v in zip(Xte.columns, np.abs(shap).mean(0)):
            rows.append(dict(model="lgbm", fold=k, feature=c, kind="mean_abs_shap", importance=float(v), std=0.0))
        for c, (v, s) in _perm(m.predict, Xte, yte, rng).items():
            rows.append(dict(model="lgbm", fold=k, feature=c, kind="permutation_rmse", importance=v, std=s))
        print(f"  [interpret] lgbm fold {k} done", flush=True)
        if k >= 2:  # TabPFN permutation importance is expensive on CPU: two folds are enough
            continue
        tp, _ = make_tabpfn("regression", Ctx(profile=prof), versions=("v2",))
        tp.fit(Xtr, ytr)
        for c, (v, s) in _perm(tp.predict, Xte, yte, rng, repeats=1).items():
            rows.append(dict(model="tabpfn", fold=k, feature=c, kind="permutation_rmse", importance=v, std=s))
        print(f"  [interpret] tabpfn fold {k} done", flush=True)
    out = pd.DataFrame(rows)
    p = results_dir() / "tables" / f"importance_{basin}.csv"
    out.to_csv(p, index=False)
    print(f"  wrote {p}")
    return out
