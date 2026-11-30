"""Classical baselines: mean, ridge, IDW, geographic kNN, random forest, LightGBM, XGBoost, CatBoost."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geotabfm import spatial
from geotabfm.models.base import Ctx, qkey, register


def _const_proba(ytr, n):
    return dict(proba=np.full(n, float(np.mean(ytr))), info={})


@register("mean")
def mean_model(kind, Xtr, ytr, Xte, ctx: Ctx):
    if kind == "classification":
        return _const_proba(ytr, len(Xte))
    return dict(pred=np.full(len(Xte), float(np.mean(ytr))), info={})


@register("ridge")
def ridge(kind, Xtr, ytr, Xte, ctx: Ctx):
    if kind == "classification":
        if len(np.unique(ytr)) < 2:
            return _const_proba(ytr, len(Xte))
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(Xtr, ytr)
        return dict(proba=m.predict_proba(Xte)[:, 1], info={})
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    m.fit(Xtr, ytr)
    return dict(pred=m.predict(Xte), info={})


def _geo_neighbours(ctx: Ctx, k):
    lat0, lon0 = ctx.latlon_tr[:, 0].mean(), ctx.latlon_tr[:, 1].mean()
    a = spatial.to_km(ctx.latlon_tr[:, 0], ctx.latlon_tr[:, 1], lat0, lon0)
    b = spatial.to_km(ctx.latlon_te[:, 0], ctx.latlon_te[:, 1], lat0, lon0)
    nn = NearestNeighbors(n_neighbors=min(k, len(a))).fit(a)
    return nn.kneighbors(b)


@register("idw")
def idw(kind, Xtr, ytr, Xte, ctx: Ctx, k=12, power=2.0):
    d, i = _geo_neighbours(ctx, k)
    w = 1.0 / np.maximum(d, 0.1) ** power
    val = (w * np.asarray(ytr)[i]).sum(1) / w.sum(1)
    return dict(proba=val, info={}) if kind == "classification" else dict(pred=val, info={})


@register("knn_geo")
def knn_geo(kind, Xtr, ytr, Xte, ctx: Ctx, k=10):
    _, i = _geo_neighbours(ctx, k)
    val = np.asarray(ytr)[i].mean(1)
    return dict(proba=val, info={}) if kind == "classification" else dict(pred=val, info={})


@register("rf")
def rf(kind, Xtr, ytr, Xte, ctx: Ctx):
    imp = SimpleImputer(strategy="median").fit(Xtr)
    A, B = imp.transform(Xtr), imp.transform(Xte)
    if kind == "classification":
        m = RandomForestClassifier(500, min_samples_leaf=2, n_jobs=-1, random_state=ctx.seed, class_weight="balanced_subsample")
        m.fit(A, ytr)
        return dict(proba=m.predict_proba(B)[:, 1], info={})
    m = RandomForestRegressor(500, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=ctx.seed)
    m.fit(A, ytr)
    return dict(pred=m.predict(B), info={})


# ----------------------------------------------------------------------------------------- LightGBM
def _lgb():
    import lightgbm as lgb
    return lgb


@register("lgbm_default")
def lgbm_default(kind, Xtr, ytr, Xte, ctx: Ctx):
    lgb = _lgb()
    if kind == "classification":
        m = lgb.LGBMClassifier(random_state=ctx.seed, verbose=-1).fit(Xtr, ytr)
        return dict(proba=m.predict_proba(Xte)[:, 1], info={})
    m = lgb.LGBMRegressor(random_state=ctx.seed, verbose=-1).fit(Xtr, ytr)
    return dict(pred=m.predict(Xte), info={})


def _sample_params(rng):
    return dict(
        n_estimators=int(rng.choice([200, 400, 800])),
        learning_rate=float(10 ** rng.uniform(-2.0, -0.9)),
        num_leaves=int(rng.choice([7, 15, 31, 63])),
        min_child_samples=int(rng.choice([5, 10, 20, 40])),
        subsample=float(rng.uniform(0.6, 1.0)), subsample_freq=1,
        colsample_bytree=float(rng.uniform(0.5, 1.0)),
        reg_lambda=float(10 ** rng.uniform(-3, 1)),
    )


def tune_lgbm(kind, Xtr, ytr, groups, n_trials, seed):
    """Random search with inner 3-fold CV grouped by well. Returns the best parameter set."""
    lgb = _lgb()
    rng = np.random.default_rng(seed)
    inner = list(GroupKFold(3).split(Xtr, ytr, groups))
    best, best_score = None, np.inf
    for _ in range(n_trials):
        p = _sample_params(rng)
        scores = []
        for tr, va in inner:
            if kind == "classification":
                m = lgb.LGBMClassifier(**p, random_state=seed, verbose=-1).fit(Xtr.iloc[tr], ytr[tr])
                pr = np.clip(m.predict_proba(Xtr.iloc[va])[:, 1], 1e-6, 1 - 1e-6)
                yv = ytr[va]
                scores.append(-np.mean(yv * np.log(pr) + (1 - yv) * np.log(1 - pr)))
            else:
                m = lgb.LGBMRegressor(**p, random_state=seed, verbose=-1).fit(Xtr.iloc[tr], ytr[tr])
                scores.append(np.sqrt(np.mean((m.predict(Xtr.iloc[va]) - ytr[va]) ** 2)))
        s = float(np.mean(scores))
        if s < best_score:
            best, best_score = p, s
    return best, best_score


@register("lgbm")
def lgbm_tuned(kind, Xtr, ytr, Xte, ctx: Ctx):
    lgb = _lgb()
    groups = ctx.groups_tr if ctx.groups_tr is not None else np.arange(len(ytr))
    p, score = tune_lgbm(kind, Xtr, ytr, groups, ctx.profile.get("tune_trials", 10), ctx.seed)
    info = dict(params=p, inner_cv=round(score, 4))
    if kind == "classification":
        m = lgb.LGBMClassifier(**p, random_state=ctx.seed, verbose=-1).fit(Xtr, ytr)
        return dict(proba=m.predict_proba(Xte)[:, 1], info=info)
    m = lgb.LGBMRegressor(**p, random_state=ctx.seed, verbose=-1).fit(Xtr, ytr)
    out = dict(pred=m.predict(Xte), info=info)
    for q in ctx.quantiles:
        mq = lgb.LGBMRegressor(**p, objective="quantile", alpha=q, random_state=ctx.seed, verbose=-1).fit(Xtr, ytr)
        out[qkey(q)] = mq.predict(Xte)
    return out


@register("xgb")
def xgb_model(kind, Xtr, ytr, Xte, ctx: Ctx):
    import xgboost as xgb
    common = dict(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                  random_state=ctx.seed, n_jobs=-1, tree_method="hist")
    if kind == "classification":
        m = xgb.XGBClassifier(**common, eval_metric="logloss").fit(Xtr, ytr)
        return dict(proba=m.predict_proba(Xte)[:, 1], info={})
    m = xgb.XGBRegressor(**common).fit(Xtr, ytr)
    out = dict(pred=m.predict(Xte), info={})
    mq = xgb.XGBRegressor(**common, objective="reg:quantileerror", quantile_alpha=np.array(ctx.quantiles)).fit(Xtr, ytr)
    Q = np.sort(mq.predict(Xte), axis=1)
    for j, q in enumerate(ctx.quantiles):
        out[qkey(q)] = Q[:, j]
    return out


@register("catboost")
def catboost_model(kind, Xtr, ytr, Xte, ctx: Ctx):
    from catboost import CatBoostClassifier, CatBoostRegressor
    common = dict(iterations=1000, learning_rate=0.05, depth=6, random_seed=ctx.seed, verbose=False, thread_count=-1)
    if kind == "classification":
        m = CatBoostClassifier(**common).fit(Xtr, ytr)
        return dict(proba=m.predict_proba(Xte)[:, 1], info={})
    m = CatBoostRegressor(**common).fit(Xtr, ytr)
    out = dict(pred=m.predict(Xte), info={})
    qs = ",".join(str(q) for q in ctx.quantiles)
    mq = CatBoostRegressor(**common, loss_function=f"MultiQuantile:alpha={qs}").fit(Xtr, ytr)
    Q = np.sort(np.asarray(mq.predict(Xte)), axis=1)
    for j, q in enumerate(ctx.quantiles):
        out[qkey(q)] = Q[:, j]
    return out
