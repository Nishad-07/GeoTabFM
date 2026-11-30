"""Adaptation ladder on top of zero-shot TabPFN / TabICL (A0).

A1 retrieval   : geographic nearest-neighbour context (512 rows) vs a random 512-row context
A1 cross-basin : add 2000 rows from other basins to the context
A1 features    : raw features only (no engineered features)      -> handled in the runner via *_rawfeat
A2 fine-tune   : full fine-tuning of TabPFN on the training fold
A3 lite FT     : TabICL fine-tuning with column/row encoders frozen (only the ICL transformer is updated)
A4 cross-basin : TabPFN fine-tuned on the cross-basin (S4) training data
A5 stacking    : non-negative linear blend of TabPFN + LightGBM fitted on out-of-fold predictions
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors

from geotabfm import spatial
from geotabfm.models.base import Ctx, SkipModel, register
from geotabfm.models.tfm import _LICENCE_HINTS, device, tabpfn_fit_predict


def _regression_only(kind, name):
    if kind != "regression":
        raise SkipModel(f"{name} is only defined for regression (T1)")


def _ctx_predict(kind, Xtr, ytr, Xte, ctx, pick_fn, n_ctx=512, chunk=50):
    """Predict test rows in spatial chunks, each with its own context chosen by `pick_fn`."""
    n_cl = max(1, int(np.ceil(len(Xte) / chunk)))
    xy_te = spatial.to_km(ctx.latlon_te[:, 0], ctx.latlon_te[:, 1], *ctx.latlon_tr.mean(0))
    lab = KMeans(n_cl, n_init=3, random_state=0).fit_predict(xy_te) if n_cl > 1 else np.zeros(len(Xte), int)
    pred = np.zeros(len(Xte))
    t0 = time.time()
    info = {}
    for c in np.unique(lab):
        te = np.where(lab == c)[0]
        idx = pick_fn(te, n_ctx)
        o = tabpfn_fit_predict(kind, Xtr.iloc[idx], ytr[idx], Xte.iloc[te], ctx)
        pred[te] = o["pred"]
        info = o["info"]
    info.update(fit_s=0.0, n_context=n_ctx, chunks=int(n_cl), seconds=time.time() - t0)
    return dict(pred=pred, info=info)


@register("tabpfn_ret_geo512")
def tabpfn_ret_geo(kind, Xtr, ytr, Xte, ctx: Ctx):
    _regression_only(kind, "retrieval")
    lat0, lon0 = ctx.latlon_tr.mean(0)
    a = spatial.to_km(ctx.latlon_tr[:, 0], ctx.latlon_tr[:, 1], lat0, lon0)
    b = spatial.to_km(ctx.latlon_te[:, 0], ctx.latlon_te[:, 1], lat0, lon0)
    nn = NearestNeighbors().fit(a)

    def pick(te, n):
        k = min(n, len(a))
        centre = b[te].mean(0, keepdims=True)
        return nn.kneighbors(centre, n_neighbors=k)[1][0]
    return _ctx_predict(kind, Xtr, ytr, Xte, ctx, pick)


@register("tabpfn_rand512")
def tabpfn_rand(kind, Xtr, ytr, Xte, ctx: Ctx):
    _regression_only(kind, "retrieval")
    rng = np.random.default_rng(ctx.seed)
    return _ctx_predict(kind, Xtr, ytr, Xte, ctx, lambda te, n: rng.choice(len(Xtr), min(n, len(Xtr)), replace=False))


@register("tabpfn_xbaug2000")
def tabpfn_xbaug(kind, Xtr, ytr, Xte, ctx: Ctx, n_extra=2000):
    _regression_only(kind, "cross-basin augmentation")
    other = ctx.all_df[(ctx.all_df["basin"] != ctx.basin) & (ctx.all_df["basin"] != "unknown")]
    Xo, yo, _ = ctx.task.xy(other.sample(n=min(n_extra, len(other)), random_state=ctx.seed))
    X = pd.concat([Xtr, Xo], ignore_index=True)
    y = np.r_[ytr, yo]
    return tabpfn_fit_predict(kind, X, y, Xte, ctx)


def _finetuned_tabpfn(Xtr, ytr, ctx: Ctx, epochs, time_limit):
    from tabpfn.constants import ModelVersion
    from tabpfn.finetuning import FinetunedTabPFNRegressor
    last = None
    for v in ("v3.5", "v2"):
        try:
            m = FinetunedTabPFNRegressor(device=device(), epochs=epochs, time_limit=time_limit, random_state=ctx.seed,
                                         model_version=ModelVersion(v), n_estimators_final_inference=4,
                                         early_stopping=False, save_checkpoint_interval=None)
            m.fit(Xtr, ytr)
            return m, v
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if not any(h in msg.lower() for h in _LICENCE_HINTS):
                raise
            last = msg
    raise SkipModel(f"TabPFN fine-tuning: no licensed weights ({last[:120]})")


@register("tabpfn_ft")
def tabpfn_ft(kind, Xtr, ytr, Xte, ctx: Ctx):
    _regression_only(kind, "fine-tuning")
    t = time.time()
    m, v = _finetuned_tabpfn(Xtr, ytr, ctx, epochs=3, time_limit=600)
    fit_s = time.time() - t
    return dict(pred=np.asarray(m.predict(Xte)), info=dict(weights=v, fit_s=fit_s, epochs=3))


@register("tabpfn_xbft")
def tabpfn_xbft(kind, Xtr, ytr, Xte, ctx: Ctx):
    """A4: fine-tune on the transfer fold's training data (other basins, optionally + k target wells)."""
    _regression_only(kind, "cross-basin fine-tuning")
    t = time.time()
    m, v = _finetuned_tabpfn(Xtr, ytr, ctx, epochs=2, time_limit=600)
    fit_s = time.time() - t
    return dict(pred=np.asarray(m.predict(Xte)), info=dict(weights=v, fit_s=fit_s, epochs=2))


@register("tabicl_ft_icl_only")
def tabicl_ft(kind, Xtr, ytr, Xte, ctx: Ctx):
    _regression_only(kind, "TabICL fine-tuning")
    try:
        from tabicl import FinetunedTabICLRegressor
    except ImportError:
        try:
            from tabicl._finetune import FinetunedTabICLRegressor
        except ImportError as e:
            raise SkipModel(f"TabICL fine-tuning unavailable ({e})")
    t = time.time()
    m = FinetunedTabICLRegressor(epochs=3, freeze_col=True, freeze_row=True, device=device(), random_state=ctx.seed,
                                 n_estimators_inference=4, early_stopping=False, time_limit=600)
    m.fit(np.asarray(Xtr, np.float32), ytr)
    fit_s = time.time() - t
    return dict(pred=np.asarray(m.predict(np.asarray(Xte, np.float32))), info=dict(fit_s=fit_s, epochs=3))


@register("stack_tabpfn+lgbm")
def stack(kind, Xtr, ytr, Xte, ctx: Ctx):
    _regression_only(kind, "stacking")
    from geotabfm.models.baselines import lgbm_default
    t = time.time()
    oof = np.zeros((len(ytr), 2))
    for tr, va in GroupKFold(5).split(Xtr, ytr, ctx.groups_tr):
        oof[va, 0] = tabpfn_fit_predict(kind, Xtr.iloc[tr], ytr[tr], Xtr.iloc[va], ctx)["pred"]
        oof[va, 1] = lgbm_default(kind, Xtr.iloc[tr], ytr[tr], Xtr.iloc[va], ctx)["pred"]
    blend = LinearRegression(positive=True).fit(oof, ytr)
    a = tabpfn_fit_predict(kind, Xtr, ytr, Xte, ctx)
    b = lgbm_default(kind, Xtr, ytr, Xte, ctx)
    fit_s = time.time() - t
    pred = blend.predict(np.c_[a["pred"], b["pred"]])
    return dict(pred=pred, info=dict(weights=a["info"].get("weights", ""), fallback=a["info"].get("fallback", ""),
                                     blend=[round(float(w), 3) for w in blend.coef_], fit_s=fit_s))
