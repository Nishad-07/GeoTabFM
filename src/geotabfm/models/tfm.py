"""Tabular foundation models: TabPFN, TabICL and TabFM (in-context learners, no gradient updates)."""
from __future__ import annotations

import os
import time

import numpy as np

from geotabfm.models.base import Ctx, SkipModel, qkey, register

_LICENCE_HINTS = ("licen", "license", "token", "gated", "401", "403")


def device() -> str:
    if os.environ.get("GEOTABFM_DEVICE"):
        return os.environ["GEOTABFM_DEVICE"]
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _n_est(ctx: Ctx, default=4):
    return int(ctx.profile.get("tfm_estimators", default))


# ------------------------------------------------------------------------------------------- TabPFN
def make_tabpfn(kind, ctx: Ctx, versions=("v3.5", "v2"), **kw):
    """Instantiate TabPFN, trying newer weights first and falling back (logged) when the licence is missing."""
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion
    cls = TabPFNClassifier if kind == "classification" else TabPFNRegressor
    mv = {v.value: v for v in ModelVersion}
    reasons = []
    for v in versions:
        try:
            m = cls.create_default_for_version(mv[v], n_estimators=_n_est(ctx), device=device(),
                                               random_state=ctx.seed, ignore_pretraining_limits=True, **kw)
            return m, dict(weights=f"{v} default", fallback="; ".join(reasons), model_version=v)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if not any(h in msg.lower() for h in _LICENCE_HINTS):
                raise
            reasons.append(f"{v} licence/token rejected")
    raise SkipModel("TabPFN: no usable weights (" + "; ".join(reasons) + ")")


def _probe_fit(m, Xtr, ytr):
    """Weights are downloaded lazily at fit time; turn licence errors there into a version fallback too."""
    t = time.time()
    m.fit(Xtr, ytr)
    return time.time() - t


_REJECTED: set[str] = set()   # versions whose licence was rejected in this process (avoid re-asking every run)


def tabpfn_fit_predict(kind, Xtr, ytr, Xte, ctx: Ctx, versions=("v3.5", "v2")):
    last = None
    first = versions[0]
    versions = tuple(v for v in versions if v not in _REJECTED) or versions[-1:]
    if first in _REJECTED and len(versions) == 1 and versions[0] == first:
        raise SkipModel(f"TabPFN {first}: licence/token not accepted")
    for i in range(len(versions)):
        m, info = make_tabpfn(kind, ctx, versions[i:])
        try:
            fit_s = _probe_fit(m, Xtr, ytr)
            break
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if not any(h in msg.lower() for h in _LICENCE_HINTS):
                raise
            _REJECTED.add(versions[i])
            last = msg
            continue
    else:
        raise SkipModel(f"TabPFN: licence/token not accepted ({last[:120] if last else ''})")
    if versions[i] != first:
        info["fallback"] = f"{first} licence/token rejected -> {versions[i]}"
        info["weights"] = f"{versions[i]} default"
    info.update(device=device(), fit_s=fit_s, n_context=len(ytr))
    if kind == "classification":
        if len(np.unique(ytr)) < 2:
            return dict(proba=np.full(len(Xte), float(np.mean(ytr))), info=info)
        return dict(proba=m.predict_proba(Xte)[:, 1], info=info)
    o = m.predict(Xte, output_type="main", quantiles=list(ctx.quantiles))  # one forward pass: mean + quantiles
    out = dict(pred=np.asarray(o["mean"]), info=info)
    for q, arr in zip(ctx.quantiles, o["quantiles"]):
        out[qkey(q)] = np.asarray(arr)
    return out


@register("tabpfn")
def tabpfn(kind, Xtr, ytr, Xte, ctx: Ctx):
    return tabpfn_fit_predict(kind, Xtr, ytr, Xte, ctx)


@register("tabpfn_ood")
def tabpfn_ood(kind, Xtr, ytr, Xte, ctx: Ctx):
    """TabPFN v3 only (no fallback): the version advertised for distribution shift."""
    try:
        return tabpfn_fit_predict(kind, Xtr, ytr, Xte, ctx, versions=("v3",))
    except SkipModel as e:
        raise SkipModel(f"TabPFN v3: licence/token not accepted ({e})")


# ------------------------------------------------------------------------------------------- TabICL
@register("tabicl")
def tabicl(kind, Xtr, ytr, Xte, ctx: Ctx):
    from tabicl import TabICLClassifier, TabICLRegressor
    cls = TabICLClassifier if kind == "classification" else TabICLRegressor
    m = cls(n_estimators=_n_est(ctx), device=device(), random_state=ctx.seed)
    t = time.time()
    if kind == "classification" and len(np.unique(ytr)) < 2:
        return dict(proba=np.full(len(Xte), float(np.mean(ytr))), info={})
    m.fit(np.asarray(Xtr, np.float32), ytr)
    info = dict(weights=getattr(m, "checkpoint_version", ""), device=device(), fit_s=time.time() - t, n_context=len(ytr))
    A = np.asarray(Xte, np.float32)
    if kind == "classification":
        return dict(proba=m.predict_proba(A)[:, 1], info=info)
    o = m.predict(A, output_type=["mean", "quantiles"], alphas=list(ctx.quantiles))
    out = dict(pred=np.asarray(o["mean"]), info=info)
    for j, q in enumerate(ctx.quantiles):
        out[qkey(q)] = np.asarray(o["quantiles"])[:, j]
    return out


# -------------------------------------------------------------------------------------------- TabFM
_TABFM_CACHE = {}


def _tabfm_model(kind):
    if device() != "cuda":
        raise SkipModel("TabFM needs a CUDA GPU (6.6 GB bf16 checkpoint); run it on Colab")
    try:
        from tabfm import tabfm_v1_0_0_pytorch as tf
    except ImportError as e:
        raise SkipModel(f"tabfm not installed ({e})")
    key = "classification" if kind == "classification" else "regression"
    if key not in _TABFM_CACHE:
        _TABFM_CACHE[key] = tf.load(model_type=key, device="cuda")
    return _TABFM_CACHE[key]


def _tabfm(kind, Xtr, ytr, Xte, ctx: Ctx, ensemble=False):
    model = _tabfm_model(kind)   # raises SkipModel first when there is no GPU / package
    import tabfm
    kw = dict(n_estimators=32 if ensemble else 8, random_state=ctx.seed)
    if ensemble:
        kw.update(n_feature_crosses="auto", enable_nnls=True)
    cls = tabfm.TabFMClassifier if kind == "classification" else tabfm.TabFMRegressor
    m = cls(model, **kw)
    t = time.time()
    m.fit(np.asarray(Xtr, np.float32), ytr)
    info = dict(weights=f"{getattr(tabfm, '__version__', '?')} {'ensemble' if ensemble else 'default'}",
                device="cuda", fit_s=time.time() - t, n_context=len(ytr))
    A = np.asarray(Xte, np.float32)
    if kind == "classification":
        return dict(proba=m.predict_proba(A)[:, 1], info=info)
    return dict(pred=m.predict(A), info=info)


@register("tabfm")
def tabfm_default(kind, Xtr, ytr, Xte, ctx: Ctx):
    return _tabfm(kind, Xtr, ytr, Xte, ctx)


@register("tabfm_ens")
def tabfm_ens(kind, Xtr, ytr, Xte, ctx: Ctx):
    return _tabfm(kind, Xtr, ytr, Xte, ctx, ensemble=True)
