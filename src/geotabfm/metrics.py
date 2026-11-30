"""Evaluation metrics for the three tasks."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, r2_score, roc_auc_score

from geotabfm.models.base import qkey


def _pinball(y, q, tau):
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def regression_metrics(y, out, quantiles, log_target=True):
    p = np.asarray(out["pred"], float)
    y = np.asarray(y, float)
    m = dict(rmse=float(np.sqrt(np.mean((p - y) ** 2))), r2=float(r2_score(y, p)))
    if log_target:
        m["mae_uS"] = float(np.mean(np.abs(np.expm1(p) - np.expm1(y))))
    else:
        m["mae"] = float(np.mean(np.abs(p - y)))
    m["spearman"] = float(spearmanr(y, p).statistic) if np.std(p) > 0 else np.nan
    if all(qkey(q) in out for q in (0.05, 0.1, 0.9, 0.95)):
        lo80, hi80 = out[qkey(0.1)], out[qkey(0.9)]
        lo90, hi90 = out[qkey(0.05)], out[qkey(0.95)]
        m.update(cov80=float(np.mean((y >= lo80) & (y <= hi80))), cov90=float(np.mean((y >= lo90) & (y <= hi90))),
                 width80=float(np.mean(hi80 - lo80)), width90=float(np.mean(hi90 - lo90)),
                 pinball=float(np.mean([_pinball(y, out[qkey(q)], q) for q in quantiles if qkey(q) in out])))
    return m


def classification_metrics(y, out, prevalence_train):
    pr = np.clip(np.asarray(out["proba"], float), 0, 1)
    y = np.asarray(y, int)
    if y.sum() < 5 or (1 - y).sum() < 5:  # too few positives in this fold: AUCs are meaningless
        return dict(roc_auc=np.nan, pr_auc=np.nan, brier=float(brier_score_loss(y, pr)), f1_prev=np.nan)
    # F1 when the top-`prevalence` fraction of wells is flagged (threshold-free comparison across models)
    thr = np.quantile(pr, 1 - prevalence_train) if 0 < prevalence_train < 1 else 0.5
    return dict(roc_auc=float(roc_auc_score(y, pr)), pr_auc=float(average_precision_score(y, pr)),
                brier=float(brier_score_loss(y, pr)), f1_prev=float(f1_score(y, (pr >= thr).astype(int), zero_division=0)))
