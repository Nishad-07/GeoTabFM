"""Paired statistics across split-folds: Wilcoxon signed-rank vs the best GBM, average ranks, Nemenyi CD."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import studentized_range, wilcoxon


def paired_table(runs: pd.DataFrame, metric="rmse") -> pd.DataFrame:
    """rows = split/fold blocks, columns = models (only blocks where every model ran)."""
    d = runs[runs["status"] == "ok"].copy()
    d["block"] = d["split"] + "/" + d["fold"].astype(str)
    t = d.pivot_table(index="block", columns="model", values=metric, aggfunc="mean")
    return t.dropna(axis=0, how="any")


def wilcoxon_vs(t: pd.DataFrame, ref: str, lower_is_better=True) -> pd.DataFrame:
    rows = []
    for m in t.columns:
        if m == ref:
            continue
        diff = (t[m] - t[ref]).values
        p = np.nan
        if len(diff) >= 6 and np.any(diff != 0):
            p = float(wilcoxon(t[m], t[ref], zero_method="wilcox").pvalue)
        wins = int(np.sum(diff < 0)) if lower_is_better else int(np.sum(diff > 0))
        rows.append(dict(model=m, vs=ref, n=len(diff), wins=wins, p_value=p, median_diff=round(float(np.median(diff)), 4)))
    return pd.DataFrame(rows).sort_values("median_diff")


def holm(p: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values."""
    p = p.astype(float)
    ok = p.notna()
    vals = p[ok].sort_values()
    m = len(vals)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(vals.values)])
    out = pd.Series(np.nan, index=p.index)
    out[vals.index] = np.minimum(adj, 1.0)
    return out


def avg_ranks(t: pd.DataFrame, lower_is_better=True) -> pd.Series:
    r = t.rank(axis=1, ascending=lower_is_better)
    return r.mean().sort_values()


def nemenyi_cd(k: int, n: int, alpha=0.05) -> float:
    q = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))
