import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geotabfm import splits  # noqa: E402
from geotabfm.data.clean import Auditor, basin_slug, clean_year  # noqa: E402
from geotabfm.metrics import classification_metrics, regression_metrics  # noqa: E402
from geotabfm.models.base import Ctx, get_model  # noqa: E402


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    lat, lon = rng.uniform(21, 24, n), rng.uniform(74, 80, n)
    return pd.DataFrame(dict(lat=lat, lon=lon, site_id=[f"{a:.2f}_{b:.2f}" for a, b in zip(lat, lon)],
                             year=rng.choice([2016, 2018, 2019, 2020, 2021, 2022, 2023], n),
                             log_ec=6 + 0.3 * lat + rng.normal(0, .3, n), basin="toy"))


def test_basin_slug():
    assert basin_slug("Mahi Basin") == "mahi"
    assert basin_slug("East flowing rivers between Mahanadi and Godavari") == "efr_mahanadi_godavari"
    assert basin_slug("Krishna Basin") == "krishna_pennar"
    assert basin_slug(None) == ""


def test_clean_swaps_and_drops():
    df = pd.DataFrame(dict(ec=["500", "abc", "-1", "700"], lat=[22.0, 22.0, 22.0, 78.0], lon=[78.0, 78.0, 78.0, 22.0],
                           **{c: [1.0] * 4 for c in ["tmin", "tmax", "rain", "dtwl_jan", "dtwl_apr", "dtwl_aug", "dtwl_nov",
                                                       "ai_given", "pet", "pop_density", "sand", "silt", "clay",
                                                       "shore_km_given", "elevation"]}))
    out = clean_year(df, 2023, Auditor())
    assert len(out) == 2
    assert out["lat"].max() < 37 and out["lon"].min() > 68


def test_splits_are_leakage_free():
    df = _toy()
    for f in splits.s1_random(df, 5, [0]):
        assert not set(f.train.site_id) & set(f.test.site_id)
    s2, _ = splits.s2_spatial(df, 5)
    assert sum(len(f.test) for f in s2) == len(df)
    s3, _ = splits.s3_temporal(df, 5)
    for f in s3:
        assert f.train.year.max() < f.test.year.min()


def test_metrics_and_baseline():
    y = np.linspace(0, 1, 50)
    m = regression_metrics(y, dict(pred=y), [0.05, 0.1, 0.5, 0.9, 0.95])
    assert m["rmse"] == 0 and m["r2"] == 1
    yc = np.r_[np.zeros(40), np.ones(10)]
    c = classification_metrics(yc, dict(proba=yc), 0.2)
    assert c["roc_auc"] == 1
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(60, 3)))
    ctx = Ctx(latlon_tr=np.random.rand(40, 2) + 20, latlon_te=np.random.rand(20, 2) + 20)
    out = get_model("idw")("regression", X[:40], np.arange(40.0), X[40:], ctx)
    assert out["pred"].shape == (20,)
