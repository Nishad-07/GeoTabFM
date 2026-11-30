"""Spatial helpers: projections, empirical variograms, dissimilarity index (area of applicability)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit
from sklearn.neighbors import NearestNeighbors

R_EARTH = 6371.0


def to_km(lat, lon, lat0=None, lon0=None):
    """Equirectangular projection around the data centroid (fine at basin scale)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    lat0 = np.nanmean(lat) if lat0 is None else lat0
    lon0 = np.nanmean(lon) if lon0 is None else lon0
    x = np.deg2rad(lon - lon0) * R_EARTH * np.cos(np.deg2rad(lat0))
    y = np.deg2rad(lat - lat0) * R_EARTH
    return np.c_[x, y]


def empirical_variogram(xy_km, z, max_km=300.0, n_bins=20, max_points=2500, seed=0):
    rng = np.random.default_rng(seed)
    ok = np.isfinite(z)
    xy_km, z = xy_km[ok], z[ok]
    if len(z) > max_points:
        sel = rng.choice(len(z), max_points, replace=False)
        xy_km, z = xy_km[sel], z[sel]
    i, j = np.triu_indices(len(z), k=1)
    d = np.linalg.norm(xy_km[i] - xy_km[j], axis=1)
    g = 0.5 * (z[i] - z[j]) ** 2
    m = d <= max_km
    d, g = d[m], g[m]
    edges = np.linspace(0, max_km, n_bins + 1)
    idx = np.digitize(d, edges) - 1
    centres, gamma, counts = [], [], []
    for b in range(n_bins):
        s = idx == b
        if s.sum() >= 30:
            centres.append(d[s].mean()); gamma.append(g[s].mean()); counts.append(int(s.sum()))
    return np.array(centres), np.array(gamma), np.array(counts)


def _exp_model(h, nugget, psill, rng):
    return nugget + psill * (1 - np.exp(-3 * h / rng))


def fit_range_km(centres, gamma, default=150.0) -> float:
    """Practical range of an exponential variogram (distance where 95% of the sill is reached)."""
    if len(centres) < 4:
        return default
    try:
        p, _ = curve_fit(_exp_model, centres, gamma, p0=[gamma[0], max(gamma.max() - gamma[0], 1e-3), centres.mean()],
                         bounds=([0, 0, 1], [np.inf, np.inf, 15000]), maxfev=10000)
        return float(p[2])
    except Exception:
        return default


def dissimilarity_index(X_train, X_test, weights=None):
    """Meyer & Pebesma (2021) DI: distance to nearest training point in (weighted) standardised feature space,
    divided by the mean pairwise distance within the training data."""
    mu, sd = np.nanmean(X_train, 0), np.nanstd(X_train, 0) + 1e-9
    w = np.ones(X_train.shape[1]) if weights is None else np.asarray(weights)
    A = np.nan_to_num((X_train - mu) / sd) * w
    B = np.nan_to_num((X_test - mu) / sd) * w
    nn = NearestNeighbors(n_neighbors=1).fit(A)
    d_test = nn.kneighbors(B)[0][:, 0]
    rng = np.random.default_rng(0)
    s = A[rng.choice(len(A), min(len(A), 1000), replace=False)]
    dm = np.linalg.norm(s[:, None, :] - s[None, :, :], axis=-1)
    mean_d = dm[np.triu_indices(len(s), 1)].mean()
    return d_test / mean_d
