"""Discrepancy-Guided Residual Quantiles for fixed-lead forecasts."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from scipy.sparse import csr_matrix

ALPHAS = np.array([0.10, 0.20, 0.05])


def rmed(x, win):
    """Causal rolling median (vectorised)."""
    return pd.Series(x).rolling(win, min_periods=max(3, win // 10)).median().to_numpy()


def rmean(x, win):
    return pd.Series(x).rolling(win, min_periods=max(3, win // 10)).mean().to_numpy()


def rstd(x, win):
    return pd.Series(x).rolling(win, min_periods=max(5, win // 10)).std().to_numpy()


def robust_scale(x, win=96):
    s = 1.4826 * rmed(np.abs(x), win)
    return np.where(np.isfinite(s) & (s > 0), s, np.nan)


def build_features(
    D,
    train,
):
    """Per-origin features on the target axis.

    Row index i corresponds to origin s = T[i]; the predicted target is T[i] + h.
    Only y up to s and r up to s are used.
    """
    y, r, T, P, h = D["y"], D["r"], D["T"], D["period"], D["h"]
    n = len(y)
    dy = np.r_[np.nan, np.diff(y)]
    sc = robust_scale(dy)  # robust one-step scale of y
    rsc = robust_scale(r, 96)  # robust scale of realised residuals
    # scale used for normalisation must itself be causal: both are rolling
    base = np.nanmedian(sc[train]) if np.isfinite(sc[train]).any() else 1.0
    rbase = np.nanmedian(rsc[train]) if np.isfinite(rsc[train]).any() else 1.0

    # f[i] is the issued forecast for target T[i] + h  ->  D["f"][i + h]
    f = np.full(n, np.nan)
    f[: n - h] = D["f"][h:]

    def lag(a, k):
        out = np.full(len(a), np.nan)
        if 0 < k < len(a):
            out[k:] = a[:-k]
        return out

    pers = y.copy()
    seas = np.full(n, np.nan)
    if P is not None and P > 1 and P < n // 4:
        # seasonal naive with the last observed one-step increment
        seas = lag(y, P - h) + (y - lag(y, P))
        if P - h <= 0:
            seas = np.full(n, np.nan)
    slope = rmed(dy, 11)
    trend = y + slope
    damp = y + 0.5 * (y - lag(y, 3))

    cols = []

    def add(v):
        cols.append(np.where(np.isfinite(v), v, 0.0))

    ref_map = dict(pers=pers, seas=seas, trend=trend, damp=damp)
    add(np.log(np.maximum(rsc, 1e-9) / rbase))
    add((f - y) / np.maximum(rsc, 1e-9))
    add(r / np.maximum(rsc, 1e-9))
    ewm = rmean(np.abs(r), 24)
    add(ewm / np.maximum(rsc, 1e-9))
    add(rmean(r, 24) / np.maximum(rsc, 1e-9))
    add(rstd(dy, 24) / np.maximum(sc, 1e-9))
    add(np.log(np.maximum(sc, 1e-9) / base))
    if P is not None and P > 1:
        add(np.sin(2 * np.pi * (T % P) / P))
        add(np.cos(2 * np.pi * (T % P) / P))
    add(y / max(np.nanmean(np.abs(y[train])), 1e-9))
    add(np.full(n, 0.0) + (T - T[0]) / max(1, T[train[-1]] - T[0]))

    X = np.column_stack(cols)
    return X, dict(sc=sc, rsc=rsc, f=f, refs=ref_map)


def design(D, tr):
    X, aux = build_features(D, tr)
    y = D["y"]
    h = D["h"]
    p = D["period"]
    r = D["r"]
    f = aux["f"]
    s = aux["rsc"]
    floor = max(1e-10, 0.05 * np.nanmedian(abs(r[tr])))
    b = np.maximum(np.nan_to_num(s, nan=np.nanmedian(abs(r[tr]))), floor)

    def lag(x, k):
        v = np.full(len(y), np.nan)
        v[k:] = x[:-k]
        return v

    period = p * (h // p + 1)
    hist = np.stack([lag(y, j * period - h) - lag(y, j * period) for j in range(1, 8)])
    seasonal = y + np.median(hist, 0)
    state = np.delete(X, 1, axis=1)
    # two supplementary forecasts and matured innovations
    smooth = pd.Series(y).ewm(halflife=4).mean().values
    refs = np.column_stack([*aux["refs"].values(), seasonal, smooth])
    U = np.nan_to_num((refs - f[:, None]) / b[:, None])
    C = np.c_[
        state,
        np.nan_to_num(
            np.c_[
                lag(r, 1),
                lag(r, 2),
                lag(r, h),
                lag(r, period - h),
                rmean(abs(r), 6),
                y - lag(y, h),
            ]
            / b[:, None]
        ),
    ]
    # no issued forecast in C
    return b, U, C


class ResidualForest:
    """Estimate an empirical residual CDF with equal mass per tree."""

    def __init__(self, leaf=36, count=48, frac=0.72):
        self.forest = ExtraTreesRegressor(
            n_estimators=count,
            min_samples_leaf=leaf,
            max_features=frac,
            random_state=811,
            n_jobs=1,
        )

    def fit(self, X, y):
        self.y = np.sort(y)
        ix = np.argsort(y)
        z = y / (np.std(y) + 1.0e-12)
        self.forest.fit(X, np.c_[z, abs(z)])
        self.leaves = self.forest.apply(X[ix])
        return self

    def predict(self, X, taus):
        out = []
        m = self.forest.apply(X)
        for j in range(0, len(X), 96):
            # Columns follow sorted residuals. Normalize each leaf before pooling.
            S = 0
            for k, tree in enumerate(self.forest.estimators_):
                l = self.leaves[:, k]
                n = tree.tree_.node_count
                B = csr_matrix(
                    (1 / np.bincount(l)[l], (l, np.arange(len(l)))), shape=(n, len(l))
                )
                S = S + B[m[j : j + 96, k]]
            p = S.toarray().cumsum(1)
            out.append(
                np.stack([self.y[(p >= t * p[:, -1:]).argmax(1)] for t in taus], axis=1)
            )
        return np.vstack(out)


def extended(D, tr):
    b, U, C = design(D, tr)
    r = D["r"]
    y = D["y"]
    P = D["period"]
    h = D["h"]
    P *= h // P + 1

    def lag(x, k):
        v = np.full(len(x), np.nan)
        v[k:] = x[:-k]
        return v

    # horizon-specific historic increment at same phase and preceding innovations
    H = np.column_stack([lag(y, P * j - h) - lag(y, P * j) for j in range(1, 8)])
    V = np.column_stack(
        [
            H.mean(1),
            np.std(H, 1),
            lag(y, P - h) - y,
            lag(y, P - h) - lag(y, 2 * P - h),
            y - lag(y, 1),
            y - lag(y, 2),
            y - lag(y, 4),
            rmean(r, 5),
            rstd(r, 12),
            rmean(abs(r), 96),
        ]
    )
    unit = np.nanmedian(abs(r[tr])) * 1.4826 + 1e-10

    G = np.nan_to_num(np.c_[C, V / unit, r / unit])
    raw = U * b[:, None] / unit
    raw[:, 4] = raw[:, 0] + np.nan_to_num(H.mean(1)) / unit
    return np.c_[G, raw, abs(raw), raw[:, 1:] - raw[:, :1]], unit


def calibrate(Q, y, I, h, a, n):
    """Use only scores whose targets have arrived by the current origin."""
    L, U = Q.T
    s = np.maximum(L - y, y - U)
    ends = np.searchsorted(I, I[-n:] - h, side="right")
    if ends.min() < 30:
        raise ValueError("Need at least 30 mature scores at the first test origin")
    q = np.empty(n)
    v = ends >= 400
    q[v] = np.quantile(
        np.lib.stride_tricks.sliding_window_view(s, 400)[ends[v] - 400], 1 - a, axis=1
    )
    if (~v).any():
        q[~v] = [np.quantile(s[:e], 1 - a) for e in ends[~v]]
    t = Q[-n:]
    m = t.mean(1)
    return m[:, None] + np.maximum(0, np.ptp(t, axis=1) / 2 + q)[:, None] * [-1, 1]


def predict(T, y, f, train, cal, test, h, period):
    """Return raw residual quantiles (cal + test) and calibrated residual bounds (test).
    Axes are origin, coverage (90%, 80%, 95%), endpoint (lower, upper).
    """
    h, period = int(h), int(period)
    y, f = np.asarray(y, float), np.asarray(f, float)
    if (
        h < 1
        or period < 2
        or y.ndim != 1
        or y.shape != f.shape
        or T.shape != y.shape
        or not np.all(np.diff(T) == 1)
    ):
        raise ValueError(
            "Expected aligned series on a consecutive grid, h >= 1 and period >= 2"
        )
    for indices in (train, cal, test):
        if (
            indices.ndim != 1
            or not len(indices)
            or indices.dtype.kind != "i"
            or np.any(np.diff(indices) <= 0)
        ):
            raise ValueError(
                "Provide increasing signed integer origin indices for each split"
            )
    if (
        train[0] < 0
        or train[-1] + h > cal[0]
        or cal[-1] >= test[0]
        or test[-1] + h >= len(y)
    ):
        raise ValueError("Invalid split order, training feedback or target range")
    r = y - f
    idx = np.r_[cal, test]
    origins = np.r_[train, idx]
    if not np.isfinite(r[origins + h]).all() or not np.isfinite(r[origins]).all():
        raise ValueError("Missing origin or target residual at a selected row")
    features, unit = extended(dict(y=y, f=f, T=T, r=r, h=h, period=period), train)
    model = ResidualForest().fit(features[train], r[train + h] / unit)
    levels = np.stack([ALPHAS / 2, 1 - ALPHAS / 2], 1).ravel()
    raw = model.predict(features[idx], levels).reshape(len(idx), 3, 2) * unit
    bounds = np.stack(
        [
            calibrate(raw[:, j], r[idx + h], idx, h, a, len(test))
            for j, a in enumerate(ALPHAS)
        ],
        1,
    )
    return raw, bounds
