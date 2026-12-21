"""Forecast evaluation metrics and the Diebold-Mariano test."""
from __future__ import annotations

import numpy as np
from scipy import stats

BPS = 1e4


def ece(p, y, n_bins=10):
    """Expected calibration error (equal-width bins), in %."""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return 100 * tot


def regression_metrics(dist, y, S0, p_up) -> dict:
    """Distributional + directional metrics for one horizon (log-return targets)."""
    ok = np.isfinite(y)
    if ok.sum() < 30:
        return {}
    d = dist.take(ok)
    y, S0, p = y[ok], S0[ok], np.clip(p_up[ok], 1e-6, 1 - 1e-6)
    point = d.mean()
    err_usd = S0 * (np.exp(point) - np.exp(y))
    q = {a: d.ppf(np.full(len(y), a)) for a in (0.025, 0.05, 0.95, 0.975)}
    nz = y != 0
    up = (y[nz] > 0).astype(float)
    pn = p[nz]
    return {
        "n": int(ok.sum()),
        "MAE_usd": float(np.mean(np.abs(err_usd))),
        "RMSE_usd": float(np.sqrt(np.mean(err_usd ** 2))),
        "DirAcc_pct": float(100 * np.mean((pn >= 0.5) == (up == 1))),
        "UpRate_pct": float(100 * up.mean()),
        "PIC90_pct": float(100 * np.mean((y >= q[0.05]) & (y <= q[0.95]))),
        "PIC95_pct": float(100 * np.mean((y >= q[0.025]) & (y <= q[0.975]))),
        "Width90_usd": float(np.mean(S0 * (np.exp(q[0.95]) - np.exp(q[0.05])))),
        "Width95_usd": float(np.mean(S0 * (np.exp(q[0.975]) - np.exp(q[0.025])))),
        "Brier_dir": float(np.mean((pn - up) ** 2)),
        "LogLoss_dir": float(-np.mean(up * np.log(pn) + (1 - up) * np.log(1 - pn))),
        "ECE_dir_pct": float(ece(pn, up)),
        "NLL_bps": float(-np.mean(d.logpdf(y) - np.log(BPS))),
        "CRPS_bps": float(BPS * np.mean(d.crps(y))),
    }


def barrier_metrics(P, b) -> dict:
    ok = b >= 0
    if ok.sum() < 30 or P is None:
        return {}
    P = np.clip(P[ok], 1e-6, 1.0)
    P = P / P.sum(1, keepdims=True)
    b = b[ok]
    onehot = np.eye(3)[b]
    conf = P.max(1)
    correct = (P.argmax(1) == b).astype(float)
    return {
        "Brier_bar": float(np.mean(np.sum((P - onehot) ** 2, 1))),
        "LogLoss_bar": float(-np.mean(np.log(P[np.arange(len(b)), b]))),
        "ECE_bar_pct": float(ece(conf, correct)),
        "Acc_bar_pct": float(100 * correct.mean()),
    }


def dm_test(loss_a, loss_b, horizon_bars: int) -> tuple[float, float]:
    """Diebold-Mariano with Newey-West (Bartlett) HAC variance and the
    Harvey-Leybourne-Newbold small-sample correction.
    Returns (stat, two-sided p). stat < 0 means model A has the lower loss."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 50:
        return np.nan, np.nan
    h = max(int(horizon_bars), 1)
    lag = max(h - 1, int(np.ceil(T ** (1 / 3))))
    dc = d - d.mean()
    var = np.dot(dc, dc) / T
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / T
    if var <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(var / T)
    hln = np.sqrt(max((T + 1 - 2 * h + h * (h - 1) / T) / T, 1e-12))
    stat *= hln
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return float(stat), float(p)
