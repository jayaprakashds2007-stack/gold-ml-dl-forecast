"""Causal multi-timeframe feature engineering on the M15 grid.

Every row is stamped with t = close time of an M15 bar. A feature at t uses
only information available at t:
  * M15 features use bars with close_time <= t (rolling / EWM windows are
    backward-looking; EWMs use adjust=False so they are pure recursions).
  * M1 realised-volatility features use M1 bars with close_time <= t.
  * H1 / H4 / D1 features are joined with merge_asof on the higher-timeframe
    bar's close_time <= t (a still-forming higher-timeframe bar is never used).
`causality_check` re-computes features on truncated data and asserts that
past rows are unchanged, which would fail if any feature peeked ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

LN2 = np.log(2.0)


def _rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return ((100 - 100 / (1 + rs)) - 50) / 50  # scaled to [-1, 1]


def _gk(df: pd.DataFrame) -> pd.Series:
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    return (0.5 * hl ** 2 - (2 * LN2 - 1) * co ** 2).clip(lower=0)


def _atr_norm(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return np.log(tr.ewm(alpha=1 / n, adjust=False).mean() / df["close"])


def _candle(df: pd.DataFrame, p: str) -> dict:
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    return {
        f"{p}body_ratio": ((df["close"] - df["open"]) / rng).fillna(0),
        f"{p}upper_wick": ((df["high"] - df[["open", "close"]].max(axis=1)) / rng).fillna(0),
        f"{p}lower_wick": ((df[["open", "close"]].min(axis=1) - df["low"]) / rng).fillna(0),
    }


def m15_block(m15: pd.DataFrame) -> pd.DataFrame:
    c = m15["close"]
    lc = np.log(c)
    r1 = lc.diff()
    f = {"t": m15["close_time"].values, "S0": c.values}
    for k in range(4):
        f[f"r_lag{k}"] = r1.shift(k)
    for n in (4, 16, 96):
        f[f"ret_{n}"] = lc - lc.shift(n)
    emas = {n: c.ewm(span=n, adjust=False).mean() for n in (8, 21, 55, 200)}
    for n, e in emas.items():
        f[f"ema_spread_{n}"] = np.log(c / e)
    f["ema_8_21"] = np.log(emas[8] / emas[21])
    f["ema_21_200"] = np.log(emas[21] / emas[200])
    f["rsi14"] = _rsi(c)
    f.update(_candle(m15, ""))
    ltv = np.log1p(m15["tick_volume"].astype(float))
    f["log_tick_vol"] = ltv
    f["tick_vol_z96"] = (ltv - ltv.rolling(96).mean()) / ltv.rolling(96).std()
    r2 = r1 ** 2
    for n in (4, 16, 96):
        f[f"log_rv_{n}"] = 0.5 * np.log(r2.rolling(n).sum() + 1e-12)
    gk = _gk(m15)
    for n in (16, 96):
        f[f"log_gk_{n}"] = 0.5 * np.log(gk.rolling(n).mean() + 1e-12)
    f["rv_ratio_4_96"] = f["log_rv_4"] - f["log_rv_96"]
    f["rv_ratio_16_96"] = f["log_rv_16"] - f["log_rv_96"]
    f["gk_ratio_16_96"] = f["log_gk_16"] - f["log_gk_96"]
    f["skew_96"] = r1.rolling(96).skew()
    f["kurt_96"] = r1.rolling(96).kurt()
    sd_prev = r1.rolling(96).std().shift(1)
    jump = (r1.abs() > 4 * sd_prev).astype(float)
    f["jump_flag"] = jump
    f["jump_count_96"] = jump.rolling(96).sum()
    f["log_spread"] = np.log1p(m15["spread"].astype(float))
    f["log_atr14"] = _atr_norm(m15)
    t = pd.to_datetime(m15["close_time"])
    hour = t.dt.hour + t.dt.minute / 60.0
    f["sin_hour"] = np.sin(2 * np.pi * hour / 24)
    f["cos_hour"] = np.cos(2 * np.pi * hour / 24)
    dow = t.dt.dayofweek + hour / 24
    f["sin_dow"] = np.sin(2 * np.pi * dow / 7)
    f["cos_dow"] = np.cos(2 * np.pi * dow / 7)
    sess_start = m15["time"].where(m15["closure_before"] == 1).ffill()
    f["log_min_since_open"] = np.log1p((t - sess_start).dt.total_seconds().fillna(0) / 60)
    f["log_gap_before"] = np.log1p(m15["gap_before_min"].astype(float))
    return pd.DataFrame(f)


def m1_block(t: np.ndarray, m1: pd.DataFrame) -> pd.DataFrame:
    ct = m1["close_time"].values
    r = np.log(m1["close"].values)
    r = np.diff(r, prepend=r[0])
    cs = np.cumsum(r ** 2)
    out = {}
    i_t = np.searchsorted(ct, t, side="right") - 1
    for w in (15, 60):
        i_w = np.searchsorted(ct, t - np.timedelta64(w, "m"), side="right") - 1
        ok = (i_t >= 0) & (i_w >= 0)
        v = np.where(ok, cs[np.clip(i_t, 0, None)] - cs[np.clip(i_w, 0, None)], np.nan)
        out[f"log_rv_m1_{w}"] = 0.5 * np.log(np.clip(v, 0, None) + 1e-12)
        out[f"log_rv_m1_{w}"][~ok] = np.nan
    return pd.DataFrame(out)


def htf_block(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    p = f"{tf.lower()}_"
    c = df["close"]
    lc = np.log(c)
    f = {"htf_close_time": df["close_time"].values}
    f[p + "ret_1"] = lc.diff()
    f[p + "ret_3"] = lc - lc.shift(3)
    for n in (8, 21, 50):
        f[p + f"ema_spread_{n}"] = np.log(c / c.ewm(span=n, adjust=False).mean())
    f[p + "rsi14"] = _rsi(c)
    f[p + "log_atr14"] = _atr_norm(df)
    f[p + "log_gk_14"] = 0.5 * np.log(_gk(df).rolling(14).mean() + 1e-12)
    f[p + "body_ratio"] = _candle(df, p)[p + "body_ratio"]
    return pd.DataFrame(f)


def build_features(bars: dict[str, pd.DataFrame], start: pd.Timestamp | None = None) -> tuple[pd.DataFrame, list[str]]:
    m15 = bars["M15"]
    X = m15_block(m15)
    X = pd.concat([X, m1_block(X["t"].values, bars["M1"])], axis=1)
    X = X.sort_values("t").reset_index(drop=True)
    for tf in ("H1", "H4", "D1"):
        H = htf_block(bars[tf], tf).sort_values("htf_close_time")
        X = pd.merge_asof(X, H, left_on="t", right_on="htf_close_time", direction="backward",
                          allow_exact_matches=True)
        lag = (X["t"] - X["htf_close_time"]).dt.total_seconds()
        assert (lag.dropna() >= 0).all(), f"{tf} join leaked future bars"
        X = X.drop(columns="htf_close_time")
    if start is None:
        start = bars["M1"]["close_time"].iloc[0] + pd.Timedelta(days=1)
    X = X[X["t"] >= start]
    feat_cols = [c for c in X.columns if c not in ("t", "S0")]
    X = X.replace([np.inf, -np.inf], np.nan).dropna(subset=feat_cols).reset_index(drop=True)
    return X, feat_cols


def causality_check(bars: dict[str, pd.DataFrame], cut_days_back: float = 20.0) -> float:
    """Recompute features with all data after a cut removed; past rows must match."""
    full, cols = build_features(bars)
    cut = full["t"].iloc[-1] - pd.Timedelta(days=cut_days_back)
    trunc_bars = {}
    for tf, b in bars.items():
        trunc_bars[tf] = b[b["close_time"] <= cut].reset_index(drop=True)
    tr, _ = build_features(trunc_bars, start=full["t"].iloc[0])
    m = full.merge(tr, on="t", suffixes=("", "_tr"))
    m = m[m["t"] <= cut]
    max_diff = 0.0
    for c in cols:
        d = np.nanmax(np.abs(m[c].values - m[c + "_tr"].values))
        max_diff = max(max_diff, float(d))
    return max_diff
