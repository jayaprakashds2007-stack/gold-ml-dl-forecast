"""Targets: future log-returns and M1-resolved first-passage barrier outcomes.

Entry: the close S0 of the M15 bar that closes at t (a bid price).
Horizon end: the last M1 close at or before t + h on the *trading clock*
(market closures longer than MARKET_CLOSURE_MIN are skipped, so a horizon
started late on Friday continues after the re-open; the ~1h daily break
counts as elapsed time).

Barriers (long position, spread-aware): entry at ask = S0 + spread.
  take-profit  touched when bid high >= S0 + TP + spread   -> class UP_FIRST
  stop-loss    touched when bid low  <= S0 - SL + spread   -> class DOWN_FIRST
  neither touched before the horizon end                   -> class NEITHER
Every M1 bar after entry up to the horizon end is checked (intrabar via
high/low). If one M1 bar touches both barriers the order inside that minute is
unknown; it is resolved conservatively as DOWN_FIRST and counted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def trading_clock(m1: pd.DataFrame) -> np.ndarray:
    """Minutes since the first M1 close with market closures removed."""
    ct = m1["close_time"].values.astype("datetime64[s]").astype(np.int64) / 60.0
    gap = m1["gap_before_min"].values.astype(float)
    skip = np.cumsum(np.where(gap > C.MARKET_CLOSURE_MIN, gap, 0.0))
    return ct - ct[0] - skip


def build_targets(t: np.ndarray, S0: np.ndarray, m1: pd.DataFrame) -> dict:
    ct = m1["close_time"].values
    close = m1["close"].values
    high = m1["high"].values
    low = m1["low"].values
    eff = trading_clock(m1)
    n_m1 = len(m1)

    i0 = np.searchsorted(ct, t, side="right") - 1
    valid0 = i0 >= 0
    i0c = np.clip(i0, 0, n_m1 - 1)
    eff_t = eff[i0c] + (t - ct[i0c]).astype("timedelta64[s]").astype(np.int64) / 60.0
    s0_mismatch = float(np.mean(np.abs(close[i0c] - S0) > 0.05))

    H = len(C.HORIZONS_MIN)
    Y = np.full((len(t), H), np.nan)
    J = np.full((len(t), H), -1, dtype=np.int64)
    for k, h in enumerate(C.HORIZONS_MIN):
        tgt = eff_t + h
        j = np.searchsorted(eff, tgt, side="right") - 1
        ok = valid0 & (eff[-1] >= tgt)
        Y[ok, k] = np.log(close[j[ok]] / S0[ok])
        J[ok, k] = j[ok]

    # ---------------- first passage times (in M1 bars after entry)
    U = S0 + C.TP_USD + C.SPREAD_USD
    L = S0 - C.SL_USD + C.SPREAD_USD
    jmax = J.max(axis=1)
    span = np.where(jmax >= 0, jmax - i0c, 0)
    D = int(span.max())
    INF = np.iinfo(np.int64).max
    first_up = np.full(len(t), INF, dtype=np.int64)
    first_dn = np.full(len(t), INF, dtype=np.int64)
    for d in range(1, D + 1):
        act = span >= d
        if not act.any():
            break
        k = np.clip(i0c + d, 0, n_m1 - 1)
        nu = act & (first_up == INF) & (high[k] >= U)
        nd = act & (first_dn == INF) & (low[k] <= L)
        first_up[nu] = d
        first_dn[nd] = d

    B = np.full((len(t), H), -1, dtype=np.int64)
    ambiguous = np.zeros(H, dtype=np.int64)
    for k in range(H):
        ok = J[:, k] >= 0
        end = J[:, k] - i0c
        up = first_up <= end
        dn = first_dn <= end
        cls = np.full(len(t), C.CLS_NEITHER, dtype=np.int64)
        cls[up & ~dn] = C.CLS_UP
        cls[dn & ~up] = C.CLS_DOWN
        both = up & dn
        cls[both & (first_up < first_dn)] = C.CLS_UP
        cls[both & (first_up >= first_dn)] = C.CLS_DOWN
        ambiguous[k] = int((both & (first_up == first_dn) & ok).sum())
        cls[~ok] = -1
        B[:, k] = cls
    return {"Y": Y, "B": B, "s0_mismatch_frac": s0_mismatch, "ambiguous_same_minute": ambiguous.tolist()}
