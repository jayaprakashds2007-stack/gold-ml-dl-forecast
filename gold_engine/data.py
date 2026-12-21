"""Data acquisition and cleaning.

* Pulls XAUUSD bars for M1, M15, H1, H4, D1 from the MavenTrade MetaTrader 5
  terminal (falls back to local CSV exports if the terminal is unavailable).
* Converts broker server time to true UTC. The server offset is *inferred from
  the data*: the gold daily maintenance break starts at 17:00 New York time,
  so the hour at which the break appears in server time reveals the offset for
  each day (this broker moved from UTC+1 to UTC+0 during 2025).
* Deduplicates timestamps, drops structurally invalid OHLC bars, drops the
  still-forming last bar, and marks market-closure gaps.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import config as C

NY = ZoneInfo("America/New_York")
COLS = ["time", "open", "high", "low", "close", "tick_volume", "spread"]


# --------------------------------------------------------------------- pulling
def pull_mt5() -> tuple[dict[str, pd.DataFrame], dict]:
    import MetaTrader5 as mt5

    if not mt5.initialize(path=C.MT5_PATH, timeout=60_000):
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        if not mt5.symbol_select(C.SYMBOL, True):
            raise RuntimeError(f"symbol_select failed: {mt5.last_error()}")
        tfmap = {"M1": mt5.TIMEFRAME_M1, "M15": mt5.TIMEFRAME_M15, "H1": mt5.TIMEFRAME_H1,
                 "H4": mt5.TIMEFRAME_H4, "D1": mt5.TIMEFRAME_D1}
        out = {}
        for tf, code in tfmap.items():
            r = mt5.copy_rates_from_pos(C.SYMBOL, code, 0, C.BARS_TO_PULL[tf])
            if r is None or len(r) == 0:
                raise RuntimeError(f"no {tf} data: {mt5.last_error()}")
            df = pd.DataFrame(r)
            df["time"] = pd.to_datetime(df["time"], unit="s")  # naive server time
            out[tf] = df[COLS].copy()
        tick = mt5.symbol_info_tick(C.SYMBOL)
        info = mt5.symbol_info(C.SYMBOL)
        meta = {
            "source": "MT5 " + mt5.terminal_info().company,
            "pulled_at_utc": datetime.now(timezone.utc).isoformat(),
            "tick_time_server": int(tick.time), "bid": tick.bid, "ask": tick.ask,
            "server_minus_utc_now_h": round((tick.time - time.time()) / 3600, 2),
            "digits": info.digits, "point": info.point, "contract_size": info.trade_contract_size,
        }
        return out, meta
    finally:
        mt5.shutdown()


def load_local_csv() -> tuple[dict[str, pd.DataFrame], dict]:
    out = {}
    for tf in C.TF_MINUTES:
        df = pd.read_csv(C.LOCAL_CSV_DIR / f"XAUUSD_{tf}.csv")
        df["time"] = pd.to_datetime(df["time"], utc=True, format="mixed").dt.tz_localize(None)
        out[tf] = df[COLS].copy()
    return out, {"source": f"local CSV {C.LOCAL_CSV_DIR}", "pulled_at_utc": datetime.now(timezone.utc).isoformat(),
                 "server_minus_utc_now_h": None}


# --------------------------------------------------------------------- cleaning
def clean_bars(df: pd.DataFrame, tf: str) -> tuple[pd.DataFrame, dict]:
    st = {"raw": len(df)}
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    df = df.sort_values("time")
    dup = df.duplicated("time", keep="last")
    st["duplicates"] = int(dup.sum())
    df = df[~dup]
    tol = 1e-9
    bad = ((df[["open", "high", "low", "close"]] <= 0).any(axis=1)
           | (df["high"] + tol < df[["open", "close"]].max(axis=1))
           | (df["low"] - tol > df[["open", "close"]].min(axis=1))
           | (df["high"] < df["low"]))
    st["invalid_ohlc"] = int(bad.sum())
    df = df[~bad]
    # flag (do not drop) extreme bars: |log return| > 12 rolling sigmas
    r = np.log(df["close"]).diff()
    sd = r.rolling(500, min_periods=50).std()
    st["extreme_bars_flagged"] = int((r.abs() > 12 * sd).sum())
    st["clean"] = len(df)
    return df.reset_index(drop=True), st


def infer_server_offset(m15: pd.DataFrame) -> pd.Series:
    """Hours to subtract from server time to get UTC, per server calendar date."""
    t = m15["time"]
    gap = (t.diff().dt.total_seconds() / 60 - 15)
    is_break = (gap >= 30) & (gap <= 150)
    brk_start = (t.shift(1) + pd.Timedelta(minutes=15))[is_break]
    rows = []
    for bs in brk_start:
        # expected UTC start of the break: 17:00 New York on the NY trading date
        for day_shift in (0, -1):
            d = (bs + pd.Timedelta(days=day_shift)).date()
            exp_utc = datetime(d.year, d.month, d.day, 17, 0, tzinfo=NY).astimezone(timezone.utc).replace(tzinfo=None)
            diff_h = (bs - exp_utc).total_seconds() / 3600
            if -6 <= diff_h <= 6:
                rows.append((bs.normalize(), round(diff_h)))
                break
    s = pd.DataFrame(rows, columns=["date", "off"]).groupby("date")["off"].median()
    s = s.rolling(9, center=True, min_periods=1).median().round()
    return s


def apply_utc(df: pd.DataFrame, offsets: pd.Series, tf: str) -> pd.DataFrame:
    df = df.copy()
    d = df["time"].dt.normalize()
    off = offsets.reindex(pd.DatetimeIndex(d.unique()).union(offsets.index)).sort_index().ffill().bfill()
    df["utc_offset_h"] = d.map(off).astype(float).values
    df["time"] = df["time"] - pd.to_timedelta(df["utc_offset_h"], unit="h")
    df = df.sort_values("time").drop_duplicates("time", keep="last")
    df["close_time"] = df["time"] + pd.Timedelta(minutes=C.TF_MINUTES[tf])
    gapm = df["time"].diff().dt.total_seconds() / 60 - C.TF_MINUTES[tf]
    df["gap_before_min"] = gapm.fillna(0).clip(lower=0)
    df["closure_before"] = (df["gap_before_min"] > C.MARKET_CLOSURE_MIN).astype(np.int8)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------- main entry
def build_dataset(refresh: bool = True) -> tuple[dict[str, pd.DataFrame], dict]:
    """Pull (or load cached) bars, clean, convert to UTC, save parquet."""
    cached = all((C.DATA_DIR / f"{tf}.parquet").exists() for tf in C.TF_MINUTES)
    if not refresh and cached:
        bars = {tf: pd.read_parquet(C.DATA_DIR / f"{tf}.parquet") for tf in C.TF_MINUTES}
        meta = json.loads((C.DATA_DIR / "meta.json").read_text())
        return bars, meta
    try:
        raw, meta = pull_mt5()
    except Exception as e:  # pragma: no cover - fallback path
        if C.DATA_TAG == "live":
            raise RuntimeError(f"live pull needs the MT5 terminal; refusing to fall back to stale CSVs ({e})")
        print(f"[data] MT5 unavailable ({e}); using local CSVs")
        raw, meta = load_local_csv()

    stats = {}
    clean = {}
    for tf, df in raw.items():
        clean[tf], stats[tf] = clean_bars(df, tf)
    offsets = infer_server_offset(clean["M15"])
    now_utc = pd.Timestamp(meta["pulled_at_utc"]).tz_convert(None)
    bars = {}
    for tf, df in clean.items():
        b = apply_utc(df, offsets, tf)
        forming = b["close_time"] > now_utc
        stats[tf]["dropped_forming_bar"] = int(forming.sum())
        b = b[~forming].reset_index(drop=True)
        stats[tf]["closure_gaps"] = int(b["closure_before"].sum())
        stats[tf]["first_utc"] = str(b["time"].iloc[0])
        stats[tf]["last_close_utc"] = str(b["close_time"].iloc[-1])
        bars[tf] = b
        b.to_parquet(C.DATA_DIR / f"{tf}.parquet", index=False)
    off_changes = offsets[offsets.diff().fillna(0) != 0]
    meta["cleaning"] = stats
    meta["utc_offset_first"] = float(offsets.iloc[0])
    meta["utc_offset_last"] = float(offsets.iloc[-1])
    meta["utc_offset_changes"] = {str(k.date()): float(v) for k, v in off_changes.items()}
    (C.DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta
