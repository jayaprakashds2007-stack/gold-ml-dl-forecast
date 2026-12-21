"""Central configuration for the XAUUSD probabilistic prediction engine."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# GE_DATA_TAG=live keeps a fresh data pull and its final-refit models apart from the
# walk-forward snapshot (data/ + cache/), so cached fold fits stay valid.
DATA_TAG = os.environ.get("GE_DATA_TAG", "")
_SUFFIX = f"_{DATA_TAG}" if DATA_TAG else ""
DATA_DIR = ROOT / f"data{_SUFFIX}"
CACHE_DIR = ROOT / f"cache{_SUFFIX}"
RESULTS_DIR = ROOT / "results"
for _d in (DATA_DIR, CACHE_DIR, RESULTS_DIR):
    _d.mkdir(exist_ok=True)

# ---------------------------------------------------------------- data source
MT5_PATH = r"C:\Program Files\MavenTrade MT5 Terminal\terminal64.exe"
# fallback only (used when the MT5 terminal is unreachable): folder of XAUUSD_<TF>.csv exports
LOCAL_CSV_DIR = Path(os.environ.get("GE_LOCAL_CSV_DIR", ROOT / "local_csv"))
SYMBOL = "XAUUSD"
BARS_TO_PULL = {"M1": 990_000, "M15": 200_000, "H1": 200_000, "H4": 60_000, "D1": 10_000}
TF_MINUTES = {"M1": 1, "M15": 15, "H1": 60, "H4": 240, "D1": 1440}

# A gap longer than this (minutes) between consecutive M1 bars is a market
# closure (weekend / holiday). Closures are skipped by the "trading clock" so a
# 24h horizon started on Friday continues after the Sunday re-open. The ~1h
# daily maintenance break is shorter than this and counts as elapsed time.
MARKET_CLOSURE_MIN = 180

# ---------------------------------------------------------------- targets
HORIZONS_MIN = [5, 15, 30, 60, 240, 720, 1440]
HORIZON_NAMES = ["5m", "15m", "30m", "60m", "4h", "12h", "24h"]
PRIMARY_HORIZON = "15m"
TP_USD = 15.0       # upper barrier distance
SL_USD = 10.0       # lower barrier distance
SPREAD_USD = 0.50   # round-trip spread cost (long entry at ask = bid + spread)
# Barrier classes
CLS_DOWN, CLS_NEITHER, CLS_UP = 0, 1, 2
CLASS_NAMES = ["down_first", "neither", "up_first"]

# ---------------------------------------------------------------- validation
N_OOS_FOLDS = 3          # expanding walk-forward folds with an out-of-sample test block each
TEST_FRAC = 0.08         # size of each OOS test block (fraction of samples)
VAL_FRAC = 0.08          # size of the validation block that sits before each test block
EMBARGO_BARS = 110       # > 96 M15 bars (24h max horizon) -> no label overlap across blocks

# ---------------------------------------------------------------- models
SEQ_LEN = 32             # M15 bars of history fed to sequence models (8h)
SEED = 7
N_THREADS = int(os.environ.get("GE_THREADS", "10"))

# Overfitting flags (train vs unseen)
OVERFIT_DA_GAP_PP = 5.0        # in-sample directional accuracy exceeds OOS by > 5 percentage points
OVERFIT_NLL_GAP_REL = 0.05     # OOS NLL worse than in-sample by > 5%
