"""Dataset assembly, expanding embargoed walk-forward folds, and model training
with per-(model, fold) prediction caching."""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from . import features, targets
from .dists import to_arrays
from .models_dl import ARCHS, DLModel
from .models_ml import (CatBoostModel, ESNModel, GARCHt, GPRModel, LGBMModel, RFModel, RWEWMA, XGBModel)

BENCH_MODELS = ["RW-EWMA", "GARCH-t"]
ML_MODELS = ["XGBoost", "LightGBM", "CatBoost", "RandomForest", "GPR", "ESN"]
DL_MODELS = list(ARCHS)
ALL_MODELS = BENCH_MODELS + ML_MODELS + DL_MODELS
FAMILY = {**{m: "BENCH" for m in BENCH_MODELS}, **{m: "ML" for m in ML_MODELS}, **{m: "DL" for m in DL_MODELS}}
_ML_CLS = {"RW-EWMA": RWEWMA, "GARCH-t": GARCHt, "XGBoost": XGBModel, "LightGBM": LGBMModel,
           "CatBoost": CatBoostModel, "RandomForest": RFModel, "GPR": GPRModel, "ESN": ESNModel}


def make_model(name):
    return DLModel(name) if name in ARCHS else _ML_CLS[name]()


@dataclass
class Dataset:
    X: np.ndarray
    cols: list
    Y: np.ndarray
    B: np.ndarray
    t: np.ndarray
    S0: np.ndarray
    ewma_var: np.ndarray
    r1: np.ndarray
    info: dict = field(default_factory=dict)


def make_dataset(bars) -> Dataset:
    Xdf, cols = features.build_features(bars)
    T = targets.build_targets(Xdf["t"].values, Xdf["S0"].values, bars["M1"])
    m15 = bars["M15"]
    r = np.log(m15["close"]).diff()
    ev = (r ** 2).ewm(halflife=96, adjust=False).mean()          # causal EWMA variance per M15 bar
    ewma_var = pd.Series(ev.values, index=m15["close_time"].values).reindex(Xdf["t"].values).values
    info = {"s0_mismatch_frac": T["s0_mismatch_frac"], "ambiguous_same_minute": T["ambiguous_same_minute"]}
    return Dataset(Xdf[cols].values.astype(np.float32), cols, T["Y"], T["B"], Xdf["t"].values,
                   Xdf["S0"].values.astype(float), ewma_var, Xdf["r_lag0"].values.astype(float), info)


@dataclass
class Fold:
    name: str
    splits: dict


def make_folds(D: Dataset) -> list[Fold]:
    N = len(D.t)
    kp = C.HORIZON_NAMES.index(C.PRIMARY_HORIZON)
    n_lab = int(np.where(np.isfinite(D.Y[:, kp]))[0][-1]) + 1
    bsz, V, E, L = int(C.TEST_FRAC * N), int(C.VAL_FRAC * N), C.EMBARGO_BARS, C.SEQ_LEN
    folds = []
    for k in range(C.N_OOS_FOLDS):
        te_s = n_lab - (C.N_OOS_FOLDS - k) * bsz
        folds.append(Fold(f"fold{k + 1}", {
            "IS": np.arange(L, te_s - E - V - E),
            "VAL": np.arange(te_s - E - V, te_s - E),
            "OOS": np.arange(te_s, te_s + bsz),
        }))
    folds.append(Fold("final", {
        "IS": np.arange(L, n_lab - V - E),
        "VAL": np.arange(n_lab - V, n_lab),
        "LATEST": np.array([N - 1]),
    }))
    return folds


def fold_table(D: Dataset, folds: list[Fold]) -> pd.DataFrame:
    rows = []
    for f in folds:
        for s, idx in f.splits.items():
            rows.append({"fold": f.name, "split": s, "n": len(idx),
                         "start_utc": str(pd.Timestamp(D.t[idx[0]])), "end_utc": str(pd.Timestamp(D.t[idx[-1]]))})
    return pd.DataFrame(rows)


def train_all(D: Dataset, folds: list[Fold], names=ALL_MODELS, log=print):
    for f in folds:
        for name in names:
            path = C.CACHE_DIR / f"{name}__{f.name}.pkl"
            if path.exists():
                continue
            m = make_model(name)
            t0 = time.time()
            m.fit(D, f.splits["IS"], f.splits["VAL"])
            fit_s = time.time() - t0
            preds = {}
            for s, idx in f.splits.items():
                if f.name == "final" and s == "IS":
                    continue      # final refit: only validation (for calibration/stacking) and the latest bar
                out = m.predict(D, idx)
                preds[s] = {"dists": [to_arrays(d) for d in out["dists"]],
                            "bar": None if out["bar"] is None else out["bar"].astype(np.float32)}
            extra = {"fit_seconds": fit_s, "history": getattr(m, "history", None),
                     "params": getattr(m, "params", None), "best_val": getattr(m, "best_val", None)}
            with open(path, "wb") as fh:
                pickle.dump({"preds": preds, "extra": extra}, fh)
            log(f"[train] {f.name:6s} {name:14s} fit+predict {time.time() - t0:7.1f}s")
