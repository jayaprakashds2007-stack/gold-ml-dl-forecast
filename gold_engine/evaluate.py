"""Calibration, stacking, metrics, Diebold-Mariano tests, overfitting flags
and the latest-bar forecast, all computed from cached model predictions."""
from __future__ import annotations

import math
import pickle

import numpy as np
import pandas as pd

from . import calibration as CAL
from . import config as C
from . import metrics as M
from . import walkforward as W
from .dists import from_arrays
from .stacking import Stack

H = len(C.HORIZONS_MIN)
STACKS = {"Stack-ML": W.ML_MODELS, "Stack-DL": W.DL_MODELS, "Stack-ML+DL": W.ML_MODELS + W.DL_MODELS}
MAIN = "Stack-ML+DL"
BENCH = "RW-EWMA"


def family(name):
    return "ENSEMBLE" if name.startswith("Stack") else W.FAMILY[name]


def load_raw(name, fold_name):
    with open(C.CACHE_DIR / f"{name}__{fold_name}.pkl", "rb") as fh:
        obj = pickle.load(fh)
    preds = {s: {"dists": [from_arrays(a) for a in p["dists"]],
                 "bar": None if p["bar"] is None else p["bar"].astype(float)} for s, p in obj["preds"].items()}
    return preds, obj["extra"]


def calibrate(name, P, D, va):
    fit_nu = W.FAMILY[name] != "DL"
    out = {s: {"dists": [], "p_up": np.zeros((len(P[s]["dists"][0].mu), H)), "bar": None} for s in P}
    rows = []
    for k in range(H):
        cal = CAL.fit_dist_cal(P["VAL"]["dists"][k], D.Y[va, k], fit_nu)
        praw = {}
        for s in P:
            d = CAL.apply_dist_cal(P[s]["dists"][k], cal)
            out[s]["dists"].append(d)
            praw[s] = 1.0 - d.cdf(0.0)
        pl = CAL.Platt().fit(praw["VAL"], D.Y[va, k])
        for s in P:
            out[s]["p_up"][:, k] = pl.transform(praw[s])
        rows.append({"model": name, "horizon": C.HORIZON_NAMES[k], "scale_c": cal["c"], "tail_nu": cal["nu"],
                     "platt_slope": None if pl.m is None else float(pl.m.coef_[0, 0]),
                     "platt_intercept": 0.0})
    if P["VAL"]["bar"] is not None:
        for s in P:
            out[s]["bar"] = np.zeros_like(P[s]["bar"])
        for k in range(H):
            bc = CAL.BarrierCal().fit(P["VAL"]["bar"][:, k], D.B[va, k])
            for s in P:
                out[s]["bar"][:, k] = bc.transform(P[s]["bar"][:, k])
    return out, rows


def evaluate_fold(D, fold, names=W.ALL_MODELS):
    va = fold.splits["VAL"]
    members, cal_rows, extras = {}, [], {}
    for n in names:
        P, extras[n] = load_raw(n, fold.name)
        members[n], cr = calibrate(n, P, D, va)
        cal_rows += [dict(r, fold=fold.name) for r in cr]
    stacks = {}
    for sname, group in STACKS.items():
        st = Stack(group).fit([members[m]["VAL"] for m in group], D.Y[va], D.B[va])
        members[sname] = {s: st.predict([members[m][s] for m in group]) for s in members[group[0]]}
        stacks[sname] = st
    rows, losses = [], {}
    for n, mm in members.items():
        for s, pred in mm.items():
            if s == "LATEST":
                continue
            idx = fold.splits[s]
            for k in range(H):
                y = D.Y[idx, k]
                r = M.regression_metrics(pred["dists"][k], y, D.S0[idx], pred["p_up"][:, k])
                bar = pred["bar"]
                if bar is not None and not np.isnan(bar[:, k]).all():
                    r.update(M.barrier_metrics(bar[:, k], D.B[idx, k]))
                rows.append({"fold": fold.name, "model": n, "family": family(n), "split": s,
                             "horizon": C.HORIZON_NAMES[k], **r})
                if s == "OOS":
                    d = pred["dists"][k]
                    losses[(n, k, fold.name)] = {"se": (y - d.mean()) ** 2, "crps": d.crps(y)}
    return {"rows": rows, "losses": losses, "cal_rows": cal_rows, "stacks": stacks, "members": members,
            "extras": extras}


# ------------------------------------------------------------------ aggregation
def summarise(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes("number").columns
    return df.groupby(["model", "family", "split", "horizon"], sort=False)[list(num)].mean().reset_index()


def dm_table(losses: dict, model_names: list, fold_names: list) -> pd.DataFrame:
    rows = []
    for k, h in enumerate(C.HORIZONS_MIN):
        hb = math.ceil(h / 15)
        cat = lambda n, key: np.concatenate([losses[(n, k, f)][key] for f in fold_names])
        for n in model_names:
            row = {"model": n, "horizon": C.HORIZON_NAMES[k]}
            if n != BENCH:
                row["DM_SE_vs_RW_stat"], row["DM_SE_vs_RW_p"] = M.dm_test(cat(n, "se"), cat(BENCH, "se"), hb)
                row["DM_CRPS_vs_RW_stat"], row["DM_CRPS_vs_RW_p"] = M.dm_test(cat(n, "crps"), cat(BENCH, "crps"), hb)
            if n != MAIN:
                row["DM_CRPS_Stack_vs_model_stat"], row["DM_CRPS_Stack_vs_model_p"] = \
                    M.dm_test(cat(MAIN, "crps"), cat(n, "crps"), hb)
            rows.append(row)
    return pd.DataFrame(rows)


def overfit_table(summ: pd.DataFrame) -> pd.DataFrame:
    g = summ.set_index(["model", "split", "horizon"])
    rows = []
    for (model, horizon) in summ[["model", "horizon"]].drop_duplicates().itertuples(index=False):
        try:
            IS, VA, OS = (g.loc[(model, s, horizon)] for s in ("IS", "VAL", "OOS"))
            bIS, bOS = g.loc[(BENCH, "IS", horizon)], g.loc[(BENCH, "OOS", horizon)]
        except KeyError:
            continue
        r = {"model": model, "horizon": horizon,
             "DirAcc_IS": IS["DirAcc_pct"], "DirAcc_VAL": VA["DirAcc_pct"], "DirAcc_OOS": OS["DirAcc_pct"],
             "DA_gap_IS_minus_OOS_pp": IS["DirAcc_pct"] - OS["DirAcc_pct"],
             "NLL_IS": IS["NLL_bps"], "NLL_OOS": OS["NLL_bps"],
             "NLL_excess_gap_vs_bench": (OS["NLL_bps"] - IS["NLL_bps"]) - (bOS["NLL_bps"] - bIS["NLL_bps"]),
             "CRPS_excess_ratio_vs_bench": (OS["CRPS_bps"] / IS["CRPS_bps"]) / (bOS["CRPS_bps"] / bIS["CRPS_bps"]) - 1}
        if "LogLoss_bar" in IS and pd.notna(IS.get("LogLoss_bar")):
            r["BarLL_excess_gap_vs_bench"] = (OS["LogLoss_bar"] - IS["LogLoss_bar"]) - (bOS["LogLoss_bar"] - bIS["LogLoss_bar"])
        flags = []
        if r["DA_gap_IS_minus_OOS_pp"] > C.OVERFIT_DA_GAP_PP:
            flags.append("DirAcc")
        if r["NLL_excess_gap_vs_bench"] > C.OVERFIT_NLL_GAP_REL * abs(bOS["NLL_bps"]):
            flags.append("NLL")
        if r["CRPS_excess_ratio_vs_bench"] > C.OVERFIT_NLL_GAP_REL:
            flags.append("CRPS")
        if pd.notna(r.get("BarLL_excess_gap_vs_bench")) and r["BarLL_excess_gap_vs_bench"] > C.OVERFIT_NLL_GAP_REL * bOS["LogLoss_bar"]:
            flags.append("Barrier")
        r["overfit_flags"] = ",".join(flags) if flags else ""
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ forecast
def forecast_rows(D, fold, members, n_mc=200_000):
    i = fold.splits["LATEST"][0]
    S0 = float(D.S0[i])
    rng = np.random.default_rng(C.SEED)
    rows = []
    for n, mm in members.items():
        pred = mm["LATEST"]
        for k in range(H):
            d = pred["dists"][k]
            q = {a: float(d.ppf(np.array([a]))[0]) for a in (0.025, 0.05, 0.5, 0.95, 0.975)}
            r = np.clip(d.sample(n_mc, rng)[0], -0.5, 0.5)
            price = S0 * np.exp(r)
            var_px = S0 * np.exp(q[0.05])
            pu = float(pred["p_up"][0, k])
            row = {"model": n, "family": family(n), "horizon": C.HORIZON_NAMES[k],
                   "time_utc": str(pd.Timestamp(D.t[i])), "S0": S0,
                   "P_up_pct": 100 * pu, "P_down_pct": 100 * (1 - pu),
                   "exp_return_bps": float(d.mean()[0]) * 1e4,
                   "mean_price": float(price.mean()), "median_price": S0 * math.exp(q[0.5]),
                   "PI90_low": S0 * math.exp(q[0.05]), "PI90_high": S0 * math.exp(q[0.95]),
                   "PI95_low": S0 * math.exp(q[0.025]), "PI95_high": S0 * math.exp(q[0.975]),
                   "VaR95_usd": S0 - var_px,
                   "CVaR95_usd": S0 - float(price[price <= var_px].mean())}
            bar = pred["bar"]
            if bar is not None and not np.isnan(bar[0, k]).all():
                row.update({"P_up_barrier_first_pct": 100 * bar[0, k, C.CLS_UP],
                            "P_down_barrier_first_pct": 100 * bar[0, k, C.CLS_DOWN],
                            "P_neither_pct": 100 * bar[0, k, C.CLS_NEITHER]})
            rows.append(row)
    return pd.DataFrame(rows)
