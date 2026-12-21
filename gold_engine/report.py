"""Markdown research report generated from the evaluation tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import evaluate as E

P = C.PRIMARY_HORIZON


def _md(df: pd.DataFrame, floatfmt=".3f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def _get(summ, model, split, h, col):
    r = summ[(summ.model == model) & (summ.split == split) & (summ.horizon == h)]
    return r[col].iloc[0] if len(r) and col in r else np.nan


def write_report(meta, checks, folds, summ, by_fold, dm, of, fc, weights, fits, n_samples, n_feat, live_meta=None):
    L = []
    w = L.append
    oos = summ[summ.split == "OOS"].copy()
    rw = oos[oos.model == E.BENCH].set_index("horizon")
    oos["CRPS_skill_vs_RW_pct"] = 100 * (1 - oos["CRPS_bps"] / oos["horizon"].map(rw["CRPS_bps"]))
    oos["NLL_gain_vs_RW"] = oos["horizon"].map(rw["NLL_bps"]) - oos["NLL_bps"]
    if "Brier_bar" in oos:
        oos["BarBrier_skill_vs_RW_pct"] = 100 * (1 - oos["Brier_bar"] / oos["horizon"].map(rw["Brier_bar"]))
    order = list(dict.fromkeys(summ.model))

    w("# XAUUSD Probabilistic Prediction Engine — Research Report\n")
    w("> Research output only. This is a statistical study of forecastability, not a trading system and "
      "not investment advice. All numbers below are computed by the code in this folder from the data "
      "pulled at the timestamp shown; nothing is hand-entered.\n")

    # ---------------------------------------------------------------- data
    cl = meta["cleaning"]
    w("## 0. Data, targets and validation design\n")
    w(f"* **Source:** {meta['source']} — pulled {meta['pulled_at_utc'][:19]} UTC. Symbol XAUUSD, bid prices.")
    w(f"* **Latest closed M15 bar:** {cl['M15']['last_close_utc']} UTC (the still-forming bar was dropped on every timeframe).")
    w(f"* **Bars after cleaning:** " + ", ".join(f"{tf} {cl[tf]['clean']:,} ({cl[tf]['first_utc'][:10]} → {cl[tf]['last_close_utc'][:16]})" for tf in cl))
    w(f"* **Cleaning:** duplicate timestamps removed: " + ", ".join(f"{tf} {cl[tf]['duplicates']}" for tf in cl)
      + "; invalid OHLC removed: " + ", ".join(f"{tf} {cl[tf]['invalid_ohlc']}" for tf in cl)
      + "; extreme bars flagged, kept: " + ", ".join(f"{tf} {cl[tf]['extreme_bars_flagged']}" for tf in cl)
      + f"; market-closure gaps (>{C.MARKET_CLOSURE_MIN} min) marked: M1 {cl['M1']['closure_gaps']}, M15 {cl['M15']['closure_gaps']}.")
    w(f"* **Server time → UTC:** inferred day by day from where the 17:00 New-York daily break falls. The broker clock was "
      f"UTC+{meta['utc_offset_first']:.0f} early in the history and is UTC+{meta['utc_offset_last']:.0f} now "
      f"(server − UTC at pull time: {meta.get('server_minus_utc_now_h')} h). Offset change dates: {meta['utc_offset_changes']}. "
      "The window 2025-04-24 → 2025-05-11 is ambiguous in the broker's own data (an extra 23:00 gap), so session hour may be off by ±1 h there.")
    w(f"* **Samples:** {n_samples:,} M15 decision points × {n_feat} causal features (M15 + M1 realised vol + H1/H4/D1 joined with `close_time <= t`).")
    w(f"* **Leakage checks:** features recomputed with the last 20 days of data removed differ from the full run by at most "
      f"**{checks['causality_max_abs_diff']:.2e}** (must be 0); 15m targets equal the next contiguous M15 close in "
      f"**{100 * checks['target_15m_match_frac']:.2f}%** of {checks['target_15m_checked']:,} checked rows (the rest are the last bar before a weekend: "
      "the broker's M1 feed stops ~5 min before that M15 bar closes, so the trading-clock horizon ends just after the Sunday re-open); M1/M15 entry-price mismatch "
      f"{100 * checks['s0_mismatch_frac']:.3f}%.")
    w(f"* **Targets:** log-return from S0 (M15 close) to the last M1 close at t+h on a trading clock (weekend closures skipped). "
      f"Barriers on M1 high/low with spread: up barrier = S0 + ${C.TP_USD:.2f} + ${C.SPREAD_USD:.2f}, down barrier = S0 − ${C.SL_USD:.2f} + ${C.SPREAD_USD:.2f} "
      f"(a long entered at the ask). Minutes touching both barriers are counted as down-first (conservative): per horizon {checks['ambiguous_same_minute']}.")
    w(f"* **Walk-forward:** {C.N_OOS_FOLDS} expanding folds. Each fold trains on IS, early-stops / calibrates / fits the stack on VAL, "
      f"and is scored on the next unseen OOS block. Embargo {C.EMBARGO_BARS} M15 bars (> 24h max horizon) between blocks.\n")
    w(_md(folds))
    w("")

    # ---------------------------------------------------------------- forecast
    f = fc[fc.model == E.MAIN].set_index("horizon")
    w(f"## 1. Latest forecast — out-of-fold stacked ML + DL ensemble\n")
    w(f"Entry S0 = **${f['S0'].iloc[0]:,.2f}** (M15 close at {f['time_utc'].iloc[0]} UTC). Prices in USD per ounce; "
      "VaR/CVaR are the 95% one-sided loss per ounce of a long position (×100 for one standard lot).\n")
    t = pd.DataFrame({
        "Horizon": f.index,
        "P(up) %": f["P_up_pct"].values, "P(down) %": f["P_down_pct"].values,
        "Mean $": f["mean_price"].values, "Median $": f["median_price"].values,
        "90% PI $": [f"{a:,.2f} – {b:,.2f}" for a, b in zip(f["PI90_low"], f["PI90_high"])],
        "95% PI $": [f"{a:,.2f} – {b:,.2f}" for a, b in zip(f["PI95_low"], f["PI95_high"])],
        "VaR95 $": f["VaR95_usd"].values, "CVaR95 $": f["CVaR95_usd"].values,
    })
    w(_md(t, ".2f"))
    w("")
    w("**How far to trust each row** (computed from the out-of-sample folds in sections 2–5, not from this forecast):\n")
    dmm = dm[dm.model == E.MAIN].set_index("horizon")
    mo = oos[oos.model == E.MAIN].set_index("horizon")
    rel = []
    for h in f.index:
        r, d_ = mo.loc[h], dmm.loc[h]
        sk, pv = r["CRPS_skill_vs_RW_pct"], d_["DM_CRPS_vs_RW_p"]
        dist = (f"better than random walk ({sk:+.1f}%, p={pv:.3f})" if sk > 0 and pv < 0.05 else
                f"worse than random walk ({sk:+.1f}%, p={pv:.3f})" if sk < 0 and pv < 0.05 else
                f"not significantly different from random walk ({sk:+.1f}%, p={pv:.2f})")
        best_const = max(r["UpRate_pct"], 100 - r["UpRate_pct"])
        edge = r["DirAcc_pct"] - best_const
        direc = (f"no edge ({edge:+.1f} pp vs always-{'up' if r['UpRate_pct'] >= 50 else 'down'})" if edge < 1 else f"edge {edge:+.1f} pp")
        if r["ECE_dir_pct"] > 5:
            direc += f"; poorly calibrated (ECE {r['ECE_dir_pct']:.1f}%), read P(up) as ~50%"
        cov = "calibrated" if abs(r["PIC90_pct"] - 90) < 1.5 and abs(r["PIC95_pct"] - 95) < 1.5 else "miscalibrated"
        bsk = r.get("BarBrier_skill_vs_RW_pct", np.nan)
        rel.append({"Horizon": h, "Price distribution / intervals": dist,
                    "90/95% PI coverage": f"{r['PIC90_pct']:.1f} / {r['PIC95_pct']:.1f} ({cov})",
                    "P(up) / P(down)": direc,
                    "Barrier probs vs vol-only baseline": f"{bsk:+.1f}% Brier skill"})
    w(_md(pd.DataFrame(rel)))
    w("")
    if live_meta:
        w(f"Forecast data: fresh MT5 pull at {live_meta['pulled_at_utc'][:19]} UTC, latest closed M15 bar "
          f"{live_meta['last_close_utc']} UTC. The final models were refit on this pull "
          f"({live_meta['samples']:,} samples); calibration and stack weights come from its most recent validation block:\n")
        w(_md(live_meta["train"]))
        w("\nThe walk-forward validation in sections 2–5 uses the snapshot described in section 0.\n")
    w(f"**First-passage barrier probabilities** (M1 intrabar, ${C.SPREAD_USD:.2f} spread): "
      f"`+${C.TP_USD:.0f} before −${C.SL_USD:.0f}` / `−${C.SL_USD:.0f} before +${C.TP_USD:.0f}` / `neither within horizon`.\n")
    tb = pd.DataFrame({"Horizon": f.index,
                       f"P(+${C.TP_USD:.0f} first) %": f["P_up_barrier_first_pct"].values,
                       f"P(−${C.SL_USD:.0f} first) %": f["P_down_barrier_first_pct"].values,
                       "P(neither) %": f["P_neither_pct"].values})
    w(_md(tb, ".1f"))
    w("")
    w("**Track record of this ensemble on unseen data** (mean of the OOS folds, same horizons):\n")
    m = oos[oos.model == E.MAIN].set_index("horizon").reindex(f.index)
    tr = pd.DataFrame({"Horizon": m.index, "DirAcc %": m["DirAcc_pct"].values, "Up-rate %": m["UpRate_pct"].values,
                       "Brier (dir)": m["Brier_dir"].values, "ECE dir %": m["ECE_dir_pct"].values,
                       "PIC90 %": m["PIC90_pct"].values, "PIC95 %": m["PIC95_pct"].values,
                       "CRPS skill vs RW %": m["CRPS_skill_vs_RW_pct"].values,
                       "Barrier Brier": m.get("Brier_bar", pd.Series(np.nan, m.index)).values,
                       "Barrier ECE %": m.get("ECE_bar_pct", pd.Series(np.nan, m.index)).values})
    w(_md(tr, ".2f"))
    w("")

    # ---------------------------------------------------------------- primary horizon comparison
    w(f"## 2. Out-of-sample comparison at the primary horizon ({P})\n")
    w("Mean over the OOS folds. RW-EWMA (zero drift, EWMA volatility) and GARCH(1,1)-t are the benchmarks every model must beat. "
      "CRPS skill > 0 means a better full predictive distribution than RW-EWMA. DM p-values: pooled OOS, Newey-West HAC, HLN correction; "
      "a small p with negative stat means the model's loss is significantly lower than RW-EWMA's.\n")
    p = oos[oos.horizon == P].set_index("model").reindex(order)
    d = dm[dm.horizon == P].set_index("model").reindex(order)
    cols = ["family", "MAE_usd", "RMSE_usd", "DirAcc_pct", "PIC90_pct", "PIC95_pct", "Brier_dir", "LogLoss_dir",
            "ECE_dir_pct", "NLL_bps", "CRPS_bps", "CRPS_skill_vs_RW_pct", "Brier_bar", "LogLoss_bar", "ECE_bar_pct"]
    tp = p[[c for c in cols if c in p]].copy()
    tp["DM_SE_p"] = d["DM_SE_vs_RW_p"]
    tp["DM_CRPS_stat"] = d["DM_CRPS_vs_RW_stat"]
    tp["DM_CRPS_p"] = d["DM_CRPS_vs_RW_p"]
    w(_md(tp.reset_index().rename(columns={"index": "model"}), ".3f"))
    w("")

    # ---------------------------------------------------------------- all horizons
    w("## 3. All horizons — out-of-sample\n")
    w("### 3a. Directional accuracy (%) — OOS\n")
    w("RW-EWMA / GARCH rows equal the share of up-moves (the always-up baseline); the last row is the better of always-up and "
      "always-down for each test period, picked with hindsight, so it is a demanding bar for a directional model.\n")
    da = oos.pivot(index="model", columns="horizon", values="DirAcc_pct").reindex(order)[C.HORIZON_NAMES]
    up = oos[oos.model == E.BENCH].set_index("horizon")["UpRate_pct"].reindex(C.HORIZON_NAMES)
    da.loc["Best constant baseline"] = np.maximum(up, 100 - up).values
    w(_md(da.reset_index(), ".2f"))
    w("\n### 3b. CRPS skill vs RW-EWMA (%) — OOS (higher is better)\n")
    w(_md(oos.pivot(index="model", columns="horizon", values="CRPS_skill_vs_RW_pct").reindex(order)[C.HORIZON_NAMES].reset_index(), ".2f"))
    w("\n### 3c. 90% / 95% prediction-interval coverage (%) — OOS (targets 90 / 95)\n")
    c90 = oos.pivot(index="model", columns="horizon", values="PIC90_pct").reindex(order)[C.HORIZON_NAMES]
    c95 = oos.pivot(index="model", columns="horizon", values="PIC95_pct").reindex(order)[C.HORIZON_NAMES]
    w(_md((c90.round(1).astype(str) + " / " + c95.round(1).astype(str)).reset_index()))
    w("\n### 3d. Directional calibration error ECE (%) — OOS\n")
    w(_md(oos.pivot(index="model", columns="horizon", values="ECE_dir_pct").reindex(order)[C.HORIZON_NAMES].reset_index(), ".2f"))
    if "BarBrier_skill_vs_RW_pct" in oos:
        w("\n### 3e. Barrier-probability Brier skill vs RW-EWMA volatility-logit (%) — OOS\n")
        w(_md(oos.pivot(index="model", columns="horizon", values="BarBrier_skill_vs_RW_pct").reindex(order)[C.HORIZON_NAMES].reset_index(), ".2f"))
        w("\n### 3f. Barrier ECE (top-label, %) — OOS\n")
        w(_md(oos.pivot(index="model", columns="horizon", values="ECE_bar_pct").reindex(order)[C.HORIZON_NAMES].reset_index(), ".2f"))
    w("\n### 3g. Diebold-Mariano p-value, CRPS vs RW-EWMA (sign: − model better, + model worse) — pooled OOS\n")
    sgn = np.sign(dm.pivot(index="model", columns="horizon", values="DM_CRPS_vs_RW_stat"))
    pv = dm.pivot(index="model", columns="horizon", values="DM_CRPS_vs_RW_p")
    tab = (sgn.map(lambda s: "−" if s < 0 else ("+" if s > 0 else "")) + pv.map(lambda x: f"{x:.3f}" if pd.notna(x) else ""))
    w(_md(tab.reindex(order)[C.HORIZON_NAMES].reset_index()))
    w(f"\n### 3h. Diebold-Mariano p-value, CRPS of {E.MAIN} vs each model (− ensemble better)\n")
    sgn = np.sign(dm.pivot(index="model", columns="horizon", values="DM_CRPS_Stack_vs_model_stat"))
    pv = dm.pivot(index="model", columns="horizon", values="DM_CRPS_Stack_vs_model_p")
    tab = (sgn.map(lambda s: "−" if s < 0 else ("+" if s > 0 else "")) + pv.map(lambda x: f"{x:.3f}" if pd.notna(x) else ""))
    w(_md(tab.reindex([o for o in order if o != E.MAIN])[C.HORIZON_NAMES].reset_index()))
    w("")

    # ---------------------------------------------------------------- overfitting
    w(f"## 4. In-sample vs validation vs out-of-sample — overfitting check\n")
    w("Gaps are measured against RW-EWMA's own IS→OOS change, because the OOS period (2026) has a different volatility "
      "regime that moves every model's NLL/CRPS. Flags: DirAcc gap > "
      f"{C.OVERFIT_DA_GAP_PP:.0f} pp; NLL / CRPS / barrier log-loss excess deterioration > {100 * C.OVERFIT_NLL_GAP_REL:.0f}% of the benchmark level. "
      "VAL was used for early stopping and calibration, so VAL scores are mildly optimistic; OOS is the only clean estimate.\n")
    po = of[of.horizon == P].set_index("model").reindex(order).reset_index()
    w(f"**Primary horizon ({P}):**\n")
    w(_md(po, ".3f"))
    w("\n**Flag count by model across all horizons:**\n")
    cnt = of.assign(flagged=of.overfit_flags != "").groupby("model")["flagged"].sum().reindex(order)
    detail = of[of.overfit_flags != ""].groupby("model")[["horizon", "overfit_flags"]].apply(lambda g: "; ".join(f"{h}:{fl}" for h, fl in zip(g.horizon, g.overfit_flags)))
    w(_md(pd.DataFrame({"model": cnt.index, "horizons flagged (of 7)": cnt.values,
                        "details": [detail.get(mm, "") for mm in cnt.index]})))
    w("")

    # ---------------------------------------------------------------- per fold
    w(f"## 5. Fold-by-fold stability at {P} (OOS)\n")
    bf = by_fold[(by_fold.split == "OOS") & (by_fold.horizon == P)]
    piv = bf.pivot(index="model", columns="fold", values="CRPS_bps").reindex(order)
    piv_da = bf.pivot(index="model", columns="fold", values="DirAcc_pct").reindex(order)
    t5 = piv.add_prefix("CRPS_").join(piv_da.add_prefix("DirAcc_")).reset_index()
    w(_md(t5, ".3f"))
    w("")

    # ---------------------------------------------------------------- individual forecasts
    w(f"## 6. Latest forecast by individual model ({P})\n")
    fi = fc[fc.horizon == P].set_index("model").reindex(order)
    cols = ["family", "P_up_pct", "median_price", "PI90_low", "PI90_high", "PI95_low", "PI95_high", "VaR95_usd",
            "P_up_barrier_first_pct", "P_down_barrier_first_pct", "P_neither_pct"]
    w(_md(fi[[c for c in cols if c in fi]].reset_index(), ".2f"))
    w("")

    # ---------------------------------------------------------------- ensemble weights
    w(f"## 7. Stack weights ({E.MAIN}, final refit used for the forecast)\n")
    wfold = "final_live" if (weights["fold"] == "final_live").any() else "final"
    ww = weights[(weights["stack"] == E.MAIN) & (weights["fold"] == wfold)]
    w("Mean weights: convex combination (non-negative, sum 1) fitted by least squares on validation; scale weights form the log-linear pool of predictive scales.\n")
    w("**Mean (location) weights**\n")
    w(_md(ww.pivot(index="model", columns="horizon", values="w_mean")[C.HORIZON_NAMES].reset_index(), ".3f"))
    w("\n**Scale (volatility) weights**\n")
    w(_md(ww.pivot(index="model", columns="horizon", values="w_scale")[C.HORIZON_NAMES].reset_index(), ".3f"))
    w("")

    # ---------------------------------------------------------------- notes
    w("## 8. How to read these results\n")
    w("* **Direction is close to a coin flip.** Compare DirAcc with the best-constant row of table 3a, not with 50%. "
      "Directional Brier ≈ 0.250 and log-loss ≈ 0.693 (= ln 2) are the values of a 50/50 guess; no model moves them.")
    w("* **Long horizons (4h–24h):** the ensemble's P(up) is poorly calibrated out of sample and its CRPS is no better, or worse, "
      "than the random walk's. The models' drift learnt on 2024–25 data does not carry into the 2026 test period. "
      "These rows are reported, not tuned away: changing the method after seeing the OOS results would invalidate them.")
    w("* **Where the models do add value is the shape of the distribution** — volatility timing (session, regime), "
      "tails, and interval width — which shows up in CRPS / NLL skill and calibrated PIC, and in barrier probabilities, "
      "which depend mostly on volatility.")
    w("* **Calibration is fit on VAL only** (scale and tail index of the predictive distribution, Platt for P(up), "
      "multinomial scaling for barriers) and applied unchanged to OOS.")
    w("* **Regime risk:** OOS covers Apr–Dec 2026, a high-volatility gold regime. Coverage and skill can drift if the regime changes.")
    w("* **Barrier probabilities assume** a long entered at the ask at the M15 close and M1-bar resolution; tick-level ordering "
      "inside a minute is unknown and resolved conservatively.")
    w("")
    w("## 9. Fit times\n")
    w(_md(fits.pivot(index="model", columns="fold", values="fit_seconds").reindex([o for o in order if not o.startswith("Stack")]).reset_index(), ".0f"))
    (C.RESULTS_DIR / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
