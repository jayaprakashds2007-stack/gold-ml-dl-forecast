# gold-ml-dl-forecast

Calibrated probabilistic forecasts for gold (XAUUSD) at 5m, 15m, 30m, 60m, 4h, 12h and 24h horizons.
The project compares classical machine learning, deep sequence models and an out-of-fold stacked
ensemble, all validated with expanding, embargoed walk-forward folds.

For each horizon, from the latest closed M15 bar (entry price S0), it outputs:

* P(price finishes above S0) and P(below S0)
* the expected and median price, 90% and 95% prediction intervals, VaR95 and CVaR95
* first-passage barrier probabilities: +$15 before −$10, −$10 before +$15, or neither within the
  horizon, resolved on M1 bars with a $0.50 spread
* in-sample, validation and out-of-sample accuracy for every model: MAE, RMSE, directional accuracy,
  PIC90/95, Brier, LogLoss, NLL, CRPS, ECE and Diebold-Mariano tests, plus overfitting flags

This is research code. It contains no execution or trading logic, and nothing in it is investment advice.

## Results at a glance

Full report: [`gold_engine/results/REPORT.md`](gold_engine/results/REPORT.md). Out-of-sample means over three
walk-forward test blocks covering 2026-04-21 → 2026-12-18, about 15.9k M15 decision points.

* **Price distribution, 5m–60m:** the stacked ML + DL ensemble beats a zero-drift EWMA random walk on CRPS by
  1.9–2.5% at every horizon (Diebold-Mariano p < 0.001). Its 90% and 95% intervals cover 89.8–90.8% and 95.1–95.4%.
* **Barrier probabilities, 15m–60m:** 9.5–11.8% Brier skill over a volatility-only logistic baseline.
* **Direction: no edge.** No model beats the better of always-up and always-down (picked with hindsight) by more
  than 0.5 percentage points, and no directional Brier score is better than 0.249 (a 50/50 guess scores 0.250).
* **4h–24h:** no distributional skill (24h CRPS is 4.8% worse than the random walk, p = 0.004), and P(up) is poorly
  calibrated (ECE up to 14.5%). The report flags these rows rather than tuning them away after the fact.
* **Model ranking at 15m (CRPS skill vs RW):** Stack-ML+DL 2.35%, Stack-ML 2.30%, XGBoost 2.26%, Stack-DL 2.03%,
  TCN-t 2.02%, LightGBM 1.98%; GPR −3.7% and Random Forest −0.2% are worse than the benchmark.

## Repository layout

```
gold_engine/            Python package (run from the repo root with  python -m gold_engine.<module>)
  data.py               MT5 pull, cleaning, server-time → UTC, closure-gap marking
  features.py           68 causal multi-timeframe features + a look-ahead check
  targets.py            horizon log-returns and M1 first-passage barrier labels
  models_ml.py          RW-EWMA, GARCH(1,1)-t, XGBoost, LightGBM, CatBoost, Random Forest, GPR, Echo State Network
  models_dl.py          LSTM-t, GRU-t, TCN-t, Transformer-t (causal mask), GRU mixture-density network
  walkforward.py        dataset assembly, embargoed expanding folds, cached training
  calibration.py        validation-only calibration of distributions, P(up) and barrier probabilities
  stacking.py           out-of-fold stacked ensemble
  metrics.py            scoring rules, ECE, Diebold-Mariano (HAC + HLN)
  evaluate.py, report.py, run_train.py, run_eval.py
  data/                 cleaned bars, snapshot pulled 2026-12-18 13:27 UTC (used for walk-forward validation)
  data_live/            cleaned bars, fresh pull 2026-12-21 10:21 UTC (used for the final refit and forecast)
  results/              REPORT.md and every metric table as CSV
```

## Data

Both data folders hold one parquet file per timeframe: `M1`, `M15`, `H1`, `H4` and `D1`. Each file has
`time` (bar open, UTC), `close_time`, OHLC (bid), `tick_volume`, `spread` (points of $0.01),
`gap_before_min` and `closure_before` (a market closure of more than 3 h before the bar), plus `meta.json`
with the pull details and cleaning statistics.

| | data/ (snapshot) | data_live/ |
|---|---|---|
| M1 | 990,000 bars, 2024-03-04 → 2026-12-18 13:27 | 990,000 bars, 2024-03-05 → 2026-12-21 10:21 |
| M15 | 200,000 bars, 2018-04-20 → 2026-12-18 13:15 | 200,000 bars, 2018-04-23 → 2026-12-21 10:15 |
| H1 / H4 / D1 | back to 2004 | back to 2004 |

Source: XAUUSD bars from the MavenTrade MetaTrader 5 terminal. The broker's server clock was converted to
UTC day by day, by locating the 17:00 New York daily break. The broker moved from UTC+1 to UTC+0 in spring 2025.
Check your own broker's terms before reusing or redistributing the price data.

## Run

```powershell
pip install -r requirements.txt

# reuse the committed data (no MT5 needed): train all models on all folds, then evaluate
python -m gold_engine.run_train all
python -m gold_engine.run_eval

# or pull fresh data from a running MT5 terminal first
python -m gold_engine.run_train all --refresh

# live forecast: fresh pull into data_live/, refit only the final models, report the walk-forward
# validation from data/ together with the forecast from data_live/
$env:GE_DATA_TAG = "live"; python -m gold_engine.run_train all --folds=final --refresh
Remove-Item Env:GE_DATA_TAG; python -m gold_engine.run_eval --live
```

Training is CPU-only and takes about 1.5 h on a 6-core laptop. Predictions are cached per (model, fold)
in `gold_engine/cache/`, which is not committed. Delete the cache after a data refresh so every model is refit.
`run_train ml` and `run_train dl` can run as two parallel processes. `--folds=` restricts training to the named folds.

## Method in brief

* **No look-ahead:** every feature at time t uses bars with `close_time <= t`. H1/H4/D1 are joined with
  `merge_asof`. `features.causality_check` recomputes the features with the last 20 days removed and requires
  the earlier rows to be identical.
* **Targets:** the log-return to the last M1 close at t+h on a trading clock that skips weekend closures.
  Barriers are evaluated on M1 high/low for a long position entered at the ask (S0 + spread).
* **Validation:** 3 expanding folds (train → validation → unseen test) plus a final refit, with a 110-bar
  embargo (more than the 24h maximum horizon) between blocks. Early stopping, calibration and stack weights
  use validation data only.
* **Benchmarks:** a zero-drift random walk with EWMA volatility, and GARCH(1,1)-t. Diebold-Mariano tests
  compare every model with the random walk.
