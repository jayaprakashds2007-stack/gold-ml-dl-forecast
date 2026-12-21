# XAUUSD Probabilistic Prediction Engine — Research Report

> Research output only. This is a statistical study of forecastability, not a trading system and not investment advice. All numbers below are computed by the code in this folder from the data pulled at the timestamp shown; nothing is hand-entered.

## 0. Data, targets and validation design

* **Source:** MT5 MavenTrade Limited — pulled 2026-12-18T13:27:00 UTC. Symbol XAUUSD, bid prices.
* **Latest closed M15 bar:** 2026-12-18 13:15:00 UTC (the still-forming bar was dropped on every timeframe).
* **Bars after cleaning:** M1 990,000 (2024-03-04 → 2026-12-18 13:27), M15 200,000 (2018-04-20 → 2026-12-18 13:15), H1 126,258 (2004-06-11 → 2026-12-18 13:00), H4 34,683 (2004-06-11 → 2026-12-18 12:00), D1 5,981 (2004-06-10 → 2026-12-18 00:00)
* **Cleaning:** duplicate timestamps removed: M1 0, M15 0, H1 0, H4 0, D1 0; invalid OHLC removed: M1 0, M15 0, H1 0, H4 0, D1 0; extreme bars flagged, kept: M1 90, M15 21, H1 6, H4 0, D1 0; market-closure gaps (>180 min) marked: M1 165, M15 512.
* **Server time → UTC:** inferred day by day from where the 17:00 New-York daily break falls. The broker clock was UTC+2 early in the history and is UTC+0 now (server − UTC at pull time: -0.0 h). Offset change dates: {'2018-10-26': 1.0, '2018-11-05': 2.0, '2018-11-06': 1.0, '2019-04-01': 2.0, '2019-10-25': 1.0, '2019-11-04': 2.0, '2019-11-05': 1.0, '2019-12-27': 2.0, '2019-12-30': 0.0, '2019-12-31': 1.0, '2020-03-30': 2.0, '2020-10-27': 1.0, '2021-03-31': 2.0, '2021-10-29': 1.0, '2021-11-08': 0.0, '2022-03-14': 1.0, '2025-05-01': 2.0, '2025-05-12': 0.0}. The window 2025-04-24 → 2025-05-11 is ambiguous in the broker's own data (an extra 23:00 gap), so session hour may be off by ±1 h there.
* **Samples:** 66,063 M15 decision points × 68 causal features (M15 + M1 realised vol + H1/H4/D1 joined with `close_time <= t`).
* **Leakage checks:** features recomputed with the last 20 days of data removed differ from the full run by at most **0.00e+00** (must be 0); 15m targets equal the next contiguous M15 close in **99.78%** of 65,330 checked rows (the rest are the last bar before a weekend: the broker's M1 feed stops ~5 min before that M15 bar closes, so the trading-clock horizon ends just after the Sunday re-open); M1/M15 entry-price mismatch 0.000%.
* **Targets:** log-return from S0 (M15 close) to the last M1 close at t+h on a trading clock (weekend closures skipped). Barriers on M1 high/low with spread: up barrier = S0 + $15.00 + $0.50, down barrier = S0 − $10.00 + $0.50 (a long entered at the ask). Minutes touching both barriers are counted as down-first (conservative): per horizon [5, 5, 8, 10, 16, 16, 16].
* **Walk-forward:** 3 expanding folds. Each fold trains on IS, early-stops / calibrates / fits the stack on VAL, and is scored on the next unseen OOS block. Embargo 110 M15 bars (> 24h max horizon) between blocks.

| fold   | split   |     n | start_utc           | end_utc             |
|:-------|:--------|------:|:--------------------|:--------------------|
| fold1  | IS      | 44670 | 2024-03-05 15:45:00 | 2026-01-26 11:15:00 |
| fold1  | VAL     |  5285 | 2026-01-27 16:00:00 | 2026-04-20 04:15:00 |
| fold1  | OOS     |  5285 | 2026-04-21 09:00:00 | 2026-07-10 07:15:00 |
| fold2  | IS      | 49955 | 2024-03-05 15:45:00 | 2026-04-16 23:45:00 |
| fold2  | VAL     |  5285 | 2026-04-20 04:30:00 | 2026-07-09 02:45:00 |
| fold2  | OOS     |  5285 | 2026-07-10 07:30:00 | 2026-09-29 20:00:00 |
| fold3  | IS      | 55240 | 2024-03-05 15:45:00 | 2026-07-07 22:15:00 |
| fold3  | VAL     |  5285 | 2026-07-09 03:00:00 | 2026-09-28 15:30:00 |
| fold3  | OOS     |  5285 | 2026-09-29 20:15:00 | 2026-12-18 13:00:00 |
| final  | IS      | 60635 | 2024-03-05 15:45:00 | 2026-09-28 15:30:00 |
| final  | VAL     |  5285 | 2026-09-29 20:15:00 | 2026-12-18 13:00:00 |
| final  | LATEST  |     1 | 2026-12-18 13:15:00 | 2026-12-18 13:15:00 |

## 1. Latest forecast — out-of-fold stacked ML + DL ensemble

Entry S0 = **$3,644.22** (M15 close at 2026-12-21 10:15:00 UTC). Prices in USD per ounce; VaR/CVaR are the 95% one-sided loss per ounce of a long position (×100 for one standard lot).

| Horizon   |   P(up) % |   P(down) % |   Mean $ |   Median $ | 90% PI $            | 95% PI $            |   VaR95 $ |   CVaR95 $ |
|:----------|----------:|------------:|---------:|-----------:|:--------------------|:--------------------|----------:|-----------:|
| 5m        |     47.09 |       52.91 |  3644.24 |    3644.24 | 3,640.19 – 3,648.29 | 3,639.14 – 3,649.34 |      4.03 |       5.63 |
| 15m       |     48.66 |       51.34 |  3644.22 |    3644.22 | 3,637.83 – 3,650.62 | 3,636.16 – 3,652.30 |      6.39 |       8.93 |
| 30m       |     49.54 |       50.46 |  3644.14 |    3644.14 | 3,635.07 – 3,653.23 | 3,632.63 – 3,655.68 |      9.15 |      12.98 |
| 60m       |     47.24 |       52.76 |  3644.07 |    3644.08 | 3,631.05 – 3,657.15 | 3,627.53 – 3,660.70 |     13.17 |      18.61 |
| 4h        |     44.48 |       55.52 |  3643.40 |    3643.14 | 3,606.41 – 3,680.25 | 3,597.22 – 3,689.66 |     37.81 |      51.71 |
| 12h       |     35.95 |       64.05 |  3638.02 |    3637.86 | 3,576.55 – 3,700.21 | 3,562.25 – 3,715.06 |     67.67 |      88.28 |
| 24h       |     17.74 |       82.26 |  3629.79 |    3629.49 | 3,556.23 – 3,704.26 | 3,538.62 – 3,722.69 |     87.99 |     113.70 |

**How far to trust each row** (computed from the out-of-sample folds in sections 2–5, not from this forecast):

| Horizon   | Price distribution / intervals                               | 90/95% PI coverage       | P(up) / P(down)                                                                     | Barrier probs vs vol-only baseline   |
|:----------|:-------------------------------------------------------------|:-------------------------|:------------------------------------------------------------------------------------|:-------------------------------------|
| 5m        | better than random walk (+2.5%, p=0.000)                     | 89.8 / 95.2 (calibrated) | no edge (-0.9 pp vs always-down)                                                    | +5.7% Brier skill                    |
| 15m       | better than random walk (+2.3%, p=0.000)                     | 90.2 / 95.1 (calibrated) | no edge (+0.2 pp vs always-down)                                                    | +10.8% Brier skill                   |
| 30m       | better than random walk (+2.1%, p=0.000)                     | 90.0 / 95.3 (calibrated) | no edge (+0.1 pp vs always-down)                                                    | +11.8% Brier skill                   |
| 60m       | better than random walk (+1.9%, p=0.000)                     | 90.8 / 95.4 (calibrated) | no edge (-1.3 pp vs always-down)                                                    | +9.5% Brier skill                    |
| 4h        | not significantly different from random walk (-0.2%, p=0.57) | 90.3 / 95.3 (calibrated) | no edge (-4.4 pp vs always-down); poorly calibrated (ECE 6.3%), read P(up) as ~50%  | -2.6% Brier skill                    |
| 12h       | not significantly different from random walk (-0.7%, p=0.17) | 89.6 / 94.7 (calibrated) | no edge (-6.2 pp vs always-down); poorly calibrated (ECE 10.8%), read P(up) as ~50% | -3.1% Brier skill                    |
| 24h       | worse than random walk (-4.8%, p=0.004)                      | 88.9 / 94.1 (calibrated) | no edge (-5.1 pp vs always-down); poorly calibrated (ECE 14.5%), read P(up) as ~50% | -2.3% Brier skill                    |

Forecast data: fresh MT5 pull at 2026-12-21T10:21:31 UTC, latest closed M15 bar 2026-12-21 10:15:00 UTC. The final models were refit on this pull (66,064 samples); calibration and stack weights come from its most recent validation block:

| fold   | split   |     n | start_utc           | end_utc             |
|:-------|:--------|------:|:--------------------|:--------------------|
| final  | IS      | 60636 | 2024-03-06 12:30:00 | 2026-09-29 12:30:00 |
| final  | VAL     |  5285 | 2026-09-30 17:15:00 | 2026-12-21 10:00:00 |
| final  | LATEST  |     1 | 2026-12-21 10:15:00 | 2026-12-21 10:15:00 |

The walk-forward validation in sections 2–5 uses the snapshot described in section 0.

**First-passage barrier probabilities** (M1 intrabar, $0.50 spread): `+$15 before −$10` / `−$10 before +$15` / `neither within horizon`.

| Horizon   |   P(+$15 first) % |   P(−$10 first) % |   P(neither) % |
|:----------|------------------:|------------------:|---------------:|
| 5m        |               0.0 |               0.1 |           99.9 |
| 15m       |               0.5 |               4.4 |           95.1 |
| 30m       |               2.0 |              10.9 |           87.1 |
| 60m       |               4.5 |              20.0 |           75.5 |
| 4h        |              29.6 |              65.6 |            4.8 |
| 12h       |              26.1 |              73.9 |            0.0 |
| 24h       |              32.3 |              67.4 |            0.4 |

**Track record of this ensemble on unseen data** (mean of the OOS folds, same horizons):

| Horizon   |   DirAcc % |   Up-rate % |   Brier (dir) |   ECE dir % |   PIC90 % |   PIC95 % |   CRPS skill vs RW % |   Barrier Brier |   Barrier ECE % |
|:----------|-----------:|------------:|--------------:|------------:|----------:|----------:|---------------------:|----------------:|----------------:|
| 5m        |      49.67 |       49.39 |          0.25 |        1.91 |     89.81 |     95.19 |                 2.45 |            0.06 |            1.05 |
| 15m       |      51.25 |       48.98 |          0.25 |        1.28 |     90.22 |     95.13 |                 2.35 |            0.20 |            1.83 |
| 30m       |      51.85 |       48.22 |          0.25 |        0.84 |     90.02 |     95.26 |                 2.13 |            0.37 |            2.71 |
| 60m       |      50.90 |       47.82 |          0.25 |        2.43 |     90.81 |     95.44 |                 1.90 |            0.54 |            2.48 |
| 4h        |      49.88 |       45.73 |          0.25 |        6.30 |     90.31 |     95.34 |                -0.16 |            0.56 |            6.36 |
| 12h       |      47.60 |       46.15 |          0.26 |       10.83 |     89.58 |     94.71 |                -0.73 |            0.47 |            6.83 |
| 24h       |      49.70 |       45.23 |          0.27 |       14.50 |     88.87 |     94.11 |                -4.75 |            0.47 |            4.51 |

## 2. Out-of-sample comparison at the primary horizon (15m)

Mean over the OOS folds. RW-EWMA (zero drift, EWMA volatility) and GARCH(1,1)-t are the benchmarks every model must beat. CRPS skill > 0 means a better full predictive distribution than RW-EWMA. DM p-values: pooled OOS, Newey-West HAC, HLN correction; a small p with negative stat means the model's loss is significantly lower than RW-EWMA's.

| model         | family   |   MAE_usd |   RMSE_usd |   DirAcc_pct |   PIC90_pct |   PIC95_pct |   Brier_dir |   LogLoss_dir |   ECE_dir_pct |   NLL_bps |   CRPS_bps |   CRPS_skill_vs_RW_pct |   Brier_bar |   LogLoss_bar |   ECE_bar_pct |   DM_SE_p |   DM_CRPS_stat |   DM_CRPS_p |
|:--------------|:---------|----------:|-----------:|-------------:|------------:|------------:|------------:|--------------:|--------------:|----------:|-----------:|-----------------------:|------------:|--------------:|--------------:|----------:|---------------:|------------:|
| RW-EWMA       | BENCH    |     4.414 |      6.536 |       48.978 |      89.820 |      94.998 |       0.250 |         0.693 |         1.022 |     4.029 |      7.866 |                  0.000 |       0.227 |         0.445 |         4.049 |   nan     |        nan     |     nan     |
| GARCH-t       | BENCH    |     4.414 |      6.536 |       48.978 |      90.514 |      95.289 |       0.250 |         0.693 |         1.022 |     4.008 |      7.818 |                  0.614 |       0.218 |         0.423 |         4.186 |   nan     |         -4.209 |       0.000 |
| XGBoost       | ML       |     4.417 |      6.537 |       48.895 |      90.609 |      95.244 |       0.250 |         0.693 |         1.747 |     3.960 |      7.689 |                  2.257 |       0.202 |         0.388 |         1.472 |     0.892 |        -17.315 |       0.000 |
| LightGBM      | ML       |     4.416 |      6.537 |       48.985 |      94.191 |      98.448 |       0.250 |         0.693 |         1.460 |     3.975 |      7.711 |                  1.978 |       0.201 |         0.385 |         1.653 |     0.618 |        -14.550 |       0.000 |
| CatBoost      | ML       |     4.443 |      6.574 |       49.602 |      90.785 |      95.591 |       0.250 |         0.693 |         1.368 |     3.965 |      7.733 |                  1.690 |       0.203 |         0.390 |         1.398 |     0.002 |         -8.594 |       0.000 |
| RandomForest  | ML       |     4.425 |      6.544 |       50.322 |      90.470 |      95.396 |       0.250 |         0.693 |         1.249 |     4.031 |      7.878 |                 -0.152 |       0.209 |         0.403 |         2.080 |     0.002 |          1.931 |       0.054 |
| GPR           | ML       |     4.595 |      6.780 |       50.302 |      89.852 |      95.030 |       0.250 |         0.693 |         1.259 |     4.059 |      8.159 |                 -3.728 |     nan     |       nan     |       nan     |     0.000 |         10.225 |       0.000 |
| ESN           | ML       |     4.421 |      6.542 |       49.481 |      92.936 |      97.780 |       0.250 |         0.693 |         1.011 |     4.003 |      7.766 |                  1.274 |       0.209 |         0.403 |         1.809 |     0.055 |         -9.462 |       0.000 |
| LSTM-t        | DL       |     4.423 |      6.545 |       49.850 |      90.394 |      95.162 |       0.250 |         0.694 |         1.781 |     3.980 |      7.741 |                  1.589 |       0.212 |         0.405 |         2.663 |     0.001 |        -13.117 |       0.000 |
| GRU-t         | DL       |     4.420 |      6.541 |       50.092 |      90.148 |      95.099 |       0.250 |         0.693 |         1.388 |     3.977 |      7.732 |                  1.710 |       0.207 |         0.399 |         2.158 |     0.108 |        -13.917 |       0.000 |
| TCN-t         | DL       |     4.415 |      6.538 |       51.238 |      89.732 |      94.992 |       0.250 |         0.693 |         0.978 |     3.969 |      7.708 |                  2.016 |       0.208 |         0.400 |         1.732 |     0.462 |        -16.052 |       0.000 |
| Transformer-t | DL       |     4.417 |      6.541 |       49.888 |      90.451 |      95.200 |       0.250 |         0.693 |         1.396 |     3.974 |      7.721 |                  1.845 |       0.206 |         0.397 |         1.768 |     0.063 |        -14.195 |       0.000 |
| GRU-MDN       | DL       |     4.419 |      6.542 |       50.761 |      90.192 |      94.973 |       0.250 |         0.693 |         1.253 |     3.986 |      7.737 |                  1.643 |       0.207 |         0.399 |         1.735 |     0.028 |        -12.147 |       0.000 |
| Stack-ML      | ENSEMBLE |     4.418 |      6.537 |       50.169 |      90.186 |      95.112 |       0.250 |         0.693 |         1.158 |     3.949 |      7.685 |                  2.303 |       0.202 |         0.386 |         1.931 |     0.708 |        -17.861 |       0.000 |
| Stack-DL      | ENSEMBLE |     4.415 |      6.537 |       50.945 |      90.104 |      95.181 |       0.250 |         0.693 |         1.377 |     3.969 |      7.706 |                  2.032 |       0.206 |         0.396 |         2.222 |     0.519 |        -16.843 |       0.000 |
| Stack-ML+DL   | ENSEMBLE |     4.416 |      6.536 |       51.251 |      90.224 |      95.131 |       0.250 |         0.693 |         1.280 |     3.949 |      7.682 |                  2.346 |       0.203 |         0.386 |         1.829 |     0.904 |        -18.100 |       0.000 |

## 3. All horizons — out-of-sample

### 3a. Directional accuracy (%) — OOS

RW-EWMA / GARCH rows equal the share of up-moves (the always-up baseline); the last row is the better of always-up and always-down for each test period, picked with hindsight, so it is a demanding bar for a directional model.

| model                  |    5m |   15m |   30m |   60m |    4h |   12h |   24h |
|:-----------------------|------:|------:|------:|------:|------:|------:|------:|
| RW-EWMA                | 49.39 | 48.98 | 48.22 | 47.82 | 45.73 | 46.15 | 45.23 |
| GARCH-t                | 49.39 | 48.98 | 48.22 | 47.82 | 45.73 | 46.15 | 45.23 |
| XGBoost                | 50.06 | 48.90 | 51.06 | 50.37 | 50.35 | 49.25 | 49.88 |
| LightGBM               | 50.02 | 48.98 | 50.53 | 50.37 | 50.07 | 49.30 | 46.72 |
| CatBoost               | 49.52 | 49.60 | 50.20 | 49.35 | 50.75 | 49.88 | 54.98 |
| RandomForest           | 50.23 | 50.32 | 51.00 | 51.66 | 53.69 | 48.51 | 49.39 |
| GPR                    | 50.27 | 50.30 | 51.00 | 50.52 | 48.74 | 48.45 | 53.83 |
| ESN                    | 50.55 | 49.48 | 50.65 | 51.04 | 51.73 | 47.60 | 48.68 |
| LSTM-t                 | 49.23 | 49.85 | 50.36 | 49.49 | 50.79 | 46.95 | 46.93 |
| GRU-t                  | 49.24 | 50.09 | 50.81 | 50.95 | 52.08 | 48.97 | 55.03 |
| TCN-t                  | 50.21 | 51.24 | 49.94 | 49.83 | 48.45 | 47.75 | 48.30 |
| Transformer-t          | 50.40 | 49.89 | 50.48 | 51.86 | 48.16 | 46.78 | 47.72 |
| GRU-MDN                | 50.06 | 50.76 | 49.91 | 50.17 | 46.37 | 46.70 | 47.66 |
| Stack-ML               | 49.73 | 50.17 | 52.22 | 50.67 | 52.31 | 48.53 | 51.23 |
| Stack-DL               | 49.53 | 50.95 | 50.82 | 50.62 | 49.44 | 46.94 | 47.46 |
| Stack-ML+DL            | 49.67 | 51.25 | 51.85 | 50.90 | 49.88 | 47.60 | 49.70 |
| Best constant baseline | 50.61 | 51.02 | 51.78 | 52.18 | 54.27 | 53.85 | 54.77 |

### 3b. CRPS skill vs RW-EWMA (%) — OOS (higher is better)

| model         |    5m |   15m |   30m |   60m |    4h |   12h |   24h |
|:--------------|------:|------:|------:|------:|------:|------:|------:|
| RW-EWMA       |  0.00 |  0.00 |  0.00 |  0.00 |  0.00 |  0.00 |  0.00 |
| GARCH-t       |  0.76 |  0.61 |  0.22 | -0.24 | -1.40 | -1.51 | -0.70 |
| XGBoost       |  2.30 |  2.26 |  1.97 |  1.60 | -0.50 | -1.48 | -2.26 |
| LightGBM      |  2.10 |  1.98 |  1.82 |  1.39 | -0.88 | -2.51 | -3.00 |
| CatBoost      |  2.01 |  1.69 |  1.39 |  1.22 | -2.13 | -2.34 | -3.03 |
| RandomForest  | -0.19 | -0.15 | -0.39 | -0.72 | -2.53 | -6.05 | -8.82 |
| GPR           | -4.54 | -3.73 | -0.47 | -0.92 | -2.53 | -1.47 | -2.83 |
| ESN           |  1.33 |  1.27 |  0.80 |  0.11 | -2.64 | -5.51 | -6.70 |
| LSTM-t        |  1.74 |  1.59 |  1.22 |  0.60 | -0.36 | -1.25 | -2.63 |
| GRU-t         |  1.68 |  1.71 |  1.23 |  0.67 | -0.64 | -4.76 | -8.67 |
| TCN-t         |  1.97 |  2.02 |  1.61 |  1.26 | -0.25 | -2.58 | -5.16 |
| Transformer-t |  1.80 |  1.84 |  1.52 |  1.14 | -0.14 | -0.87 | -2.46 |
| GRU-MDN       |  1.57 |  1.64 |  0.92 |  0.68 | -0.24 | -1.53 | -4.00 |
| Stack-ML      |  2.44 |  2.30 |  2.10 |  1.88 | -0.61 | -1.41 | -3.66 |
| Stack-DL      |  2.05 |  2.03 |  1.62 |  1.17 |  0.19 | -1.38 | -5.74 |
| Stack-ML+DL   |  2.45 |  2.35 |  2.13 |  1.90 | -0.16 | -0.73 | -4.75 |

### 3c. 90% / 95% prediction-interval coverage (%) — OOS (targets 90 / 95)

| model         | 5m          | 15m         | 30m         | 60m         | 4h          | 12h         | 24h         |
|:--------------|:------------|:------------|:------------|:------------|:------------|:------------|:------------|
| RW-EWMA       | 89.4 / 95.0 | 89.8 / 95.0 | 89.9 / 95.2 | 90.0 / 95.1 | 89.6 / 95.2 | 90.3 / 95.3 | 90.0 / 94.8 |
| GARCH-t       | 90.4 / 95.6 | 90.5 / 95.3 | 90.6 / 95.5 | 90.7 / 95.5 | 90.6 / 95.3 | 91.7 / 95.5 | 91.9 / 95.6 |
| XGBoost       | 90.6 / 95.7 | 90.6 / 95.2 | 90.8 / 95.8 | 90.5 / 95.3 | 90.4 / 95.2 | 90.9 / 94.9 | 92.2 / 95.6 |
| LightGBM      | 94.4 / 98.6 | 94.2 / 98.4 | 94.2 / 98.3 | 94.2 / 98.3 | 94.4 / 98.3 | 95.0 / 98.5 | 94.2 / 98.8 |
| CatBoost      | 90.9 / 96.0 | 90.8 / 95.6 | 90.9 / 95.7 | 91.3 / 95.7 | 90.1 / 94.8 | 91.1 / 95.2 | 92.2 / 95.8 |
| RandomForest  | 90.6 / 95.5 | 90.5 / 95.4 | 90.6 / 95.5 | 90.4 / 95.4 | 90.4 / 95.6 | 90.2 / 95.2 | 90.3 / 94.4 |
| GPR           | 89.5 / 95.2 | 89.9 / 95.0 | 89.7 / 95.3 | 89.7 / 95.1 | 89.5 / 95.1 | 90.3 / 95.2 | 89.8 / 94.7 |
| ESN           | 93.0 / 97.9 | 92.9 / 97.8 | 92.5 / 97.6 | 92.2 / 97.1 | 91.2 / 96.7 | 92.5 / 98.1 | 94.2 / 98.7 |
| LSTM-t        | 90.3 / 95.4 | 90.4 / 95.2 | 90.4 / 95.3 | 90.2 / 95.0 | 89.7 / 94.8 | 89.7 / 94.7 | 89.4 / 94.8 |
| GRU-t         | 89.8 / 95.2 | 90.1 / 95.1 | 89.9 / 95.0 | 89.8 / 94.7 | 88.6 / 93.9 | 86.5 / 93.0 | 86.4 / 91.8 |
| TCN-t         | 89.3 / 94.8 | 89.7 / 95.0 | 89.2 / 94.7 | 89.5 / 94.6 | 88.9 / 94.3 | 87.8 / 93.9 | 87.1 / 92.6 |
| Transformer-t | 90.3 / 95.3 | 90.5 / 95.2 | 90.2 / 95.3 | 90.6 / 95.1 | 89.6 / 94.7 | 88.7 / 94.5 | 88.1 / 94.5 |
| GRU-MDN       | 90.2 / 95.1 | 90.2 / 95.0 | 90.6 / 95.5 | 90.4 / 95.2 | 89.7 / 94.7 | 90.0 / 94.9 | 89.6 / 95.7 |
| Stack-ML      | 89.7 / 95.1 | 90.2 / 95.1 | 90.0 / 95.3 | 90.8 / 95.4 | 90.3 / 95.3 | 89.4 / 94.4 | 88.8 / 94.3 |
| Stack-DL      | 89.7 / 95.3 | 90.1 / 95.2 | 89.7 / 95.1 | 90.2 / 95.0 | 89.1 / 94.5 | 87.6 / 93.9 | 86.6 / 92.5 |
| Stack-ML+DL   | 89.8 / 95.2 | 90.2 / 95.1 | 90.0 / 95.3 | 90.8 / 95.4 | 90.3 / 95.3 | 89.6 / 94.7 | 88.9 / 94.1 |

### 3d. Directional calibration error ECE (%) — OOS

| model         |   5m |   15m |   30m |   60m |   4h |   12h |   24h |
|:--------------|-----:|------:|------:|------:|-----:|------:|------:|
| RW-EWMA       | 0.61 |  1.02 |  1.78 |  2.18 | 4.27 |  4.22 |  4.98 |
| GARCH-t       | 0.61 |  1.02 |  1.78 |  2.18 | 4.27 |  4.22 |  4.98 |
| XGBoost       | 1.03 |  1.75 |  1.22 |  1.45 | 5.15 |  7.31 |  8.68 |
| LightGBM      | 0.90 |  1.46 |  0.74 |  1.81 | 5.31 |  8.70 | 10.36 |
| CatBoost      | 0.96 |  1.37 |  1.60 |  2.76 | 3.68 |  5.70 |  7.24 |
| RandomForest  | 0.84 |  1.25 |  1.11 |  1.56 | 4.24 |  6.03 |  7.80 |
| GPR           | 0.74 |  1.26 |  1.27 |  1.78 | 4.33 |  4.96 |  6.67 |
| ESN           | 0.82 |  1.01 |  1.66 |  2.16 | 3.94 |  6.69 |  9.44 |
| LSTM-t        | 1.78 |  1.78 |  1.05 |  2.42 | 4.77 |  6.68 |  8.32 |
| GRU-t         | 1.27 |  1.39 |  1.16 |  1.95 | 3.87 |  6.20 |  5.81 |
| TCN-t         | 1.20 |  0.98 |  1.88 |  1.67 | 5.07 |  6.30 |  7.05 |
| Transformer-t | 0.86 |  1.40 |  1.04 |  0.97 | 5.20 |  7.60 |  8.73 |
| GRU-MDN       | 1.40 |  1.25 |  1.89 |  2.20 | 6.37 |  6.74 |  8.63 |
| Stack-ML      | 1.56 |  1.16 |  0.65 |  1.73 | 4.80 |  9.82 | 11.12 |
| Stack-DL      | 1.75 |  1.38 |  1.43 |  1.91 | 5.23 |  7.47 | 10.58 |
| Stack-ML+DL   | 1.91 |  1.28 |  0.84 |  2.43 | 6.30 | 10.83 | 14.50 |

### 3e. Barrier-probability Brier skill vs RW-EWMA volatility-logit (%) — OOS

| model         |     5m |    15m |    30m |    60m |     4h |    12h |    24h |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| RW-EWMA       |   0.00 |   0.00 |   0.00 |   0.00 |   0.00 |   0.00 |   0.00 |
| GARCH-t       |  -0.56 |   3.90 |   3.71 |   2.50 |   0.78 |  -3.72 |  -1.45 |
| XGBoost       |   3.95 |  10.89 |  12.36 |   9.89 |   1.35 |  -6.79 |  -6.47 |
| LightGBM      |   5.27 |  11.43 |  12.56 |  10.11 |   1.57 |  -6.58 |  -7.49 |
| CatBoost      |   3.79 |  10.44 |  11.93 |  10.08 |   2.39 |  -3.08 |  -5.65 |
| RandomForest  |   1.74 |   8.05 |   8.52 |   5.45 |   1.07 |   0.07 |  -0.80 |
| GPR           | nan    | nan    | nan    | nan    | nan    | nan    | nan    |
| ESN           |   2.77 |   8.06 |   7.70 |   4.82 |   1.53 | -11.72 | -18.97 |
| LSTM-t        |   1.99 |   6.89 |   7.92 |   6.57 |   2.24 |   0.22 |  -0.10 |
| GRU-t         |   2.33 |   8.90 |   9.09 |   6.77 |   1.51 |  -3.63 |  -4.33 |
| TCN-t         |   3.07 |   8.50 |   9.09 |   7.34 |  -1.29 |  -0.35 |  -0.19 |
| Transformer-t |   4.12 |   9.28 |   9.82 |   6.98 |  -4.77 |  -0.50 |  -0.06 |
| GRU-MDN       |   4.67 |   9.04 |   9.28 |   6.53 |  -1.48 |  -0.33 |  -0.06 |
| Stack-ML      |   6.40 |  11.17 |  12.40 |  10.39 |   0.34 |  -4.81 |  -5.46 |
| Stack-DL      |   2.27 |   9.11 |   9.42 |   7.03 |  -3.45 |  -0.34 |  -0.32 |
| Stack-ML+DL   |   5.72 |  10.85 |  11.80 |   9.55 |  -2.59 |  -3.13 |  -2.34 |

### 3f. Barrier ECE (top-label, %) — OOS

| model         |     5m |    15m |    30m |    60m |     4h |    12h |    24h |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| RW-EWMA       |   1.54 |   4.05 |   5.46 |   2.93 |   3.93 |   6.67 |   6.79 |
| GARCH-t       |   1.94 |   4.19 |   5.30 |   2.65 |   2.02 |   9.74 |   9.23 |
| XGBoost       |   1.12 |   1.47 |   2.17 |   2.43 |   4.19 |   6.42 |   6.53 |
| LightGBM      |   1.11 |   1.65 |   1.86 |   2.41 |   3.98 |   8.16 |   7.63 |
| CatBoost      |   1.19 |   1.40 |   2.16 |   2.01 |   3.48 |   2.72 |   5.77 |
| RandomForest  |   1.24 |   2.08 |   3.00 |   2.05 |   3.67 |   5.19 |   5.58 |
| GPR           | nan    | nan    | nan    | nan    | nan    | nan    | nan    |
| ESN           |   1.02 |   1.81 |   2.31 |   2.04 |   3.05 |   7.61 |  11.53 |
| LSTM-t        |   1.13 |   2.66 |   2.24 |   1.58 |   2.94 |   5.96 |   6.21 |
| GRU-t         |   1.50 |   2.16 |   2.58 |   2.01 |   4.61 |   4.76 |   6.06 |
| TCN-t         |   1.40 |   1.73 |   3.01 |   3.09 |   4.40 |   5.79 |   5.25 |
| Transformer-t |   1.09 |   1.77 |   2.56 |   3.74 |   5.11 |   5.34 |   5.25 |
| GRU-MDN       |   0.58 |   1.73 |   2.22 |   3.38 |   4.91 |   6.46 |   6.26 |
| Stack-ML      |   0.73 |   1.93 |   2.44 |   2.20 |   5.33 |   6.29 |   6.65 |
| Stack-DL      |   1.21 |   2.22 |   2.45 |   3.63 |   5.99 |   6.58 |   6.16 |
| Stack-ML+DL   |   1.05 |   1.83 |   2.71 |   2.48 |   6.36 |   6.83 |   4.51 |

### 3g. Diebold-Mariano p-value, CRPS vs RW-EWMA (sign: − model better, + model worse) — pooled OOS

| model         | 5m     | 15m    | 30m    | 60m    | 4h     |   12h |   24h |
|:--------------|:-------|:-------|:-------|:-------|:-------|------:|------:|
| RW-EWMA       |        |        |        |        |        |       |       |
| GARCH-t       | −0.000 | −0.000 | −0.188 | +0.240 | +0.000 | 0.000 | 0.133 |
| XGBoost       | −0.000 | −0.000 | −0.000 | −0.000 | +0.040 | 0.004 | 0.012 |
| LightGBM      | −0.000 | −0.000 | −0.000 | −0.000 | +0.020 | 0.000 | 0.001 |
| CatBoost      | −0.000 | −0.000 | −0.000 | −0.000 | +0.000 | 0.000 | 0.001 |
| RandomForest  | +0.013 | +0.054 | +0.000 | +0.000 | +0.000 | 0.000 | 0.000 |
| GPR           | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.006 | 0.001 |
| ESN           | −0.000 | −0.000 | −0.000 | −0.615 | +0.000 | 0.000 | 0.000 |
| LSTM-t        | −0.000 | −0.000 | −0.000 | −0.001 | +0.215 | 0.047 | 0.022 |
| GRU-t         | −0.000 | −0.000 | −0.000 | −0.000 | +0.075 | 0.000 | 0.000 |
| TCN-t         | −0.000 | −0.000 | −0.000 | −0.000 | +0.426 | 0.005 | 0.005 |
| Transformer-t | −0.000 | −0.000 | −0.000 | −0.000 | +0.636 | 0.158 | 0.023 |
| GRU-MDN       | −0.000 | −0.000 | −0.000 | −0.000 | +0.388 | 0.011 | 0.003 |
| Stack-ML      | −0.000 | −0.000 | −0.000 | −0.000 | +0.079 | 0.011 | 0.009 |
| Stack-DL      | −0.000 | −0.000 | −0.000 | −0.000 | −0.481 | 0.044 | 0.003 |
| Stack-ML+DL   | −0.000 | −0.000 | −0.000 | −0.000 | +0.574 | 0.171 | 0.004 |

### 3h. Diebold-Mariano p-value, CRPS of Stack-ML+DL vs each model (− ensemble better)

| model         | 5m     | 15m    | 30m    | 60m    | 4h     | 12h    | 24h    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| RW-EWMA       | −0.000 | −0.000 | −0.000 | −0.000 | +0.574 | +0.171 | +0.004 |
| GARCH-t       | −0.000 | −0.000 | −0.000 | −0.000 | −0.000 | −0.185 | +0.015 |
| XGBoost       | −0.006 | −0.119 | −0.012 | −0.001 | −0.066 | −0.051 | +0.043 |
| LightGBM      | −0.000 | −0.000 | −0.000 | −0.000 | −0.000 | −0.000 | +0.110 |
| CatBoost      | −0.000 | −0.000 | −0.000 | −0.000 | −0.000 | −0.000 | +0.112 |
| RandomForest  | −0.000 | −0.000 | −0.000 | −0.000 | −0.000 | −0.000 | −0.001 |
| GPR           | −0.000 | −0.000 | −0.000 | −0.000 | −0.000 | −0.210 | +0.160 |
| ESN           | −0.000 | −0.000 | −0.000 | −0.000 | −0.000 | −0.000 | −0.104 |
| LSTM-t        | −0.000 | −0.000 | −0.000 | −0.000 | −0.345 | −0.083 | +0.014 |
| GRU-t         | −0.000 | −0.000 | −0.000 | −0.000 | −0.064 | −0.000 | −0.000 |
| TCN-t         | −0.000 | −0.000 | −0.000 | −0.000 | −0.697 | −0.002 | −0.660 |
| Transformer-t | −0.000 | −0.000 | −0.000 | −0.000 | +0.925 | −0.735 | +0.025 |
| GRU-MDN       | −0.000 | −0.000 | −0.000 | −0.000 | −0.660 | −0.010 | +0.357 |
| Stack-ML      | −0.579 | −0.001 | −0.129 | −0.402 | −0.000 | −0.001 | +0.035 |
| Stack-DL      | −0.000 | −0.000 | −0.000 | −0.000 | +0.098 | −0.056 | −0.144 |

## 4. In-sample vs validation vs out-of-sample — overfitting check

Gaps are measured against RW-EWMA's own IS→OOS change, because the OOS period (2026) has a different volatility regime that moves every model's NLL/CRPS. Flags: DirAcc gap > 5 pp; NLL / CRPS / barrier log-loss excess deterioration > 5% of the benchmark level. VAL was used for early stopping and calibration, so VAL scores are mildly optimistic; OOS is the only clean estimate.

**Primary horizon (15m):**

| model         | horizon   |   DirAcc_IS |   DirAcc_VAL |   DirAcc_OOS |   DA_gap_IS_minus_OOS_pp |   NLL_IS |   NLL_OOS |   NLL_excess_gap_vs_bench |   CRPS_excess_ratio_vs_bench |   BarLL_excess_gap_vs_bench | overfit_flags   |
|:--------------|:----------|------------:|-------------:|-------------:|-------------------------:|---------:|----------:|--------------------------:|-----------------------------:|----------------------------:|:----------------|
| RW-EWMA       | 15m       |      51.471 |       50.041 |       48.978 |                    2.493 |    3.696 |     4.029 |                     0.000 |                        0.000 |                       0.000 |                 |
| GARCH-t       | 15m       |      51.471 |       50.041 |       48.978 |                    2.493 |    3.670 |     4.008 |                     0.004 |                        0.002 |                      -0.019 |                 |
| XGBoost       | 15m       |      50.418 |       50.303 |       48.895 |                    1.523 |    3.596 |     3.960 |                     0.031 |                        0.013 |                       0.027 | Barrier         |
| LightGBM      | 15m       |      50.403 |       50.805 |       48.985 |                    1.418 |    3.604 |     3.975 |                     0.038 |                        0.015 |                       0.027 | Barrier         |
| CatBoost      | 15m       |      48.597 |       50.481 |       49.602 |                   -1.005 |    3.595 |     3.965 |                     0.038 |                        0.033 |                       0.029 | Barrier         |
| RandomForest  | 15m       |      48.591 |       50.971 |       50.322 |                   -1.731 |    3.695 |     4.031 |                     0.003 |                        0.005 |                       0.024 | Barrier         |
| GPR           | 15m       |      50.655 |       50.882 |       50.302 |                    0.353 |    3.714 |     4.059 |                     0.013 |                        0.011 |                     nan     |                 |
| ESN           | 15m       |      48.164 |       50.525 |       49.481 |                   -1.317 |    3.646 |     4.003 |                     0.025 |                        0.009 |                       0.022 |                 |
| LSTM-t        | 15m       |      50.745 |       50.907 |       49.850 |                    0.895 |    3.628 |     3.980 |                     0.019 |                        0.007 |                      -0.003 |                 |
| GRU-t         | 15m       |      51.566 |       50.092 |       50.092 |                    1.474 |    3.624 |     3.977 |                     0.020 |                        0.006 |                       0.006 |                 |
| TCN-t         | 15m       |      51.369 |       51.009 |       51.238 |                    0.131 |    3.620 |     3.969 |                     0.016 |                        0.005 |                       0.013 |                 |
| Transformer-t | 15m       |      50.928 |       50.385 |       49.888 |                    1.039 |    3.625 |     3.974 |                     0.016 |                        0.004 |                       0.005 |                 |
| GRU-MDN       | 15m       |      50.424 |       50.894 |       50.761 |                   -0.336 |    3.635 |     3.986 |                     0.018 |                        0.004 |                      -0.006 |                 |
| Stack-ML      | 15m       |      46.882 |       51.448 |       50.169 |                   -3.286 |    3.576 |     3.949 |                     0.040 |                        0.018 |                       0.018 |                 |
| Stack-DL      | 15m       |      51.147 |       51.315 |       50.945 |                    0.202 |    3.620 |     3.969 |                     0.016 |                        0.005 |                       0.011 |                 |
| Stack-ML+DL   | 15m       |      49.072 |       51.945 |       51.251 |                   -2.179 |    3.577 |     3.949 |                     0.039 |                        0.017 |                       0.016 |                 |

**Flag count by model across all horizons:**

| model         |   horizons flagged (of 7) | details                                                                                                  |
|:--------------|--------------------------:|:---------------------------------------------------------------------------------------------------------|
| RW-EWMA       |                         3 | 4h:DirAcc; 12h:DirAcc; 24h:DirAcc                                                                        |
| GARCH-t       |                         3 | 4h:DirAcc; 12h:DirAcc; 24h:DirAcc                                                                        |
| XGBoost       |                         7 | 5m:Barrier; 15m:Barrier; 30m:Barrier; 60m:Barrier; 4h:Barrier; 12h:Barrier; 24h:Barrier                  |
| LightGBM      |                         7 | 5m:Barrier; 15m:Barrier; 30m:Barrier; 60m:Barrier; 4h:Barrier; 12h:CRPS,Barrier; 24h:DirAcc,CRPS,Barrier |
| CatBoost      |                         7 | 5m:Barrier; 15m:Barrier; 30m:Barrier; 60m:Barrier; 4h:Barrier; 12h:CRPS,Barrier; 24h:Barrier             |
| RandomForest  |                         7 | 5m:Barrier; 15m:Barrier; 30m:Barrier; 60m:Barrier; 4h:CRPS,Barrier; 12h:CRPS,Barrier; 24h:CRPS,Barrier   |
| GPR           |                         0 |                                                                                                          |
| ESN           |                         6 | 5m:Barrier; 30m:Barrier; 60m:Barrier; 4h:CRPS,Barrier; 12h:CRPS,Barrier; 24h:CRPS,Barrier                |
| LSTM-t        |                         4 | 60m:Barrier; 4h:Barrier; 12h:DirAcc,CRPS,Barrier; 24h:DirAcc,CRPS                                        |
| GRU-t         |                         5 | 30m:Barrier; 60m:Barrier; 4h:Barrier; 12h:CRPS; 24h:CRPS,Barrier                                         |
| TCN-t         |                         5 | 30m:Barrier; 60m:Barrier; 4h:Barrier; 12h:CRPS,Barrier; 24h:CRPS                                         |
| Transformer-t |                         4 | 60m:Barrier; 4h:Barrier; 12h:Barrier; 24h:CRPS                                                           |
| GRU-MDN       |                         5 | 30m:Barrier; 60m:Barrier; 4h:DirAcc,Barrier; 12h:DirAcc,Barrier; 24h:DirAcc,CRPS                         |
| Stack-ML      |                         6 | 5m:Barrier; 30m:Barrier; 60m:Barrier; 4h:CRPS; 12h:CRPS; 24h:CRPS,Barrier                                |
| Stack-DL      |                         5 | 30m:Barrier; 60m:Barrier; 4h:Barrier; 12h:CRPS,Barrier; 24h:CRPS                                         |
| Stack-ML+DL   |                         6 | 5m:Barrier; 30m:Barrier; 60m:Barrier; 4h:Barrier; 12h:CRPS; 24h:CRPS,Barrier                             |

## 5. Fold-by-fold stability at 15m (OOS)

| model         |   CRPS_fold1 |   CRPS_fold2 |   CRPS_fold3 |   DirAcc_fold1 |   DirAcc_fold2 |   DirAcc_fold3 |
|:--------------|-------------:|-------------:|-------------:|---------------:|---------------:|---------------:|
| RW-EWMA       |        8.144 |        7.295 |        8.159 |         48.959 |         49.876 |         48.100 |
| GARCH-t       |        8.087 |        7.271 |        8.096 |         48.959 |         49.876 |         48.100 |
| XGBoost       |        7.934 |        7.140 |        7.991 |         48.423 |         50.162 |         48.100 |
| LightGBM      |        7.967 |        7.158 |        8.006 |         48.959 |         49.895 |         48.100 |
| CatBoost      |        7.966 |        7.153 |        8.080 |         49.303 |         49.685 |         49.819 |
| RandomForest  |        8.168 |        7.301 |        8.166 |         51.099 |         50.525 |         49.341 |
| GPR           |        8.377 |        7.440 |        8.661 |         49.933 |         49.494 |         51.480 |
| ESN           |        8.027 |        7.228 |        8.043 |         49.780 |         50.124 |         48.539 |
| LSTM-t        |        7.999 |        7.202 |        8.022 |         48.920 |         50.086 |         50.544 |
| GRU-t         |        7.987 |        7.191 |        8.017 |         49.111 |         49.876 |         51.289 |
| TCN-t         |        7.968 |        7.162 |        7.993 |         51.003 |         50.735 |         51.976 |
| Transformer-t |        7.981 |        7.170 |        8.012 |         48.882 |         49.456 |         51.327 |
| GRU-MDN       |        7.989 |        7.211 |        8.011 |         50.411 |         50.411 |         51.461 |
| Stack-ML      |        7.949 |        7.129 |        7.976 |         50.869 |         49.914 |         49.723 |
| Stack-DL      |        7.964 |        7.163 |        7.992 |         49.723 |         50.831 |         52.282 |
| Stack-ML+DL   |        7.941 |        7.130 |        7.974 |         50.850 |         50.621 |         52.282 |

## 6. Latest forecast by individual model (15m)

| model         | family   |   P_up_pct |   median_price |   PI90_low |   PI90_high |   PI95_low |   PI95_high |   VaR95_usd |   P_up_barrier_first_pct |   P_down_barrier_first_pct |   P_neither_pct |
|:--------------|:---------|-----------:|---------------:|-----------:|------------:|-----------:|------------:|------------:|-------------------------:|---------------------------:|----------------:|
| RW-EWMA       | BENCH    |      50.00 |        3644.22 |    3637.31 |     3651.15 |    3635.09 |     3653.37 |        6.91 |                     1.25 |                       5.84 |           92.92 |
| GARCH-t       | BENCH    |      50.00 |        3644.22 |    3637.99 |     3650.46 |    3636.12 |     3652.34 |        6.23 |                     0.76 |                       4.38 |           94.86 |
| XGBoost       | ML       |      50.00 |        3643.93 |    3637.54 |     3650.34 |    3635.84 |     3652.04 |        6.68 |                     0.42 |                       3.54 |           96.04 |
| LightGBM      | ML       |      49.99 |        3644.22 |    3636.51 |     3651.94 |    3632.94 |     3655.53 |        7.71 |                     0.44 |                       3.82 |           95.74 |
| CatBoost      | ML       |      51.70 |        3644.83 |    3638.60 |     3651.07 |    3636.96 |     3652.72 |        5.62 |                     0.62 |                       4.05 |           95.33 |
| RandomForest  | ML       |      50.33 |        3644.09 |    3636.04 |     3652.16 |    3633.52 |     3654.69 |        8.18 |                     0.57 |                       3.50 |           95.93 |
| GPR           | ML       |      49.01 |        3644.66 |    3637.72 |     3651.61 |    3635.51 |     3653.82 |        6.50 |                   nan    |                     nan    |          nan    |
| ESN           | ML       |      50.10 |        3644.26 |    3635.45 |     3653.10 |    3631.37 |     3657.20 |        8.77 |                     3.17 |                      11.33 |           85.50 |
| LSTM-t        | DL       |      48.71 |        3644.01 |    3636.58 |     3651.46 |    3634.42 |     3653.62 |        7.64 |                     1.25 |                       5.94 |           92.81 |
| GRU-t         | DL       |      48.81 |        3643.92 |    3636.61 |     3651.23 |    3634.50 |     3653.36 |        7.61 |                     1.63 |                       6.85 |           91.52 |
| TCN-t         | DL       |      50.00 |        3644.24 |    3637.22 |     3651.27 |    3635.13 |     3653.38 |        7.00 |                     1.69 |                       6.66 |           91.66 |
| Transformer-t | DL       |      50.00 |        3644.32 |    3637.95 |     3650.71 |    3636.08 |     3652.58 |        6.27 |                     1.20 |                       5.38 |           93.42 |
| GRU-MDN       | DL       |      50.00 |        3644.10 |    3636.69 |     3650.68 |    3634.60 |     3652.71 |        7.53 |                     1.85 |                       8.73 |           89.42 |
| Stack-ML      | ENSEMBLE |      50.14 |        3644.22 |    3637.83 |     3650.62 |    3636.16 |     3652.30 |        6.39 |                     0.51 |                       4.25 |           95.23 |
| Stack-DL      | ENSEMBLE |      48.77 |        3644.14 |    3637.37 |     3650.92 |    3635.53 |     3652.76 |        6.85 |                     1.29 |                       6.54 |           92.18 |
| Stack-ML+DL   | ENSEMBLE |      48.66 |        3644.22 |    3637.83 |     3650.62 |    3636.16 |     3652.30 |        6.39 |                     0.52 |                       4.40 |           95.08 |

## 7. Stack weights (Stack-ML+DL, final refit used for the forecast)

Mean weights: convex combination (non-negative, sum 1) fitted by least squares on validation; scale weights form the log-linear pool of predictive scales.

**Mean (location) weights**

| model         |    5m |   15m |   30m |   60m |    4h |   12h |   24h |
|:--------------|------:|------:|------:|------:|------:|------:|------:|
| CatBoost      | 0.197 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ESN           | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.248 |
| GPR           | 0.000 | 0.000 | 0.000 | 0.135 | 0.000 | 0.000 | 0.000 |
| GRU-MDN       | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.307 | 0.000 |
| GRU-t         | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| LSTM-t        | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| LightGBM      | 0.592 | 1.000 | 0.871 | 0.000 | 0.676 | 0.000 | 0.000 |
| RandomForest  | 0.000 | 0.000 | 0.000 | 0.199 | 0.000 | 0.000 | 0.000 |
| TCN-t         | 0.211 | 0.000 | 0.129 | 0.000 | 0.324 | 0.157 | 0.642 |
| Transformer-t | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| XGBoost       | 0.000 | 0.000 | 0.000 | 0.667 | 0.000 | 0.536 | 0.110 |

**Scale (volatility) weights**

| model         |    5m |   15m |   30m |   60m |    4h |   12h |   24h |
|:--------------|------:|------:|------:|------:|------:|------:|------:|
| CatBoost      | 0.256 | 0.000 | 0.000 | 0.000 | 0.001 | 0.000 | 0.000 |
| ESN           | 0.000 | 0.000 | 0.000 | 0.107 | 0.000 | 0.159 | 0.000 |
| GPR           | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| GRU-MDN       | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.161 | 0.001 |
| GRU-t         | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| LSTM-t        | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.080 | 0.000 |
| LightGBM      | 0.744 | 1.000 | 1.000 | 0.885 | 0.436 | 0.000 | 0.000 |
| RandomForest  | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| TCN-t         | 0.000 | 0.000 | 0.000 | 0.001 | 0.021 | 0.304 | 0.992 |
| Transformer-t | 0.000 | 0.000 | 0.000 | 0.006 | 0.540 | 0.297 | 0.005 |
| XGBoost       | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## 8. How to read these results

* **Direction is close to a coin flip.** Compare DirAcc with the best-constant row of table 3a, not with 50%. Directional Brier ≈ 0.250 and log-loss ≈ 0.693 (= ln 2) are the values of a 50/50 guess; no model moves them.
* **Long horizons (4h–24h):** the ensemble's P(up) is poorly calibrated out of sample and its CRPS is no better, or worse, than the random walk's. The models' drift learnt on 2024–25 data does not carry into the 2026 test period. These rows are reported, not tuned away: changing the method after seeing the OOS results would invalidate them.
* **Where the models do add value is the shape of the distribution** — volatility timing (session, regime), tails, and interval width — which shows up in CRPS / NLL skill and calibrated PIC, and in barrier probabilities, which depend mostly on volatility.
* **Calibration is fit on VAL only** (scale and tail index of the predictive distribution, Platt for P(up), multinomial scaling for barriers) and applied unchanged to OOS.
* **Regime risk:** OOS covers Apr–Dec 2026, a high-volatility gold regime. Coverage and skill can drift if the regime changes.
* **Barrier probabilities assume** a long entered at the ask at the M15 close and M1-bar resolution; tick-level ordering inside a minute is unknown and resolved conservatively.

## 9. Fit times

| model         |   final |   final_live |   fold1 |   fold2 |   fold3 |
|:--------------|--------:|-------------:|--------:|--------:|--------:|
| RW-EWMA       |       1 |            2 |       1 |       1 |       1 |
| GARCH-t       |       7 |            6 |       4 |       5 |       6 |
| XGBoost       |     592 |          599 |     278 |     197 |     339 |
| LightGBM      |     142 |          273 |     107 |      61 |     167 |
| CatBoost      |     222 |          183 |     133 |     121 |     290 |
| RandomForest  |     135 |          118 |      53 |      65 |     140 |
| GPR           |     250 |          213 |     216 |     160 |     209 |
| ESN           |    1433 |          603 |     365 |     341 |    1137 |
| LSTM-t        |      28 |           50 |      29 |      39 |      99 |
| GRU-t         |      45 |           63 |      41 |      64 |     118 |
| TCN-t         |     107 |          169 |      86 |     100 |     137 |
| Transformer-t |     542 |          274 |     185 |     167 |     154 |
| GRU-MDN       |      60 |           92 |      51 |      61 |      35 |