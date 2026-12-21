"""Benchmarks and classical machine-learning models.

Every model returns, per horizon, a predictive distribution of the log-return
(TDist; nu is left at "Gaussian" and refitted on validation by calibration
when the model has no native tail parameter) and, where applicable, 3-class
first-passage barrier probabilities learnt directly from M1 path outcomes.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge

from . import config as C
from .dists import TDist

H = len(C.HORIZONS_MIN)
GAUSS_NU = 1e6
Z95 = stats.norm.ppf(0.95)


# ------------------------------------------------------------------ helpers
def _ok(D, idx, k):
    return idx[np.isfinite(D.Y[idx, k])]


def _okb(D, idx, k):
    return idx[D.B[idx, k] >= 0]


def prior_probs(b):
    cnt = np.bincount(b, minlength=3).astype(float) + 1.0
    return cnt / cnt.sum()


def classes_ok(btr, bva, min_count=10):
    c = np.bincount(btr, minlength=3)
    return (c >= min_count).all() and len(np.unique(bva)) >= 2


class _PriorClf:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


class LogitBarrier:
    """Multinomial logistic barrier model on a few scalar inputs (benchmarks)."""

    def fit(self, Z, b):
        self.prior = prior_probs(b)
        if len(np.unique(b)) < 3:
            self.m = None
            return self
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        self.m = LogisticRegression(C=1.0, max_iter=500).fit((Z - self.mu) / self.sd, b)
        return self

    def predict_proba(self, Z):
        if self.m is None:
            return np.tile(self.prior, (len(Z), 1))
        return self.m.predict_proba((Z - self.mu) / self.sd)


# ------------------------------------------------------------------ benchmarks
class RWEWMA:
    """Zero-drift random walk with EWMA volatility (half-life 1 trading day)."""
    name, family, has_barrier = "RW-EWMA", "BENCH", True

    def _sig(self, D, idx):
        return np.sqrt(D.ewma_var[idx][:, None] * (np.array(C.HORIZONS_MIN)[None, :] / 15.0))

    def fit(self, D, tr, va):
        S = self._sig(D, tr)
        self.bar = [LogitBarrier().fit(np.log(S[:, [k]])[D.B[tr, k] >= 0], D.B[_okb(D, tr, k), k]) for k in range(H)]
        return self

    def predict(self, D, idx):
        S = self._sig(D, idx)
        dists = [TDist(np.zeros(len(idx)), S[:, k], GAUSS_NU) for k in range(H)]
        bar = np.stack([self.bar[k].predict_proba(np.log(S[:, [k]])) for k in range(H)], 1)
        return {"dists": dists, "bar": bar}


class GARCHt:
    """GARCH(1,1) with Student-t innovations on M15 returns (arch package);
    multi-step variance aggregated analytically to each horizon."""
    name, family, has_barrier = "GARCH-t", "BENCH", True
    SC = 1000.0   # return scaling for numerical stability of the arch optimiser

    def fit(self, D, tr, va):
        from arch import arch_model

        r = D.r1[tr] * self.SC
        res = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off")
        self.omega, self.alpha, self.beta = (float(res.params[k]) for k in ("omega", "alpha[1]", "beta[1]"))
        self.nu = float(res.params["nu"])
        self.params = {"omega": self.omega, "alpha": self.alpha, "beta": self.beta, "nu": self.nu}
        # causal recursion with the train-fitted parameters: v_next[i] = variance of bar i+1 given returns <= i
        r_all = D.r1 * self.SC
        v = np.empty(len(r_all))
        prev = float(np.var(r))
        for i in range(len(r_all)):
            prev = self.omega + self.alpha * r_all[i] ** 2 + self.beta * prev
            v[i] = prev
        self.v_next = v
        S = self._sig(np.arange(len(r_all)))
        self.bar = [LogitBarrier().fit(np.log(S[_okb(D, tr, k), k:k + 1]), D.B[_okb(D, tr, k), k]) for k in range(H)]
        return self

    def _sig(self, idx):
        phi = self.alpha + self.beta
        integrated = phi >= 1 - 1e-6        # optimiser on the stationarity boundary (IGARCH)
        vbar = None if integrated else self.omega / (1 - phi)
        out = []
        for h in C.HORIZONS_MIN:
            n = h / 15.0
            v1 = self.v_next[idx]
            if n <= 1:
                tot = n * v1
            elif integrated:                 # E[sigma^2_{t+k}] = v1 + (k-1) omega  ->  sum over k = 1..n
                tot = n * v1 + self.omega * n * (n - 1) / 2
            else:
                tot = n * vbar + (v1 - vbar) * (1 - phi ** n) / (1 - phi)
            out.append(np.sqrt(np.maximum(tot, 1e-12)) / self.SC)
        return np.stack(out, 1)

    def predict(self, D, idx):
        S = self._sig(idx)
        dists = [TDist(np.zeros(len(idx)), S[:, k], self.nu) for k in range(H)]
        bar = np.stack([self.bar[k].predict_proba(np.log(S[:, k:k + 1])) for k in range(H)], 1)
        return {"dists": dists, "bar": bar}


# ------------------------------------------------------------------ gradient boosting
GB_COMMON = dict(learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.7)


class XGBModel:
    """XGBoost: squared-error mean model + multi-quantile (5/50/95%) model for
    the predictive spread + multiclass barrier classifier."""
    name, family, has_barrier = "XGBoost", "ML", True

    def fit(self, D, tr, va):
        import xgboost as xgb

        p = dict(n_estimators=2000, min_child_weight=50, reg_lambda=5.0, tree_method="hist",
                 n_jobs=C.N_THREADS, random_state=C.SEED, early_stopping_rounds=100, **GB_COMMON)
        self.sd = np.nanstd(D.Y[tr], 0)
        self.mean_m, self.q_m, self.clf = [], [], []
        for k in range(H):
            a, b = _ok(D, tr, k), _ok(D, va, k)
            ya, yb = D.Y[a, k] / self.sd[k], D.Y[b, k] / self.sd[k]
            self.mean_m.append(xgb.XGBRegressor(**p).fit(D.X[a], ya, eval_set=[(D.X[b], yb)], verbose=False))
            self.q_m.append(xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array([0.05, 0.5, 0.95]),
                                             **p).fit(D.X[a], ya, eval_set=[(D.X[b], yb)], verbose=False))
            a, b = _okb(D, tr, k), _okb(D, va, k)
            if classes_ok(D.B[a, k], D.B[b, k]):
                self.clf.append(xgb.XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", **p)
                                .fit(D.X[a], D.B[a, k], eval_set=[(D.X[b], D.B[b, k])], verbose=False))
            else:
                self.clf.append(_PriorClf(prior_probs(D.B[a, k])))
        return self

    def predict(self, D, idx):
        X = D.X[idx]
        dists, bar = [], []
        for k in range(H):
            mu = self.mean_m[k].predict(X) * self.sd[k]
            q = np.sort(self.q_m[k].predict(X), 1) * self.sd[k]
            s = np.maximum((q[:, 2] - q[:, 0]) / (2 * Z95), 1e-3 * self.sd[k])
            dists.append(TDist(mu, s, GAUSS_NU))
            bar.append(self.clf[k].predict_proba(X))
        return {"dists": dists, "bar": np.stack(bar, 1)}


class LGBMModel:
    """LightGBM: L2 mean model + log-variance (spread) model on log(r^2) +
    multiclass barrier classifier."""
    name, family, has_barrier = "LightGBM", "ML", True

    def fit(self, D, tr, va):
        import lightgbm as lgb

        p = dict(n_estimators=2000, num_leaves=15, min_child_samples=200, subsample_freq=1, reg_lambda=5.0,
                 n_jobs=C.N_THREADS, random_state=C.SEED, verbose=-1, learning_rate=0.03, subsample=0.8,
                 colsample_bytree=0.7)
        cb = [lgb.early_stopping(100, verbose=False)]
        self.sd = np.nanstd(D.Y[tr], 0)
        self.mean_m, self.var_m, self.clf = [], [], []
        for k in range(H):
            a, b = _ok(D, tr, k), _ok(D, va, k)
            ya, yb = D.Y[a, k] / self.sd[k], D.Y[b, k] / self.sd[k]
            self.mean_m.append(lgb.LGBMRegressor(**p).fit(D.X[a], ya, eval_set=[(D.X[b], yb)], callbacks=cb))
            la, lb = np.log(ya ** 2 + 1e-4), np.log(yb ** 2 + 1e-4)
            self.var_m.append(lgb.LGBMRegressor(**p).fit(D.X[a], la, eval_set=[(D.X[b], lb)], callbacks=cb))
            a, b = _okb(D, tr, k), _okb(D, va, k)
            if classes_ok(D.B[a, k], D.B[b, k]):
                self.clf.append(lgb.LGBMClassifier(objective="multiclass", **p)
                                .fit(D.X[a], D.B[a, k], eval_set=[(D.X[b], D.B[b, k])], callbacks=cb))
            else:
                self.clf.append(_PriorClf(prior_probs(D.B[a, k])))
        return self

    def predict(self, D, idx):
        X = D.X[idx]
        dists, bar = [], []
        for k in range(H):
            mu = self.mean_m[k].predict(X) * self.sd[k]
            s = np.exp(0.5 * self.var_m[k].predict(X)) * self.sd[k]   # scale bias is removed by calibration
            dists.append(TDist(mu, s, GAUSS_NU))
            bar.append(self.clf[k].predict_proba(X))
        return {"dists": dists, "bar": np.stack(bar, 1)}


class CatBoostModel:
    """CatBoost with RMSEWithUncertainty (predictive mean + data variance) and a
    MultiClass barrier classifier."""
    name, family, has_barrier = "CatBoost", "ML", True

    def fit(self, D, tr, va):
        from catboost import CatBoostClassifier, CatBoostRegressor

        p = dict(iterations=800, learning_rate=0.08, depth=5, l2_leaf_reg=5, border_count=64, od_type="Iter",
                 od_wait=80, use_best_model=True, thread_count=C.N_THREADS, random_seed=C.SEED, verbose=0)
        self.sd = np.nanstd(D.Y[tr], 0)
        self.reg, self.clf = [], []
        for k in range(H):
            a, b = _ok(D, tr, k), _ok(D, va, k)
            self.reg.append(CatBoostRegressor(loss_function="RMSEWithUncertainty", **p)
                            .fit(D.X[a], D.Y[a, k] / self.sd[k], eval_set=(D.X[b], D.Y[b, k] / self.sd[k])))
            a, b = _okb(D, tr, k), _okb(D, va, k)
            if classes_ok(D.B[a, k], D.B[b, k]):
                self.clf.append(CatBoostClassifier(loss_function="MultiClass", **p)
                                .fit(D.X[a], D.B[a, k], eval_set=(D.X[b], D.B[b, k])))
            else:
                self.clf.append(_PriorClf(prior_probs(D.B[a, k])))
        return self

    def predict(self, D, idx):
        X = D.X[idx]
        dists, bar = [], []
        for k in range(H):
            out = self.reg[k].predict(X, prediction_type="RMSEWithUncertainty")
            mu = out[:, 0] * self.sd[k]
            s = np.sqrt(np.maximum(out[:, 1], 1e-8)) * self.sd[k]
            dists.append(TDist(mu, s, GAUSS_NU))
            bar.append(self.clf[k].predict_proba(X))
        return {"dists": dists, "bar": np.stack(bar, 1)}


class RFModel:
    """Random forest (multi-output over all horizons). Predictive variance by the
    law of total variance over trees: Var = mean_t E_t[y^2|leaf] - (mean_t E_t[y|leaf])^2."""
    name, family, has_barrier = "RandomForest", "ML", True

    def fit(self, D, tr, va):
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        p = dict(n_estimators=150, min_samples_leaf=150, max_features=0.33, max_samples=0.5,
                 n_jobs=C.N_THREADS, random_state=C.SEED)
        a = tr[np.isfinite(D.Y[tr]).all(1)]
        self.sd = np.nanstd(D.Y[tr], 0)
        Ys = D.Y[a] / self.sd
        self.rf = RandomForestRegressor(**p).fit(D.X[a], Ys)
        leaves = self.rf.apply(D.X[a])
        self.lm, self.l2 = [], []
        for j, est in enumerate(self.rf.estimators_):
            n_nodes = est.tree_.node_count
            cnt = np.bincount(leaves[:, j], minlength=n_nodes).astype(float)
            cnt[cnt == 0] = 1
            m = np.stack([np.bincount(leaves[:, j], Ys[:, k], n_nodes) for k in range(H)], 1) / cnt[:, None]
            m2 = np.stack([np.bincount(leaves[:, j], Ys[:, k] ** 2, n_nodes) for k in range(H)], 1) / cnt[:, None]
            self.lm.append(m.astype(np.float32))
            self.l2.append(m2.astype(np.float32))
        ab = tr[(D.B[tr] >= 0).all(1)]
        self.clf = RandomForestClassifier(**p).fit(D.X[ab], D.B[ab])
        return self

    def predict(self, D, idx):
        X = D.X[idx]
        leaves = self.rf.apply(X)
        m = np.zeros((len(idx), H))
        m2 = np.zeros((len(idx), H))
        for j in range(leaves.shape[1]):
            m += self.lm[j][leaves[:, j]]
            m2 += self.l2[j][leaves[:, j]]
        m /= leaves.shape[1]
        m2 /= leaves.shape[1]
        var = np.maximum(m2 - m ** 2, 1e-6)
        probs = self.clf.predict_proba(X)
        dists, bar = [], []
        for k in range(H):
            dists.append(TDist(m[:, k] * self.sd[k], np.sqrt(var[:, k]) * self.sd[k], GAUSS_NU))
            P = np.zeros((len(idx), 3))
            P[:, self.clf.classes_[k].astype(int)] = probs[k]
            bar.append(P)
        return {"dists": dists, "bar": np.stack(bar, 1)}


GPR_FEATURES = ["log_rv_m1_15", "log_rv_m1_60", "log_rv_96", "rv_ratio_4_96", "r_lag0", "ret_4",
                "ema_8_21", "sin_hour", "cos_hour"]


class GPRModel:
    """Exact Gaussian process regression (ARD RBF + white noise) on a random
    subsample of the training block. The target is the return divided by the
    causal EWMA volatility for that horizon, so the GP's analytical predictive
    mean/std are rescaled by a known causal scale (heteroscedastic output)."""
    name, family, has_barrier = "GPR", "ML", False
    N_SUB = 1000

    def fit(self, D, tr, va):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

        self.cols = [D.cols.index(c) for c in GPR_FEATURES]
        self.mu_x = D.X[tr][:, self.cols].mean(0)
        self.sd_x = D.X[tr][:, self.cols].std(0) + 1e-9
        rng = np.random.default_rng(C.SEED)
        self.gps = []
        for k in range(H):
            a = _ok(D, tr, k)
            sub = np.sort(rng.choice(a, size=min(self.N_SUB, len(a)), replace=False))
            Xs = self._x(D, sub)
            z = D.Y[sub, k] / self._scale(D, sub, k)
            kern = ConstantKernel(1.0, (1e-3, 1e2)) * RBF(np.full(len(self.cols), 3.0), (0.1, 1e3)) \
                + WhiteKernel(1.0, (1e-3, 1e2))
            self.gps.append(GaussianProcessRegressor(kern, normalize_y=True, random_state=C.SEED).fit(Xs, z))
        return self

    def _x(self, D, idx):
        return np.clip((D.X[idx][:, self.cols] - self.mu_x) / self.sd_x, -6, 6)

    def _scale(self, D, idx, k):
        return np.sqrt(D.ewma_var[idx] * C.HORIZONS_MIN[k] / 15.0)

    def predict(self, D, idx):
        Xs = self._x(D, idx)
        dists = []
        for k in range(H):
            mu = np.empty(len(idx))
            sd = np.empty(len(idx))
            for s in range(0, len(idx), 4000):
                m_, s_ = self.gps[k].predict(Xs[s:s + 4000], return_std=True)
                mu[s:s + 4000], sd[s:s + 4000] = m_, s_
            sc = self._scale(D, idx, k)
            dists.append(TDist(mu * sc, sd * sc, GAUSS_NU))
        return {"dists": dists, "bar": None}


class ESNModel:
    """Classical echo state network (leaky reservoir, fixed random weights,
    spectral radius 0.9). The reservoir is driven causally through the whole
    M15 feature stream; only linear readouts are trained: ridge for the mean,
    ridge on log(r^2) for the spread, multinomial logistic for barriers."""
    name, family, has_barrier = "ESN", "ML", True
    N_RES, LEAK, RHO, IN_SCALE = 300, 0.3, 0.9, 0.4

    def _states(self, U):
        rng = np.random.default_rng(C.SEED)
        n, f = self.N_RES, U.shape[1]
        W = rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.1)
        W *= self.RHO / np.max(np.abs(np.linalg.eigvals(W)))
        Win = rng.uniform(-1, 1, size=(n, f)) * self.IN_SCALE
        bias = rng.uniform(-0.2, 0.2, size=n)
        S = np.zeros((len(U), n), dtype=np.float32)
        x = np.zeros(n)
        drive = U @ Win.T + bias
        for i in range(len(U)):
            x = (1 - self.LEAK) * x + self.LEAK * np.tanh(drive[i] + W @ x)
            S[i] = x
        return S

    def fit(self, D, tr, va):
        mu, sd = D.X[tr].mean(0), D.X[tr].std(0) + 1e-9
        U = np.clip((D.X - mu) / sd, -5, 5)
        S = self._states(U)
        self.Z = np.hstack([S, U]).astype(np.float32)      # causal: row i uses inputs <= i only
        self.zm, self.zs = self.Z[tr].mean(0), self.Z[tr].std(0) + 1e-6
        Zs = lambda idx: (self.Z[idx] - self.zm) / self.zs
        self.sd = np.nanstd(D.Y[tr], 0)
        self.mean_r, self.var_r, self.clf = [], [], []
        for k in range(H):
            a, b = _ok(D, tr, k), _ok(D, va, k)
            ya, yb = D.Y[a, k] / self.sd[k], D.Y[b, k] / self.sd[k]
            best = None
            for alpha in (10.0, 100.0, 1000.0, 10000.0):
                r = Ridge(alpha=alpha).fit(Zs(a), ya)
                mse = np.mean((r.predict(Zs(b)) - yb) ** 2)
                if best is None or mse < best[0]:
                    best = (mse, r)
            self.mean_r.append(best[1])
            self.var_r.append(Ridge(alpha=1000.0).fit(Zs(a), np.log(ya ** 2 + 1e-4)))
            a = _okb(D, tr, k)
            if classes_ok(D.B[a, k], D.B[_okb(D, va, k), k]):
                self.clf.append(LogisticRegression(C=0.05, max_iter=300).fit(Zs(a), D.B[a, k]))
            else:
                self.clf.append(_PriorClf(prior_probs(D.B[a, k])))
        return self

    def predict(self, D, idx):
        Z = (self.Z[idx] - self.zm) / self.zs
        dists, bar = [], []
        for k in range(H):
            mu = self.mean_r[k].predict(Z) * self.sd[k]
            s = np.exp(0.5 * self.var_r[k].predict(Z)) * self.sd[k]
            dists.append(TDist(mu, s, GAUSS_NU))
            bar.append(self.clf[k].predict_proba(Z))
        return {"dists": dists, "bar": np.stack(bar, 1)}
