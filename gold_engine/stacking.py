"""Out-of-fold stacking of calibrated base-model forecasts.

The meta-learner is fitted on the validation block, where every base model's
prediction is out-of-sample (base models were trained on the training block
only), and is then applied to the test block. Per horizon:
  mean      : convex weights (>= 0, sum 1) on member means, least squares
  scale     : log-linear pool  log s = sum_m softmax(theta)_m log scale_m + b,
              with the Student-t tail index, fitted by validation NLL
  P(up)     : logistic regression on member logit P(up) (no intercept: no drift chasing)
  barriers  : multinomial logistic regression on member log-probabilities
              (average of members if a class is absent from validation)
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression

from .calibration import _logit, robust_scale
from .dists import TDist


def simplex_ls(A, y):
    """argmin ||A w - y||^2  s.t.  w >= 0, sum(w) = 1."""
    M = A.shape[1]
    sc = np.abs(y).mean() + 1e-12
    A, y = A / sc, y / sc
    res = optimize.minimize(lambda w: np.mean((A @ w - y) ** 2), np.full(M, 1.0 / M),
                            jac=lambda w: 2 * A.T @ (A @ w - y) / len(y), method="SLSQP",
                            bounds=[(0, 1)] * M, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    w = np.clip(res.x, 0, None)
    return w / w.sum()


class Stack:
    def __init__(self, names):
        self.names = names

    @staticmethod
    def _mats(members, k):
        mu = np.column_stack([m["dists"][k].mean() for m in members])
        ls = np.column_stack([np.log(robust_scale(m["dists"][k])) for m in members])
        pu = np.column_stack([_logit(m["p_up"][:, k]) for m in members])
        return mu, ls, pu

    @staticmethod
    def _bar(members, k):
        bars = [np.log(np.clip(m["bar"][:, k], 1e-6, 1)) for m in members if m["bar"] is not None]
        return np.hstack(bars) if bars else None

    def fit(self, members, Y, B):
        self.H = Y.shape[1]
        self.params = []
        for k in range(self.H):
            y = Y[:, k]
            ok = np.isfinite(y)
            mu, ls, pu = self._mats(members, k)
            w = simplex_ls(mu[ok], y[ok])
            m_hat = mu[ok] @ w
            M = ls.shape[1]

            def nll(p):
                th = np.exp(p[:M] - p[:M].max())
                v = th / th.sum()
                s = np.exp(ls[ok] @ v + p[M])
                nu = 2.05 + np.exp(p[M + 1])
                return -np.mean(stats.t.logpdf((y[ok] - m_hat) / s, nu) - np.log(s))

            res = optimize.minimize(nll, np.r_[np.zeros(M), 0.0, np.log(4.0)], method="L-BFGS-B")
            th = np.exp(res.x[:M] - res.x[:M].max())
            v = th / th.sum()
            nz = ok & (y != 0)
            lr_up = LogisticRegression(C=1.0, fit_intercept=False).fit(pu[nz], (y[nz] > 0).astype(int))
            Zb = self._bar(members, k)
            okb = B[:, k] >= 0
            lr_bar = None
            if Zb is not None and len(np.unique(B[okb, k])) == 3:
                lr_bar = LogisticRegression(C=0.5, max_iter=2000).fit(Zb[okb], B[okb, k])
            self.params.append({"w_mean": w, "w_scale": v, "b_scale": float(res.x[M]),
                                "nu": float(2.05 + np.exp(res.x[M + 1])), "lr_up": lr_up, "lr_bar": lr_bar})
        return self

    def predict(self, members):
        dists, pup, bars = [], [], []
        for k in range(self.H):
            p = self.params[k]
            mu, ls, pu = self._mats(members, k)
            dists.append(TDist(mu @ p["w_mean"], np.exp(ls @ p["w_scale"] + p["b_scale"]), p["nu"]))
            pup.append(p["lr_up"].predict_proba(pu)[:, 1])
            Zb = self._bar(members, k)
            if p["lr_bar"] is not None:
                bars.append(p["lr_bar"].predict_proba(Zb))
            else:   # a class absent from validation: fall back to the average of the members' calibrated probabilities
                mb = [m["bar"][:, k] for m in members if m["bar"] is not None]
                bars.append(np.mean(mb, 0) if mb else np.full((len(mu), 3), np.nan))
        return {"dists": dists, "p_up": np.column_stack(pup), "bar": np.stack(bars, 1)}

    def weights_table(self):
        rows = []
        for k, p in enumerate(self.params):
            for n, wm, ws in zip(self.names, p["w_mean"], p["w_scale"]):
                rows.append({"h": k, "model": n, "w_mean": float(wm), "w_scale": float(ws)})
        return rows
