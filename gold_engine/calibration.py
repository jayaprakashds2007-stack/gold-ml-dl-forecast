"""Post-hoc calibration, fitted on the validation block only, then applied
unchanged to in-sample, validation and out-of-sample predictions.

  distribution : MLE scale factor c (and tail index nu for models without a
                 native one) -> fixes over/under-dispersed intervals
  direction    : Platt scaling of P(up) (logistic on logit p, slope only, no intercept)
  barriers     : multinomial logistic "vector scaling" on log-probabilities
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, special, stats
from sklearn.linear_model import LogisticRegression

from .dists import TDist


def fit_dist_cal(dist, y, fit_nu: bool) -> dict:
    ok = np.isfinite(y)
    d, y = dist.take(ok), y[ok]
    if d.kind == "t":
        z = (y - d.mu) / d.s
        if fit_nu:
            def nll(p):
                c, nu = np.exp(p[0]), 2.05 + np.exp(p[1])
                return -np.mean(stats.t.logpdf(z / c, nu) - np.log(c))
            res = optimize.minimize(nll, x0=[0.0, np.log(4.0)], method="Nelder-Mead",
                                    options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 400})
            return {"c": float(np.exp(res.x[0])), "nu": float(2.05 + np.exp(res.x[1]))}
        f = lambda lc: -np.mean(stats.t.logpdf(z / np.exp(lc), d.nu) - lc)
    else:
        f = lambda lc: -np.mean(d.scaled(np.exp(lc)).logpdf(y))
    res = optimize.minimize_scalar(f, bounds=(-3, 3), method="bounded")
    return {"c": float(np.exp(res.x)), "nu": None}


def apply_dist_cal(dist, cal):
    return dist.scaled(cal["c"], cal["nu"])


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Platt:
    def fit(self, p, y):
        ok = np.isfinite(y) & (y != 0)
        x = _logit(p[ok])
        self.m = None
        if x.std() > 1e-7:
            # slope only: rescales the model's confidence without importing the validation period's drift
            self.m = LogisticRegression(C=100.0, fit_intercept=False).fit(x[:, None], (y[ok] > 0).astype(int))
        return self

    def transform(self, p):
        if self.m is None:
            return np.asarray(p, float)
        return self.m.predict_proba(_logit(p)[:, None])[:, 1]


class BarrierCal:
    def fit(self, P, b):
        ok = b >= 0
        self.m = None
        if P is not None and len(np.unique(b[ok])) == 3:
            self.m = LogisticRegression(C=1.0, max_iter=1000).fit(np.log(np.clip(P[ok], 1e-6, 1)), b[ok])
        return self

    def transform(self, P):
        if P is None or self.m is None:
            return P
        return self.m.predict_proba(np.log(np.clip(P, 1e-6, 1)))


def robust_scale(dist):
    n = len(dist.mu)
    return (dist.ppf(np.full(n, 0.75)) - dist.ppf(np.full(n, 0.25))) / 1.349
