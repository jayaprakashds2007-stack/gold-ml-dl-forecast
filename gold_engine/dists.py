"""Predictive distributions of log-returns (vectorised over samples).

Two families cover every model:
  TDist   location-scale Student-t (mu, s, nu)       - heteroscedastic heads, trees, GPR, ESN
  MixDist Gaussian mixture (w, mu, s) with K comps   - mixture-density network (skew / fat tails)
Both expose cdf, ppf, logpdf, crps (closed forms), lower-tail expected value
(for CVaR), mean/std, sampling and a scale transform used by calibration.
"""
from __future__ import annotations

import numpy as np
from scipy import special, stats


class TDist:
    kind = "t"

    def __init__(self, mu, s, nu):
        self.mu = np.asarray(mu, float)
        self.s = np.maximum(np.asarray(s, float), 1e-9)
        self.nu = np.broadcast_to(np.clip(np.asarray(nu, float), 2.05, 1e6), self.mu.shape).copy()

    def take(self, idx):
        return TDist(self.mu[idx], self.s[idx], self.nu[idx])

    def scaled(self, c, nu=None):
        return TDist(self.mu, self.s * c, self.nu if nu is None else nu)

    def cdf(self, x):
        return stats.t.cdf((x - self.mu) / self.s, self.nu)

    def ppf(self, q):
        return self.mu + self.s * stats.t.ppf(q, self.nu)

    def logpdf(self, y):
        return stats.t.logpdf((y - self.mu) / self.s, self.nu) - np.log(self.s)

    def crps(self, y):
        nu, z = self.nu, (y - self.mu) / self.s
        F = stats.t.cdf(z, nu)
        f = stats.t.pdf(z, nu)
        c3 = 2 * np.sqrt(nu) * np.exp(special.betaln(0.5, nu - 0.5) - 2 * special.betaln(0.5, nu / 2)) / (nu - 1)
        return self.s * (z * (2 * F - 1) + 2 * f * (nu + z ** 2) / (nu - 1) - c3)

    def lower_tail_mean(self, alpha):
        """E[X | X <= q_alpha]."""
        ta = stats.t.ppf(alpha, self.nu)
        return self.mu - self.s * (self.nu + ta ** 2) / (self.nu - 1) * stats.t.pdf(ta, self.nu) / alpha

    def mean(self):
        return self.mu

    def median(self):
        return self.mu

    def std(self):
        return self.s * np.sqrt(self.nu / (self.nu - 2))

    def sample(self, n, rng):
        return self.mu[..., None] + self.s[..., None] * rng.standard_t(self.nu[..., None], size=self.mu.shape + (n,))


def _A(m, v):
    sd = np.sqrt(v)
    z = m / sd
    return 2 * sd * stats.norm.pdf(z) + m * (2 * stats.norm.cdf(z) - 1)


class MixDist:
    kind = "mix"

    def __init__(self, w, mu, s):
        self.w = np.asarray(w, float)
        self.w = self.w / self.w.sum(-1, keepdims=True)
        self.mu = np.asarray(mu, float)
        self.s = np.maximum(np.asarray(s, float), 1e-9)

    def take(self, idx):
        return MixDist(self.w[idx], self.mu[idx], self.s[idx])

    def scaled(self, c, nu=None):
        m = self.mean()[..., None]
        return MixDist(self.w, m + c * (self.mu - m), self.s * c)

    def cdf(self, x):
        x = np.asarray(x, float)
        return np.sum(self.w * stats.norm.cdf((x[..., None] - self.mu) / self.s), -1)

    def logpdf(self, y):
        y = np.asarray(y, float)[..., None]
        return special.logsumexp(np.log(self.w) + stats.norm.logpdf(y, self.mu, self.s), axis=-1)

    def ppf(self, q):
        lo = np.min(self.mu - 10 * self.s, -1)
        hi = np.max(self.mu + 10 * self.s, -1)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = self.cdf(mid) < q
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def crps(self, y):
        y = np.asarray(y, float)[..., None]
        t1 = np.sum(self.w * _A(y - self.mu, self.s ** 2), -1)
        dm = self.mu[..., :, None] - self.mu[..., None, :]
        dv = self.s[..., :, None] ** 2 + self.s[..., None, :] ** 2
        ww = self.w[..., :, None] * self.w[..., None, :]
        t2 = 0.5 * np.sum(ww * _A(dm, dv), axis=(-1, -2))
        return t1 - t2

    def lower_tail_mean(self, alpha):
        q = self.ppf(alpha)[..., None]
        z = (q - self.mu) / self.s
        part = np.sum(self.w * (self.mu * stats.norm.cdf(z) - self.s * stats.norm.pdf(z)), -1)
        return part / alpha

    def mean(self):
        return np.sum(self.w * self.mu, -1)

    def median(self):
        return self.ppf(0.5)

    def std(self):
        m = self.mean()
        return np.sqrt(np.maximum(np.sum(self.w * (self.s ** 2 + self.mu ** 2), -1) - m ** 2, 1e-18))

    def sample(self, n, rng):
        u = rng.random(self.mu.shape[:-1] + (n,))
        cw = np.cumsum(self.w, -1)
        k = (u[..., None] > cw[..., None, :]).sum(-1)
        k = np.minimum(k, self.w.shape[-1] - 1)          # (N, n) component index per draw
        mu = np.take_along_axis(self.mu, k, -1)
        s = np.take_along_axis(self.s, k, -1)
        return mu + s * rng.standard_normal(mu.shape)


def to_arrays(d) -> dict:
    if d.kind == "t":
        return {"kind": "t", "mu": d.mu.astype(np.float32), "s": d.s.astype(np.float32), "nu": d.nu.astype(np.float32)}
    return {"kind": "mix", "w": d.w.astype(np.float32), "mu": d.mu.astype(np.float32), "s": d.s.astype(np.float32)}


def from_arrays(a: dict):
    if a["kind"] == "t":
        return TDist(a["mu"].astype(float), a["s"].astype(float), a["nu"].astype(float))
    return MixDist(a["w"].astype(float), a["mu"].astype(float), a["s"].astype(float))
