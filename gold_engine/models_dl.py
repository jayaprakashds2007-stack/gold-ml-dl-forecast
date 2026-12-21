"""Deep sequence models (PyTorch, CPU).

Input: the last SEQ_LEN rows of the causal M15 feature matrix, standardised
with statistics of the training block only. Each network is multi-task:
  * distribution head for every horizon:
      Student-t (mu, sigma, nu) -> heteroscedastic, fat-tailed NLL      (LSTM, GRU, TCN, Transformer)
      3-component Gaussian mixture density                             (GRU-MDN: skew + fat tails)
  * 3-class first-passage barrier head per horizon (cross-entropy on M1 outcomes)
Training: AdamW, chronological early stopping on the validation block.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .dists import MixDist, TDist

H = len(C.HORIZONS_MIN)
K_MIX = 3


# ------------------------------------------------------------------ backbones
class RNNBackbone(nn.Module):
    def __init__(self, n_in, cell="lstm", hid=64):
        super().__init__()
        self.rnn = (nn.LSTM if cell == "lstm" else nn.GRU)(n_in, hid, batch_first=True)
        self.out_dim = hid

    def forward(self, x):
        o, _ = self.rnn(x)
        return o[:, -1]


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k, d):
        super().__init__()
        self.pad = (k - 1) * d
        self.conv = nn.Conv1d(cin, cout, k, dilation=d)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))     # left padding only -> no look-ahead


class TCNBlock(nn.Module):
    def __init__(self, ch, k, d, p):
        super().__init__()
        self.c1, self.c2 = CausalConv(ch, ch, k, d), CausalConv(ch, ch, k, d)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        y = self.drop(F.gelu(self.c1(x)))
        y = self.drop(F.gelu(self.c2(y)))
        return x + y


class TCNBackbone(nn.Module):
    def __init__(self, n_in, ch=32, k=3, dilations=(1, 2, 4, 8), p=0.1):
        super().__init__()
        self.inp = nn.Conv1d(n_in, ch, 1)
        self.blocks = nn.Sequential(*[TCNBlock(ch, k, d, p) for d in dilations])
        self.out_dim = ch

    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))
        return h[:, :, -1]


class TransformerBackbone(nn.Module):
    def __init__(self, n_in, d=32, heads=4, layers=2, L=C.SEQ_LEN, p=0.1):
        super().__init__()
        self.inp = nn.Linear(n_in, d)
        self.pos = nn.Parameter(torch.zeros(1, L, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, p, batch_first=True, activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.register_buffer("mask", torch.triu(torch.full((L, L), float("-inf")), diagonal=1))
        self.norm = nn.LayerNorm(d)
        self.out_dim = d

    def forward(self, x):
        h = self.inp(x) + self.pos[:, -x.shape[1]:]
        h = self.enc(h, mask=self.mask[-x.shape[1]:, -x.shape[1]:])   # causal attention mask
        return self.norm(h[:, -1])


class Net(nn.Module):
    def __init__(self, bb, head):
        super().__init__()
        self.bb, self.head = bb, head
        self.trunk = nn.Sequential(nn.Linear(bb.out_dim, 64), nn.GELU(), nn.Dropout(0.1))
        n_dist = H * 3 if head == "t" else H * K_MIX * 3
        self.dist = nn.Linear(64, n_dist)
        self.bar = nn.Linear(64, H * 3)
        with torch.no_grad():
            self.dist.bias.zero_()
            if head == "t":                # (mu, raw_sigma, raw_nu)
                b = self.dist.bias.view(H, 3)
                b[:, 1] = 0.55             # softplus(0.55) ~ 1 (targets are standardised)
                b[:, 2] = 2.95             # nu ~ 5 at init
            else:                          # (logit_w, mu, raw_sigma) per component
                b = self.dist.bias.view(H, K_MIX, 3)
                b[:, :, 2] = torch.tensor([0.0, 0.55, 1.2])   # narrow / medium / wide components

    def forward(self, x):
        z = self.trunk(self.bb(x))
        return self.dist(z), self.bar(z).view(-1, H, 3)


# ------------------------------------------------------------------ losses
def t_params(raw):
    r = raw.view(-1, H, 3)
    return r[..., 0], F.softplus(r[..., 1]) + 1e-3, 2.05 + F.softplus(r[..., 2])


def mix_params(raw):
    r = raw.view(-1, H, K_MIX, 3)
    return torch.log_softmax(r[..., 0], -1), r[..., 1], F.softplus(r[..., 2]) + 1e-3


def dist_nll(raw, head, y, m):
    if head == "t":
        mu, s, nu = t_params(raw)
        z = (y - mu) / s
        ll = (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi)
              - torch.log(s) - (nu + 1) / 2 * torch.log1p(z ** 2 / nu))
    else:
        lw, mu, s = mix_params(raw)
        yk = y.unsqueeze(-1)
        comp = -0.5 * ((yk - mu) / s) ** 2 - torch.log(s) - 0.5 * math.log(2 * math.pi)
        ll = torch.logsumexp(lw + comp, -1)
    return -(ll * m).sum() / m.sum().clamp(min=1)


# ------------------------------------------------------------------ model wrapper
ARCHS = {
    "LSTM-t": ("lstm", "t"),
    "GRU-t": ("gru", "t"),
    "TCN-t": ("tcn", "t"),
    "Transformer-t": ("transformer", "t"),
    "GRU-MDN": ("gru", "mix"),
}


class DLModel:
    family, has_barrier = "DL", True
    MAX_EPOCHS, PATIENCE, BATCH, LR, CE_W = 12, 3, 512, 2e-3, 0.5
    MAX_STEPS = 60   # batches per epoch (a fresh random 30.7k-window subsample each epoch)

    def __init__(self, name):
        self.name = name
        self.arch, self.head = ARCHS[name]

    def _build(self, n_in):
        if self.arch in ("lstm", "gru"):
            bb = RNNBackbone(n_in, self.arch)
        elif self.arch == "tcn":
            bb = TCNBackbone(n_in)
        else:
            bb = TransformerBackbone(n_in)
        return Net(bb, self.head)

    def _windows(self, idx):
        return self.Xs[torch.as_tensor(idx)[:, None] + self.offs]

    def _loss(self, idx):
        raw, bl = self.net(self._windows(idx))
        it = torch.as_tensor(idx)
        l_d = dist_nll(raw, self.head, self.Yt[it], self.Mt[it])
        l_b = F.cross_entropy(bl.reshape(-1, 3), self.Bt[it].reshape(-1), ignore_index=-1)
        return l_d + self.CE_W * l_b

    def fit(self, D, tr, va):
        torch.manual_seed(C.SEED)
        torch.set_num_threads(C.N_THREADS)
        rng = np.random.default_rng(C.SEED)
        L = C.SEQ_LEN
        mu, sd = D.X[tr].mean(0), D.X[tr].std(0) + 1e-9
        self.Xs = torch.tensor(np.clip((D.X - mu) / sd, -6, 6), dtype=torch.float32)
        self.sd = np.nanstd(D.Y[tr], 0)
        Ys = D.Y / self.sd
        self.Yt = torch.tensor(np.nan_to_num(Ys), dtype=torch.float32)
        self.Mt = torch.tensor(np.isfinite(Ys), dtype=torch.float32)
        self.Bt = torch.tensor(D.B, dtype=torch.long)
        self.offs = torch.arange(-L + 1, 1)
        tr = tr[tr >= L - 1]
        self.net = self._build(D.X.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.LR, weight_decay=1e-4)
        best, best_state, bad = np.inf, None, 0
        self.history = []
        for ep in range(self.MAX_EPOCHS):
            t0 = time.time()
            self.net.train()
            perm = rng.permutation(tr)[: self.MAX_STEPS * self.BATCH]
            tot = 0.0
            for s in range(0, len(perm), self.BATCH):
                loss = self._loss(perm[s:s + self.BATCH])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(perm[s:s + self.BATCH])
            self.net.eval()
            with torch.no_grad():
                vl = np.mean([self._loss(va[s:s + 2048]).item() for s in range(0, len(va), 2048)])
            self.history.append((ep, tot / len(perm), float(vl), time.time() - t0))
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.PATIENCE:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        self.best_val = float(best)
        return self

    def predict(self, D, idx):
        idx = np.asarray(idx)
        outs, bars = [], []
        with torch.no_grad():
            for s in range(0, len(idx), 4096):
                raw, bl = self.net(self._windows(idx[s:s + 4096]))
                outs.append(raw)
                bars.append(torch.softmax(bl, -1))
        raw = torch.cat(outs)
        bar = torch.cat(bars).numpy().astype(float)
        dists = []
        if self.head == "t":
            mu, s, nu = (a.numpy().astype(float) for a in t_params(raw))
            for k in range(H):
                dists.append(TDist(mu[:, k] * self.sd[k], s[:, k] * self.sd[k], nu[:, k]))
        else:
            lw, mu, s = (a.numpy().astype(float) for a in mix_params(raw))
            for k in range(H):
                dists.append(MixDist(np.exp(lw[:, k]), mu[:, k] * self.sd[k], s[:, k] * self.sd[k]))
        return {"dists": dists, "bar": bar}
