"""ABL7：只替换神经元/读出前非线性的策略网络。"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from numba import njit
from snn3pipe import kernels3 as K
from snn3pipe import nets3 as N3


@njit(cache=True)
def v2_forward(X, a, g):
    B, C, T = X.shape
    S = np.zeros((B, C, T), dtype=np.float32)
    H = np.zeros((B, C, T), dtype=np.float32)
    zero, one = np.float32(0), np.float32(1)
    for b in range(B):
        for c in range(C):
            k = one / (one + np.exp(-a[c])); gc = g[c]; V = zero
            for t in range(T):
                Ht = V + k * (gc * X[b, c, t] - V); H[b, c, t] = Ht
                s = np.floor(Ht)
                if s < zero: s = zero
                elif s > one: s = one
                V = Ht - s; S[b, c, t] = s
    return S, H


@njit(cache=True)
def v2_backward(gS, X, S, H, a, g):
    B, C, T = gS.shape
    gX = np.zeros((B, C, T), dtype=np.float32); ga = np.zeros(C, dtype=np.float32); gg = np.zeros(C, dtype=np.float32)
    zero, one = np.float32(0), np.float32(1)
    for b in range(B):
        for c in range(C):
            k = one / (one + np.exp(-a[c])); gc = g[c]; gV = zero; gk = zero; ggc = zero
            for t in range(T - 1, -1, -1):
                Ht = H[b, c, t]; st = S[b, c, t]
                ds = zero
                d1 = Ht - one
                if d1 > -one and d1 < one: ds += one - abs(d1)
                dVdH = one
                gH = gS[b, c, t] * ds + gV * dVdH
                gX[b, c, t] = gH * k * gc
                ggc += gH * k * X[b, c, t]
                Vprev = H[b, c, t - 1] - S[b, c, t - 1] if t > 0 else zero
                gk += gH * (gc * X[b, c, t] - Vprev)
                gV = (one - k) * gH
            ga[c] += gk * k * (one - k); gg[c] += ggc
    return gX, ga, gg


class V2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, a, g):
        S, H = v2_forward(X.detach().contiguous().numpy(), a.detach().numpy(), g.detach().numpy())
        ctx.save_for_backward(X, a, g); ctx.S = S; ctx.H = H
        return torch.from_numpy(S)

    @staticmethod
    def backward(ctx, gS):
        X, a, g = ctx.saved_tensors
        gX, ga, gg = v2_backward(gS.contiguous().numpy().astype(np.float32, copy=False), X.detach().contiguous().numpy(), ctx.S, ctx.H, a.detach().numpy(), g.detach().numpy())
        return torch.from_numpy(gX), torch.from_numpy(ga), torch.from_numpy(gg)


class SNetAblV2(N3.SNet3):
    def __init__(self, C, T, M, G, K):
        super().__init__(C, T, M, G, K, mode="n3")
        self.n_ch = 4 * M; self.D = 1
        self.readout = nn.Linear(self.n_ch * G, 2)
        nn.init.normal_(self.readout.weight, mean=0.0, std=0.01); nn.init.zeros_(self.readout.bias)

    def _spikes(self, x):
        y = self.ws(x.transpose(1, 2)).transpose(1, 2)
        u = self.fir(y)[..., :self.T]
        return V2Function.apply(torch.cat([u, -u], dim=1), self.a, self.g)


class SNetAblV3(N3.SNet3):
    def __init__(self, C, T, M, G, K):
        super().__init__(C, T, M, G, K, mode="n3")
        self.n_ch = 2 * M; self.D = 2
        self.a = nn.Parameter(torch.tensor(-np.log(np.geomspace(1.5, 6.0, self.n_ch) - 1.0), dtype=torch.float32))
        self.g = nn.Parameter(torch.ones(self.n_ch))
        self.readout = nn.Linear(self.n_ch * G, 2)
        nn.init.normal_(self.readout.weight, mean=0.0, std=0.01); nn.init.zeros_(self.readout.bias)

    def _spikes(self, x):
        y = self.ws(x.transpose(1, 2)).transpose(1, 2)
        u = self.fir(y)[..., :self.T]
        return N3.N3Function.apply(u, self.a, self.g, K.MODE_N3)


class SNetAblV4(N3.SNet3):
    def __init__(self, C, T, M, G, K):
        super().__init__(C, T, M, G, K, mode="n3")
        self.n_ch = 4 * M

    def forward(self, x):
        y = self.ws(x.reshape(x.shape[0], self.C, self.T).transpose(1, 2)).transpose(1, 2)
        u = self.fir(y)[..., :self.T]
        I = torch.cat([u, -u], dim=1)
        k = torch.sigmoid(self.a).reshape(1, self.n_ch, 1)
        g = self.g.reshape(1, self.n_ch, 1)
        alpha = (1 - k).reshape(1, self.n_ch, 1)
        H0 = torch.zeros(x.shape[0], self.n_ch, 1, device=x.device)
        outs = []
        L = 32
        for st in range(0, self.T, L):
            chunk = I[:, :, st:min(st + L, self.T)]
            ln = chunk.shape[-1]
            j = torch.arange(ln, dtype=torch.float32, device=x.device).reshape(1, 1, ln)
            pw = alpha ** j
            cum = torch.cumsum(chunk / pw, dim=-1)
            H = pw * (H0 + k * g * cum)
            outs.append(H); H0 = H[:, :, -1:]
        s = torch.cat(outs, dim=-1)
        s = torch.relu(s)
        seg = s.reshape(s.shape[0], self.n_ch, self.G, self.T // self.G).mean(-1)
        return self.readout(torch.log1p(seg.reshape(s.shape[0], -1)))


class SNetAblV5(N3.SNet3):
    def __init__(self, C, T, M, G, K):
        super().__init__(C, T, M, G, K, mode="n3")
        self.n_ch = 4 * M

    def forward(self, x):
        y = self.ws(x.reshape(x.shape[0], self.C, self.T).transpose(1, 2)).transpose(1, 2)
        u = self.fir(y)[..., :self.T]
        I = torch.cat([u, -u], dim=1)
        s = torch.relu(self.g.reshape(1, self.n_ch, 1) * I)
        seg = s.reshape(s.shape[0], self.n_ch, self.G, self.T // self.G).mean(-1)
        return self.readout(torch.log1p(seg.reshape(s.shape[0], -1)))


class SNetAblV6(N3.SNet3):
    def __init__(self, C, T, M, G, K):
        super().__init__(C, T, M, G, K, mode="n3")
        self.n_ch = 2 * M
        self.readout = nn.Linear(self.n_ch * G, 2)
        nn.init.normal_(self.readout.weight, mean=0.0, std=0.01); nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        y = self.ws(x.reshape(x.shape[0], self.C, self.T).transpose(1, 2)).transpose(1, 2)
        u = self.fir(y)[..., :self.T]
        s = u ** 2
        seg = s.reshape(s.shape[0], self.n_ch, self.G, self.T // self.G).mean(-1)
        return self.readout(torch.log(seg.reshape(s.shape[0], -1) + 1e-6))