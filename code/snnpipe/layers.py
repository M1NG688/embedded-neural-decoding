"""PLIF 循环层与 LI 读出（SNN-01 v1.2 第 3.1–3.3 节）。
- RecPLIFFunction：把 numba 融合实现接入 PyTorch 自动求导（CPU、float32）。
- rec_plif_reference：纯 PyTorch 逐步参考实现（自动求导，含 detach 复位与自定义代理导数），只供自检比对。
- li_mean_logits：LI 读出“窗口内膜电位平均”的闭式计算，与逐步递推代数等价（自检比对逐步递推）。"""
import math  # 常数
import numpy as np  # 数组
import torch  # 张量
from mlpipe.models import ModelFailure  # 数值失败
from . import kernels as K  # 融合实现


class RecPLIFFunction(torch.autograd.Function):
    """输入 X (批,T,H)、R (H,H)、a（标量参数）、mscale (批,H)；输出二值脉冲 S（失活前）。k = sigmoid(a)。"""

    @staticmethod
    def forward(ctx, X, R, a, mscale):
        k = torch.sigmoid(a)  # k(a)
        kf = np.float32(k.item())  # 标量
        if not (np.isfinite(kf) and 0.0 < kf < 1.0):  # k 须有限且在 (0,1)
            raise ModelFailure("PLIF 的 k 非有限或超出 (0,1)，已停止")  # 停止
        Xn = X.detach().contiguous().numpy(); Rn = R.detach().contiguous().numpy(); Mn = mscale.detach().contiguous().numpy()  # 转数组（共享内存，不复制）
        S, Hs, D, bad = K.plif_rec_forward(Xn, Rn, kf, Mn)  # 前向
        if bad:  # 内部状态出现非有限值：本批结果不得使用
            raise ModelFailure(f"PLIF 内部状态出现 {bad} 个非有限值（输入驱动、循环输入或膜电位），已停止")  # 停止
        ctx.save_for_backward(X, R, a, mscale)  # 保存
        ctx.np_cache = (S, Hs, D, kf)  # 反向用
        return torch.from_numpy(S)  # 返回脉冲

    @staticmethod
    def backward(ctx, gS):
        X, R, a, mscale = ctx.saved_tensors  # 取回
        S, Hs, D, kf = ctx.np_cache  # 取回
        gX, gR, gk = K.plif_rec_backward(gS.contiguous().numpy().astype(np.float32, copy=False), S, Hs, D,
                                         kf, mscale.detach().contiguous().numpy())  # 反向（v1.3：循环脉冲不传梯度）
        k = torch.sigmoid(a.detach())  # k
        ga = torch.tensor(float(gk), dtype=a.dtype) * k * (1 - k)  # 链式法则：dk/da = k(1−k)
        return torch.from_numpy(gX), torch.from_numpy(gR), ga.reshape(a.shape), None  # 返回


class SpikeFn(torch.autograd.Function):
    """参考实现用：前向 Θ(x)（Θ(0)=1），反向代理导数 1/(1+(πx)²)。"""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)  # 保存
        return (x >= 0).to(x.dtype)  # 阶跃

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors  # 取回
        return g / (1 + (math.pi * x) ** 2)  # 代理导数


def rec_plif_reference(X, R, a, mscale):
    """纯 PyTorch 逐步参考实现，与 RecPLIFFunction 的定义相同（只供自检；含 v1.3 的循环脉冲 detach）。"""
    B, T, H = X.shape  # 尺寸
    k = torch.sigmoid(a)  # k
    V = torch.zeros(B, H, dtype=X.dtype); sp = torch.zeros(B, H, dtype=X.dtype); out = []  # 初值
    for t in range(T):  # 逐步
        Ht = V + k * (-V + (X[:, t] + sp.detach() @ R.T))  # 充电（循环项 R·d(s_prev)；v1.3：s_prev 不传梯度，R 照常求导）
        s = SpikeFn.apply(Ht - 1.0)  # 发放
        V = Ht * (1 - s.detach())  # 硬复位（detach）
        sp = s * mscale  # 失活后的脉冲
        out.append(s)  # 记录
    return torch.stack(out, 1)  # (批,T,H)


def li_weights(a_o, T):
    """LI 读出窗口平均的闭式权重：U[t]=U[t−1]+k(−U[t−1]+Z[t])，U[−1]=0 时，(1/T)Σ_t U[t] = Σ_j Z[j]·(1−(1−k)^(T−j))/T。"""
    k = torch.sigmoid(a_o)  # k_o
    j = torch.arange(T, dtype=torch.float32)  # 步号
    return (1 - torch.pow(1 - k, T - j)) / T  # (T,)


def li_reference_mean(Z, a_o):
    """逐步递推的 LI 窗口平均（只供自检）。Z: (批,T,2)。"""
    k = torch.sigmoid(a_o); U = torch.zeros(Z.shape[0], Z.shape[2], dtype=Z.dtype); acc = torch.zeros_like(U)  # 初值
    for t in range(Z.shape[1]):  # 逐步
        U = U + k * (-U + Z[:, t]); acc = acc + U  # 递推与累加
    return acc / Z.shape[1]  # 平均
