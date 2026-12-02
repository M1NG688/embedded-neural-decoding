"""前馈 PLIF 层的逐步融合实现（CPU，numba 编译，float32）。数值定义与 SNN-01 v1.3 第 3.1 节相同，只是没有循环项：
  H[t] = V[t−1] + k·(−V[t−1] + I[t])；S[t] = Θ(H[t] − 1)（Θ(0)=1）；V[t] = H[t]·(1 − S[t])，复位项中的 S 不传梯度。
路线一把它当作激活函数（替代 ELU / Sigmoid），路线二用于前馈的那一层；循环层直接复用 SNN-01 的 RecPLIFFunction。
自检用纯 PyTorch 逐步参考实现逐项比对（selfcheck_snn2.py）。"""
import math  # 常数
import numpy as np  # 数组
from numba import njit  # 编译

PI2 = np.float32(math.pi * math.pi)  # π²（代理导数 1/(1+(πx)²) 用）


@njit(cache=True)
def plif_ff_forward(X, k):
    """X: (批, T, H) 输入电流；k: sigmoid(a)。返回 S（二值脉冲）、Hs（充电后膜电位）、D = I − V_prev（k 的梯度用），
    以及 bad：输入或充电后膜电位出现非有限值的次数（阈值会把异常值变成有限的 0/1，必须在内部检查）。"""
    B, T, Hn = X.shape  # 尺寸
    S = np.zeros((B, T, Hn), dtype=np.float32)  # 脉冲
    Hs = np.zeros((B, T, Hn), dtype=np.float32)  # 充电后膜电位
    D = np.zeros((B, T, Hn), dtype=np.float32)  # I − V_prev
    one = np.float32(1.0)  # 常数
    bad = 0  # 非有限计数
    for b in range(B):  # 逐样本（样本之间独立，每试次从 0 开始）
        for h in range(Hn):  # 逐神经元（前馈层神经元之间互不影响）
            V = np.float32(0.0)  # 膜电位清零
            for t in range(T):  # 逐步
                I = X[b, t, h]  # 本步电流
                d = I - V  # −V + I
                H = V + k * d  # 充电
                if not (np.isfinite(I) and np.isfinite(H)):  # 内部状态须有限
                    bad += 1  # 记录
                D[b, t, h] = d; Hs[b, t, h] = H  # 保存
                if H >= one:  # 发放（Θ(0)=1）
                    S[b, t, h] = one; V = np.float32(0.0)  # 硬复位到 0
                else:
                    V = H  # 不发放：保留
    return S, Hs, D, bad  # 返回


@njit(cache=True)
def plif_ff_backward(gS, S, Hs, D, k):
    """反向：gS 为损失对脉冲 S 的梯度 (批, T, H)。代理导数 1/(1+(π(H−1))²)；复位项 S 视为常数（detach）。
    递推：gH[t] = gS[t]·σ′(H[t]−1) + gV[t]·(1−S[t])；gV[t−1] = gH[t]·(1−k)；gI[t] = gH[t]·k；gk = Σ gH[t]·D[t]。"""
    B, T, Hn = gS.shape  # 尺寸
    gX = np.zeros((B, T, Hn), dtype=np.float32)  # 对输入电流的梯度
    gk = 0.0  # 对 k 的梯度（float64 累加）
    one = np.float32(1.0)  # 常数
    for b in range(B):
        for h in range(Hn):
            gV = np.float32(0.0)  # 来自后一步的膜电位梯度
            for t in range(T - 1, -1, -1):  # 逆序
                x = Hs[b, t, h] - one  # 阈值差
                gH = gS[b, t, h] / (one + PI2 * x * x) + gV * (one - S[b, t, h])  # 发放支路 + 不复位时的保留支路
                gX[b, t, h] = gH * k  # 电流
                gk += gH * D[b, t, h]  # k
                gV = gH * (one - k)  # 传到上一步
    return gX, gk  # 返回
