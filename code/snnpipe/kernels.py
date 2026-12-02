"""SNN-01 的逐步循环融合实现（CPU，numba 编译）。数值定义与方案第 2.2、3.1、3.2 节完全相同，只是把逐时间步的循环写进编译函数，
避免 PyTorch 每步启动大量小运算的开销（方案第 8 节允许的“融合逐步循环”，须经代码审核）。全部用 float32，与网络其余部分一致。
自检用纯 PyTorch 的逐步参考实现逐项比对（selfcheck_snn.py）。"""
import math  # 常数
import numpy as np  # 数组
from numba import njit  # 编译

INV_PI2 = np.float32(math.pi * math.pi)  # π²（代理导数 1/(1+(πx)²) 用）


# ------------------------------------------------------------------ UP/DOWN 电平穿越编码（方案 2.2）
@njit(cache=True)
def encode_updown(x, r0, theta, enabled):
    """x: (试次, 路, 时间) float32；r0: (试次, 路) 起点；theta: 阈值；enabled: (试次, 路) 是否允许发放。
    返回 spikes: (试次, 时间, 2×路) uint8（每路先 UP 后 DOWN 两列；用 uint8 节省内存，送入网络前转 float32），以及每试次的编码器比较次数与加减次数。
    规则：若 x−r ≥ θ 发 UP、r+=θ；否则若 r−x ≥ θ 发 DOWN、r−=θ；每样本每路至多一个脉冲。关闭的路全程不发、不计运算。"""
    n, c, T = x.shape  # 尺寸
    out = np.zeros((n, T, 2 * c), dtype=np.uint8)  # 脉冲
    cmp_cnt = np.zeros(n, dtype=np.int64)  # 比较次数
    add_cnt = np.zeros(n, dtype=np.int64)  # 参考电平加减次数
    for i in range(n):  # 逐试次
        for ch in range(c):  # 逐路
            if not enabled[i, ch]:  # 无效或 inactive：编码器关闭
                continue  # 不发、不计
            r = r0[i, ch]  # 起点
            for t in range(T):  # 逐样本（因果：只用到当前样本）
                v = x[i, ch, t]  # 当前值
                cmp_cnt[i] += 1  # 第一次比较（UP）
                if v - r >= theta:  # 上升超过阈值
                    out[i, t, 2 * ch] = 1; r = r + theta; add_cnt[i] += 1  # UP
                else:
                    cmp_cnt[i] += 1  # 第二次比较（DOWN）
                    if r - v >= theta:  # 下降超过阈值
                        out[i, t, 2 * ch + 1] = 1; r = r - theta; add_cnt[i] += 1  # DOWN
    return out, cmp_cnt, add_cnt  # 返回


# ------------------------------------------------------------------ 循环 PLIF 层：前向（方案 3.1、3.2）
@njit(cache=True)
def plif_rec_forward(X, R, k, mscale):
    """X: (批, T, H) 已含 W_in·s_in + b 的输入；R: (H, H) 循环权重（I = X + R·d(s_prev)）；k: sigmoid(a)；
    mscale: (批, H) 失活缩放（训练：掩码/0.8；推理：全 1）。返回 S（二值脉冲，失活前）、反向需要的 Hs（充电后）与 D = I − V_prev，
    以及 bad：内部状态（输入驱动 X、循环输入、I、充电后 H）出现非有限值的次数（v1.3：阈值会把异常值变成有限的 0/1，必须在内部检查）。
    每步：I = X[t] + R·d(s[t−1])；H = V + k·(−V + I)；s = Θ(H−1)（Θ(0)=1）；V = H·(1−s)。
    循环项只对上一步发放的神经元累加 R 的对应列（事件驱动，与稠密矩阵乘数学上相同）。"""
    B, T, Hn = X.shape  # 尺寸
    S = np.zeros((B, T, Hn), dtype=np.float32)  # 脉冲
    Hs = np.zeros((B, T, Hn), dtype=np.float32)  # 充电后膜电位
    D = np.zeros((B, T, Hn), dtype=np.float32)  # I − V_prev（k 的梯度用）
    RT = np.ascontiguousarray(R.T)  # RT[j] = R 的第 j 列
    one = np.float32(1.0)  # 常数
    rec = np.zeros(Hn, dtype=np.float32)  # 本步循环输入
    nz = np.zeros(Hn, dtype=np.int64)  # 上一步发放的神经元
    bad = 0  # 非有限内部状态计数
    for b in range(B):  # 逐样本（样本之间独立）
        V = np.zeros(Hn, dtype=np.float32)  # 每试次从 0 开始
        nn_ = 0  # 上一步发放数
        for t in range(T):  # 逐步
            for h in range(Hn):
                rec[h] = 0.0  # 清零
            for q in range(nn_):  # 只累加上一步发放的神经元
                j = nz[q]  # 神经元
                w = mscale[b, j]  # 失活后的脉冲值（1 × 缩放）
                for h in range(Hn):
                    rec[h] += RT[j, h] * w  # R[h, j]·d(s_prev)[j]
            nn_ = 0  # 重新统计本步发放
            for h in range(Hn):  # 逐神经元
                v = V[h]  # 充电前
                I = X[b, t, h] + rec[h]  # 输入
                D[b, t, h] = I - v  # 记录
                Hv = v + k * (-v + I)  # 充电
                Hs[b, t, h] = Hv  # 记录
                if not (np.isfinite(X[b, t, h]) and np.isfinite(rec[h]) and np.isfinite(I) and np.isfinite(Hv)):  # 内部状态须有限
                    bad += 1  # 计数（核结束后由调用方统一停止）
                if Hv - one >= 0.0:  # 发放（Θ(0)=1）
                    S[b, t, h] = one; V[h] = np.float32(0.0)  # 硬复位
                    if mscale[b, h] != 0.0:  # 失活后仍有效的脉冲才进入下一步循环
                        nz[nn_] = h; nn_ += 1  # 记录
                else:
                    V[h] = Hv  # 不发放
    return S, Hs, D, bad  # 返回


# ------------------------------------------------------------------ 循环 PLIF 层：反向（沿时间反向传播；复位项 detach；v1.3：循环脉冲不传梯度）
@njit(cache=True)
def plif_rec_backward(gS_ext, S, Hs, D, k, mscale):
    """gS_ext: (批,T,H) 来自读出与发放率项、对二值脉冲 S 的梯度。返回 gX (批,T,H)、gR (H,H)、gk（标量）。
    v1.3 修订：循环输入 R·d(s[t−1]) 中的 s[t−1] 不传梯度（前向不变；R 本身照常得到梯度），跨时间的梯度只沿膜电位漏电路径传递，
    每步增益 ≤ (1−k) < 1，不会指数爆炸。推导（每步、每神经元）：gH = gS_ext·σ′(H−1) + gV·(1−s)（复位中的 s 不传梯度）；
    gI = k·gH；gV_prev = (1−k)·gH；gk += gH·(I − V_prev)；gR += gI[t]ᵀ·d(s[t−1])；σ′(x)=1/(1+(πx)²)。整批按时间步向量化。"""
    B, T, Hn = S.shape  # 尺寸
    gX = np.zeros((B, T, Hn), dtype=np.float32)  # 输入梯度
    gR = np.zeros((Hn, Hn), dtype=np.float32)  # 循环权重梯度
    gk = 0.0  # k 的梯度（float64 累加）
    gV = np.zeros((B, Hn), dtype=np.float32)  # 来自下一步的膜电位梯度
    gI = np.zeros((B, Hn), dtype=np.float32)  # 本步输入梯度
    sp = np.zeros((B, Hn), dtype=np.float32)  # 上一步失活后的脉冲
    one = np.float32(1.0)  # 常数
    for t in range(T - 1, -1, -1):  # 反向
        for b in range(B):  # 逐样本
            for h in range(Hn):  # 逐神经元
                x = Hs[b, t, h] - one  # 阈值差
                gH = gS_ext[b, t, h] * (one / (one + INV_PI2 * x * x)) + gV[b, h] * (one - S[b, t, h])  # 复位项 s 不传梯度；没有来自下一步循环的项
                g = k * gH  # 输入梯度
                gI[b, h] = g; gX[b, t, h] = g  # 记录
                gV[b, h] = (one - k) * gH  # 传给上一步（只沿膜电位）
                gk += gH * D[b, t, h]  # k 的梯度
                sp[b, h] = S[b, t - 1, h] * mscale[b, h] if t > 0 else np.float32(0.0)  # 上一步失活后的脉冲（作为常数）
        if t > 0:  # 循环权重梯度
            gR += np.dot(np.ascontiguousarray(gI.T), sp)  # (H,B)·(B,H)
    return gX, gR, np.float32(gk)  # 返回
