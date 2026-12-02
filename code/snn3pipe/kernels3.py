"""SNN-03 的 N3 神经元前向与反向（numba，CPU，全程 float32）。"""  # 模块说明
import numpy as np  # 数组
from numba import njit  # 编译

MODE_N3 = 0  # N3：floor + 软复位
MODE_PLIF = 1  # PLIF 对照：阈值 + 硬复位
MODE_ANN = 2  # ANN 预热：不取整
PI32 = np.float32(3.141592653589793)  # float32 的 π


@njit(cache=True)  # 编译
def n3_forward(X, a, g, mode):  # 前向：X 为输入电流 (批, 通道, T)
    """返回脉冲 S (批, 通道, T) 与充电后膜电位 H；所有中间量 float32。"""  # 函数说明
    B, C, T = X.shape  # 尺寸
    S = np.zeros((B, C, T), dtype=np.float32)  # 脉冲
    H = np.zeros((B, C, T), dtype=np.float32)  # 充电后膜电位
    zero = np.float32(0.0)  # 常数 0
    one = np.float32(1.0)  # 常数 1
    two = np.float32(2.0)  # 常数 2
    for b in range(B):  # 逐试次
        for c in range(C):  # 逐通道
            k = one / (one + np.exp(-a[c]))  # 衰减系数
            gc = g[c]  # 输入增益
            V = zero  # 膜电位从 0 开始
            for t in range(T):  # 逐步
                I = X[b, c, t]  # 本步电流
                Ht = V + k * (gc * I - V)  # 充电
                H[b, c, t] = Ht  # 保存
                if mode == MODE_PLIF:  # PLIF 对照
                    s = one if Ht >= one else zero  # 阈值 1
                    V = Ht * (one - s)  # 硬复位
                elif mode == MODE_ANN:  # ANN 预热
                    s = Ht  # 不取整
                    if s < zero:  # 下界
                        s = zero  # 截到 0
                    elif s > two:  # 上界
                        s = two  # 截到 2
                    V = Ht - s  # 软复位
                else:  # N3 主模式
                    s = np.floor(Ht)  # 分级发放
                    if s < zero:  # 下界
                        s = zero  # 截到 0
                    elif s > two:  # 上界
                        s = two  # 截到 2
                    V = Ht - s  # 软复位
                S[b, c, t] = s  # 保存脉冲
    return S, H  # 返回


@njit(cache=True)  # 编译
def n3_backward(gS, X, S, H, a, g, mode):  # 反向：复位项一律 detach
    """返回输入电流梯度 gX、a 梯度 ga、g 梯度 gg；所有中间量 float32。"""  # 函数说明
    B, C, T = gS.shape  # 尺寸
    gX = np.zeros((B, C, T), dtype=np.float32)  # 输入梯度
    ga = np.zeros(C, dtype=np.float32)  # a 梯度
    gg = np.zeros(C, dtype=np.float32)  # g 梯度
    zero = np.float32(0.0)  # 常数 0
    one = np.float32(1.0)  # 常数 1
    two = np.float32(2.0)  # 常数 2
    for b in range(B):  # 逐试次
        for c in range(C):  # 逐通道
            k = one / (one + np.exp(-a[c]))  # 衰减系数
            gc = g[c]  # 输入增益
            gV = zero  # 后一步的膜电位梯度
            gk = zero  # a 的累计梯度（先不乘 sigmoid 导数）
            ggc = zero  # g 的累计梯度
            for t in range(T - 1, -1, -1):  # 逆序
                Ht = H[b, c, t]  # 本步膜电位
                st = S[b, c, t]  # 本步脉冲
                if mode == MODE_PLIF:  # PLIF 代理梯度
                    x = Ht - one  # 阈值差
                    ds = one / (one + PI32 * PI32 * x * x)  # arctan 形式
                    dVdH = one - st  # 硬复位对 H 的导数（s 不传梯度）
                elif mode == MODE_ANN:  # ANN 直接梯度
                    ds = one if (Ht > zero and Ht < two) else zero  # 截断区间
                    dVdH = one  # 软复位 detach
                else:  # N3 三角窗
                    ds = zero  # 代理导数累加
                    d1 = Ht - one  # 第一阈值差
                    if d1 > -one and d1 < one:  # 第一个三角窗
                        ds += one - abs(d1)  # 窗内导数
                    d2 = Ht - two  # 第二阈值差
                    if d2 > -one and d2 < one:  # 第二个三角窗
                        ds += one - abs(d2)  # 窗内导数
                    dVdH = one  # 软复位 detach
                gH = gS[b, c, t] * ds + gV * dVdH  # 合并发放与未来膜电位
                gX[b, c, t] = gH * k * gc  # 电流梯度
                ggc += gH * k * X[b, c, t]  # g 梯度
                if t > 0:  # 上一步存在
                    if mode == MODE_PLIF:  # PLIF 硬复位
                        Vprev = H[b, c, t - 1] * (one - S[b, c, t - 1])  # 上一步膜电位
                    else:  # N3 / ANN 软复位
                        Vprev = H[b, c, t - 1] - S[b, c, t - 1]  # 上一步膜电位
                else:  # 第一步
                    Vprev = zero  # 初值
                gk += gH * (gc * X[b, c, t] - Vprev)  # a 的链式项
                gV = (one - k) * gH  # 传回上一步
            ga[c] += gk * k * (one - k)  # sigmoid 导数
            gg[c] += ggc  # 累加 g 梯度
    return gX, ga, gg  # 返回