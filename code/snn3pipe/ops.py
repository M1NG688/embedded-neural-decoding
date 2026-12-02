"""五类运算计数（补充方案 v0.3.1 第 7 节；6号 清单 §6）。逐被接受试次计：乘法、加法（含脉冲驱动的累加，只计实际为 1 的脉冲）、比较、
非线性与特殊运算（log、exp、sigmoid、除法、开方）、访存代理（读取的权重数 + 状态数）。这些是按逐步算法展开的逻辑运算，不是 CPU 指令数，也不是能量。

展开约定（预先登记，参照网络与 SNN 用同一口径）：
1. 点积：n 个实数输入 → n 次乘法、n−1 次加法；有偏置再加 1 次加法。BN 折叠进前一层卷积，表现为偏置。补边位置按满核计（两侧口径相同）。
2. 脉冲驱动连接：每个为 1 的输入脉冲 × 扇出数 = 加法次数（同时读取同样多的权重）；为 0 的输入不计。偏置每次输出另加 1 次加法。
3. 平均池化 / 步平均：输入为脉冲时，加法 = 窗口内脉冲数，每个输出 1 次乘法（×1/p）；输入为实数时，每个输出 p−1 次加法 + 1 次乘法。输出一律是实数。
4. PLIF 每神经元每步：H = V + k(I − V) → 1 次乘法、2 次加法、1 次比较、读 1 个状态；k 在参数确定时一次算好，不计入试次。
5. LI 读出每类每步：U += k(Z − U) → 1 次乘法、2 次加法，读 1 个状态；窗口平均：每类每步 1 次加法，最后 1 次乘法；判决 1 次比较。
6. ELU：每元素 1 次比较 + 1 次 exp（特殊）+ 1 次加法；Sigmoid：每元素 1 次特殊运算。Dense 输出两类后取大者：1 次比较。
7. 连续前端（基础滤波、频带滤波、fNIRS 浓度与低通）：每试次计入参考窗起点到任务窗终点 15 秒的全部样本。每个二阶节每样本 5 次乘法、4 次加法、读 2 个状态。
   ML/DL 参照的共同前端按同一边界计入。每段开头的暖机不计入试次。
8. 逐试次缩放：参考窗标准差（均值、平方差、开方、取倒数）+ 每个缩放样本 1 次乘法。fNIRS 减参考均值：均值 + 每样本 1 次加法。z 标准化：每样本 1 次加法 + 1 次乘法（1/σ 预先算好）。
9. 路线一的池化只用前 L·p 步（尾部余数丢弃）：被丢弃步上的 PLIF 更新照常计入，它们的脉冲不计池化累加。
10. S2A-II 尾随平均按实际前向的算法计：累加和（每路 999 次加法），只在 100 个取点处做差（95 次减法）与乘 1/n（100 次乘法）。"""
import numpy as np  # 数组
from mlpipe import filters  # 滤波器节数

KEYS = ("mult", "add", "cmp", "special", "mem")  # 五类


def z():
    return {k: 0 for k in KEYS}  # 空计数


def plus(*cs):
    out = z()
    for c in cs:
        for k in KEYS:
            out[k] = out[k] + c[k]  # 逐类相加（可为数组）
    return out  # 返回


def dot_real(n_out, n_in, bias=True):
    """n_out 个输出，每个是 n_in 个实数输入的点积。"""
    return {"mult": n_out * n_in, "add": n_out * (n_in - 1 + (1 if bias else 0)), "cmp": 0, "special": 0, "mem": n_out * n_in}  # 返回


def dot_spike(spikes, fan_out, n_out_bias=0):
    """脉冲驱动：spikes 为 1 的输入数（可为逐试次数组）× 扇出；n_out_bias 个输出各加偏置。"""
    return {"mult": 0, "add": spikes * fan_out + n_out_bias, "cmp": 0, "special": 0, "mem": spikes * fan_out}  # 返回


def pool_spike(spikes, n_out):
    return {"mult": n_out, "add": spikes, "cmp": 0, "special": 0, "mem": 0}  # 返回


def pool_real(n_out, p):
    return {"mult": n_out, "add": n_out * (p - 1), "cmp": 0, "special": 0, "mem": 0}  # 返回


def plif(updates):
    return {"mult": updates, "add": 2 * updates, "cmp": updates, "special": 0, "mem": updates}  # 返回


def li(T, n_class=2):
    u = n_class * T  # 更新次数
    return {"mult": u + n_class, "add": 2 * u + u, "cmp": 1, "special": 0, "mem": u}  # 递推 + 窗口累加 + 最后乘 1/T + 判决


def elu(n):
    return {"mult": 0, "add": n, "cmp": n, "special": n, "mem": 0}  # 返回


def sigmoid(n):
    return {"mult": 0, "add": 0, "cmp": 0, "special": n, "mem": 0}  # 返回


def sos(n_sections, n_samples, n_ch):
    m = n_sections * n_samples * n_ch  # 节 × 样本 × 通道
    return {"mult": 5 * m, "add": 4 * m, "cmp": 0, "special": 0, "mem": 2 * m + 5 * n_sections * n_ch}  # 状态读取 + 系数读取（每通道每节一次）


def ref_std(n_ch, n_ref):
    """逐通道参考窗总体标准差与取倒数：均值、平方差、开方、取倒数。"""
    return {"mult": n_ch * (n_ref + 2), "add": n_ch * (2 * n_ref - 1 + n_ref - 1), "cmp": n_ch, "special": 2 * n_ch, "mem": 0}  # 下限比较 1 次


def scale(n):
    return {"mult": n, "add": 0, "cmp": 0, "special": 0, "mem": 0}  # 乘以 1/σ


def zstd(n):
    return {"mult": n, "add": n, "cmp": 0, "special": 0, "mem": 2 * n}  # (x − μ)·(1/σ)


def n_sections(stages):
    return int(sum(len(s) for s in stages))  # 二阶节总数


# ---------------------------------------------------------------- 共同前端（参照与 SNN 相同）
def eeg_common(params):
    """EEG 基础滤波：200 Hz、30 个头皮电极、15 秒 = 3000 样本；取偶数下标不计算。"""
    return sos(n_sections(filters.eeg_base_stages(200, params["eeg"])), 3000, 30)  # 返回


def nirs_common(params):
    """fNIRS：光强 → 光密度（每样本每路 1 次除法 + 1 次 ln）→ 浓度（每物理通道 2×2 矩阵：4 次乘法、2 次加法；单位换算并入矩阵）→ 低通（二阶节），
    15 秒 = 150 样本，36 个物理通道、72 路。"""
    f = params["nirs"]["filter"]  # 低通设置
    secs = n_sections([filters.lowpass_stage(params["nirs"]["fs_hz"], f["hz"], f["order"])]) if "hz" in f else 1  # 节数
    od = {"mult": 0, "add": 0, "cmp": 0, "special": 2 * 72 * 150, "mem": 72}  # 与 mlpipe.nirs 相同的 od = −ln(I / I0)：每样本每路 1 次除法 + 1 次 ln（负号并入浓度矩阵；I0 每段算一次，属暖机）
    conc = {"mult": 4 * 36 * 150, "add": 2 * 36 * 150, "cmp": 0, "special": 0, "mem": 4 * 36}  # 浓度
    return plus(od, conc, sos(secs, 150, 72))  # 返回


# ---------------------------------------------------------------- 各网络（逐试次）
def geom_eeg(e):
    """R1-A 的 EEGNet 几何：(行, 时间, 时间核, 池化 1, 可分离核, 池化 2)。"""
    return 30, 1000, e["temporal_kernel"], e["pool1"], e["separable_kernel"], e["pool2"]  # 返回


def geom_nirs_r1(n, Kf):
    """R1-B（R1-C-DEC 的 fNIRS 分支）的 EEGNet 几何：72 路、100 点，时间核 Kf（逐折继承）。"""
    return 72, 100, Kf, n["pool1"], n["separable_kernel"], n["pool2"]  # 返回


def eegnet(g, F1, D, F2, act, steps=None):
    """EEGNet 骨架的网络部分。act="elu" 为参照（R1-A、R1-B），act="plif" 为 S2A-I；steps = [PLIF1 每步脉冲数 (试次, T), PLIF2 每步脉冲数 (试次, L1)]。
    池化只用前 L·p 步（尾部余数丢弃，同参照代码）：被丢弃步上的 PLIF 更新照常计入，但它们的脉冲不计池化累加。"""
    rows, T, kt, p1, ks, p2 = g  # 几何
    L1 = T // p1; L2 = L1 // p2  # 池化长度
    c = plus(dot_real(F1 * rows * T, kt), dot_real(F1 * D * T, rows))  # 时间卷积（BN 折叠为偏置）、深度空间卷积（BN 折叠为偏置）
    c = plus(c, elu(F1 * D * T) if act == "elu" else plif(F1 * D * T))  # 激活 1（全部 T 步）
    c = plus(c, pool_real(F1 * D * L1, p1) if act == "elu" else pool_spike(steps[0][:, :L1 * p1].sum(1), F1 * D * L1))  # 池化 1（只用前 L1·p1 步）
    c = plus(c, dot_real(F1 * D * L1, ks, bias=False), dot_real(F2 * L1, F1 * D))  # 可分离卷积：深度（实数）+ 逐点（BN 折叠为偏置）
    c = plus(c, elu(F2 * L1) if act == "elu" else plif(F2 * L1))  # 激活 2（全部 L1 步）
    c = plus(c, pool_real(F2 * L2, p2) if act == "elu" else pool_spike(steps[1][:, :L2 * p2].sum(1), F2 * L2))  # 池化 2（只用前 L2·p2 步）
    return plus(c, dot_real(2, F2 * L2), {"mult": 0, "add": 0, "cmp": 1, "special": 0, "mem": 0})  # Dense + 判决


def fnirsnet(F1, F2, act, spk=None, ts=8):
    """R2-B（act="sigmoid"）或 S2B-I（act="plif"）。S2B-I：整窗卷积只算一次；深度卷积输入为脉冲（跳零），输出实数；逐点卷积按实数乘加，8 步。"""
    c = dot_real(F1 * 72, 100)  # 整窗卷积（偏置 + BN 折叠）
    if act == "sigmoid":
        return plus(c, sigmoid(F1 * 72), dot_real(F1, 72), dot_real(F2, F1), sigmoid(F2), dot_real(2, F2), {"mult": 0, "add": 0, "cmp": 1, "special": 0, "mem": 0})  # 参照
    c = plus(c, plif(F1 * 72 * ts), dot_spike(spk[0], 1, F1 * ts), dot_real(F2 * ts, F1), plif(F2 * ts))  # PLIF1、深度卷积（每个脉冲扇出 1）、逐点、PLIF2
    return plus(c, pool_spike(spk[1], F2), dot_real(2, F2), {"mult": 0, "add": 0, "cmp": 1, "special": 0, "mem": 0})  # 8 步平均、Dense、判决


def a2_front(K, params):
    """S2A-II 前端：共同基础滤波 + 4 频带 × 2 节滤波（100 Hz，1500 样本，30 电极）+ 逐试次缩放 + 空间组合 + 平方 + 尾随平均 + 对数比。"""
    c = plus(eeg_common(params), sos(8, 1500, 30), ref_std(30, 300), scale(4 * 30 * 1300))  # 前端与缩放（4 频带 × 任务 1000 + 参考 300）
    c = plus(c, dot_real(4 * K * 1300, 30, bias=False), scale(4 * K * 1300))  # 空间组合（任务 + 参考）与平方（乘法）
    run = {"mult": 4 * K * 100, "add": 4 * K * (999 + 95), "cmp": 0, "special": 0, "mem": 4 * K * 1000}  # 与前向相同：累加和 999 次加法；100 个取点中 95 个做 c[t]−c[t−50]；每个取点乘 1/n
    refm = {"mult": 4 * K, "add": 4 * K * 299, "cmp": 0, "special": 0, "mem": 0}  # 参考窗平均
    logs = {"mult": 0, "add": 4 * K * 100, "cmp": 4 * K * 101, "special": 4 * K * 101, "mem": 0}  # max(·,ε)、ln、相减
    return plus(c, run, refm, logs)  # 返回


def route2_layers(n_in, T, layers, rec):
    """路线二两层（32 → 16）+ LI。layers = [第 1 层信息, 第 2 层信息]（counts、last 为逐试次数组）；rec = (第 1 层循环, 第 2 层循环)。"""
    s1, s2 = layers[0]["counts"], layers[1]["counts"]  # 脉冲数
    c = plus(dot_real(32 * T, n_in), plif(32 * T))  # 第 1 层：实数输入
    if rec[0]:
        c = plus(c, dot_spike(s1 - layers[0]["last"], 32))  # 第 1 层循环（最后一步的脉冲没有下一次更新）
    c = plus(c, dot_spike(s1, 16, 16 * T), plif(16 * T))  # 第 2 层：脉冲输入
    if rec[1]:
        c = plus(c, dot_spike(s2 - layers[1]["last"], 16))  # 第 2 层循环
    return plus(c, dot_spike(s2, 2, 2 * T), li(T))  # 读出与 LI


def arm_ops(arm, setting, inherit, dlp, params, layers):
    """逐试次五类计数（数组）。layers 来自 train.infer（按 PLIF 层注册顺序）。"""
    e = dlp["route1"]["eeg_branch"]  # R1-A 设置
    if arm in ("S2A-I", "S2B-I", "S2C-FEAT-I"):
        F1, D, F2 = inherit["R1-A"]["F1_D_F2"]; G1, G2 = inherit["R2-B"]["F1"], inherit["R2-B"]["F2"]  # 继承的大小
    if arm == "S2A-I":
        return plus(eeg_common(params), ref_std(30, 300), scale(30 * 1000), eegnet(geom_eeg(e), F1, D, F2, "plif", [L["steps"] for L in layers]))  # 返回
    if arm == "S2B-I":
        return plus(nirs_common(params), b_input(), zstd(72 * 100), fnirsnet(G1, G2, "plif", [L["counts"] for L in layers]))  # 返回
    if arm == "S2A-II":
        return plus(a2_front(setting["K"], params), route2_layers(4 * setting["K"], 100, layers, (False, setting["rec2"])))  # 返回
    if arm == "S2B-II":
        return plus(nirs_common(params), b_input(), ld_input(), zstd(144 * 20), route2_layers(144, 20, layers, (setting["rec1"], False)))  # 返回
    if arm == "S2C-FEAT-I":  # 两分支去掉各自 Dense/判决，再加拼接 Dense + 判决
        a = eegnet(geom_eeg(e), F1, D, F2, "plif", [L["steps"] for L in layers[:2]]); b = fnirsnet(G1, G2, "plif", [L["counts"] for L in layers[2:]])  # 两分支
        L2 = (1000 // e["pool1"]) // e["pool2"]  # 展平长度
        strip = plus(dot_real(2, F2 * L2), dot_real(2, G2), {"mult": 0, "add": 0, "cmp": 2, "special": 0, "mem": 0})  # 分支内不执行的部分
        return minus(plus(eeg_common(params), ref_std(30, 300), scale(30 * 1000), nirs_common(params), b_input(), zstd(72 * 100), a, b,
                          dot_real(2, F2 * L2 + G2), {"mult": 0, "add": 0, "cmp": 1, "special": 0, "mem": 0}), strip)  # 返回
    if arm == "S2C-FEAT-II":  # A 两层 + B 两层（无各自读出）+ 共享 LI（100 步，B 读出只在 20 个步上有输入）
        A, B = setting["A"], setting["B"]  # 设置
        la, lb = layers[:2], layers[2:]  # 两分支的层
        a = minus(route2_layers(4 * A["K"], 100, la, (False, A["rec2"])), plus(dot_spike(la[1]["counts"], 2, 2 * 100), li(100)))  # 去掉 A 自己的读出
        b = minus(route2_layers(144, 20, lb, (B["rec1"], False)), plus(dot_spike(lb[1]["counts"], 2, 2 * 20), li(20)))  # 去掉 B 自己的读出
        shared = plus(dot_spike(la[1]["counts"], 2, 2 * 100), dot_spike(lb[1]["counts"], 2), li(100))  # 共享读出（偏置每主时钟步一次）
        return plus(a2_front(A["K"], params), nirs_common(params), b_input(), ld_input(), zstd(144 * 20), a, b, shared)  # 返回
    raise RuntimeError(f"{arm} 没有直接计数（C-DEC 由两路相加）")  # 停止


def minus(a, b):
    return {k: a[k] - b[k] for k in KEYS}  # 逐类相减


def b_input():
    """fNIRS 任务窗减参考窗均值（72 路：参考 30 点均值 + 任务 100 点减法）。"""
    return {"mult": 72, "add": 72 * 29 + 72 * 100, "cmp": 0, "special": 0, "mem": 0}  # 返回


def ld_input():
    """B-II：5 点块平均（每块 4 次加法 + 1 次乘法）与差分（每步 1 次减法），72 路 × 20 步。"""
    return {"mult": 72 * 20, "add": 72 * 20 * 4 + 72 * 20, "cmp": 0, "special": 0, "mem": 0}  # 返回


def dec_combine():
    """C-DEC：两路 softmax（每路 2 次 exp、1 次加法、1 次除法）+ 平均（1 次加法、1 次乘法）+ 判决。"""
    return {"mult": 1, "add": 3, "cmp": 1, "special": 6, "mem": 0}  # 返回


def reference_ops(group, inherit, dlp, params):
    """同组参照的逐试次计数（与数据无关，固定值）：A = R1-A；B = R2-B；C = R1-C-DEC = 同折 R1-A + R1-B（EEGNet 的 fNIRS 适配，Kf 逐折继承）+ 组合。"""
    e, n = dlp["route1"]["eeg_branch"], dlp["route1"]["fnirs_branch"]  # 设置
    F1, D, F2 = inherit["R1-A"]["F1_D_F2"]  # R1-A
    A = plus(eeg_common(params), ref_std(30, 300), scale(30 * 1000), eegnet(geom_eeg(e), F1, D, F2, "elu"))  # R1-A
    if group == "A":
        return A  # 返回
    if group == "B":
        G1, G2 = inherit["R2-B"]["F1"], inherit["R2-B"]["F2"]  # R2-B
        return plus(nirs_common(params), b_input(), zstd(72 * 100), fnirsnet(G1, G2, "sigmoid"))  # 返回
    H1, HD, H2 = inherit["R1-B"]["F1_D_F2"]  # R1-B
    B1 = plus(nirs_common(params), b_input(), zstd(72 * 100), eegnet(geom_nirs_r1(n, inherit["R1-B"]["Kf"]), H1, HD, H2, "elu"))  # R1-B
    strip = {"mult": 0, "add": 0, "cmp": 2, "special": 0, "mem": 0}  # 两路各自的判决不执行
    return minus(plus(A, B1, dec_combine()), strip)  # R1-C-DEC


def snn3_network(C, T, M, G, K, D, spikes):  # SNN3 网络部分计数
    """逐被接受试次：空间、FIR、N3、分段计数、读出。"""  # 函数说明
    n_ch = 2 * M if D == 1 else 4 * M  # 神经元数
    spatial = dot_real(T * M, C, bias=False)  # 空间 1×1
    fir = {"mult": T * 2 * M * K, "add": T * 2 * M * K, "cmp": 0, "special": 0, "mem": T * 2 * M * K}  # FIR
    neuron = {"mult": 2 * T * n_ch, "add": 3 * T * n_ch, "cmp": D * T * n_ch, "special": 0, "mem": T * n_ch}  # 神经元
    count = {"mult": 0, "add": spikes, "cmp": 0, "special": n_ch * G, "mem": 0}  # 分段计数
    readout = plus(dot_real(2, n_ch * G, bias=True), {"mult": 0, "add": 0, "cmp": 1, "special": 1, "mem": 0})  # 读出与 softmax
    return plus(spatial, fir, neuron, count, readout)  # 返回


def arm_ops3(arm, setting, params, layers):  # SNN3 逐试次计数
    """layers 来自 train.infer，只有一个神经元层。"""  # 函数说明
    spikes = layers[0]["counts"]  # 脉冲数
    plif = arm.endswith("-PLIF")  # PLIF 臂
    M, G, K = setting["M"], setting["G"], setting["K"]  # 候选
    C, T = (30, 1000) if arm.startswith("S3-A") else (72, 100)  # 输入尺寸
    D = 1 if plif else 2  # 最大发放数
    net = snn3_network(C, T, M, G, K, D, spikes)  # 网络
    if arm.startswith("S3-A"):  # A 前端
        return plus(eeg_common(params), ref_std(30, 300), scale(30 * 1000), net)  # 返回
    return plus(nirs_common(params), b_input(), zstd(72 * 100), net)  # B 前端
