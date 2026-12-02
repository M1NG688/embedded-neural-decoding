"""脑电：因果预处理、E1 与 E2 特征、眼电对照、参考窗对照、通道有效性。"""
import numpy as np  # 数值计算
from . import filters  # 本项目的因果滤波


def onset_index(time_ms, fs):
    """把任务开始时刻（毫秒）换成零基样本序号：ceil(t×fs/1000 − 1e−9)。"""
    return int(np.ceil(time_ms * fs / 1000.0 - 1e-9))  # 不早于任务开始时刻的第一个样本


def preprocess_eeg(x, fs, params):
    """对一整段脑电做因果预处理。返回基础滤波信号、三个频带信号、两阶差分和各通道的失效起点。"""
    ep = params["eeg"]  # 冻结参数里的脑电部分
    n, c = x.shape  # 样本数、通道数
    bad = ~np.isfinite(x)  # 非有限值的位置
    invalid_from = np.where(bad.any(axis=0), bad.argmax(axis=0), n)  # 每个通道第一次出现非有限值的样本；没有则记为 n
    safe = x.copy()  # 复制一份用于滤波
    for ch in np.flatnonzero(invalid_from < n):  # 对出现非有限值的通道
        k = int(invalid_from[ch])  # 失效起点
        safe[k:, ch] = safe[k - 1, ch] if k > 0 else 0.0  # 失效后保持最后一个有效值，避免滤波出现非有限值（这些样本不会被使用）
    base = filters.run_cascade(safe, filters.eeg_base_stages(fs, ep))  # 高通 → 陷波 → 低通
    bands = []  # 存放三个频带的信号
    for low, high in ep["E1"]["bands_hz"]:  # 逐个频带
        st = filters.band_stages(fs, low, high, ep["E1"]["per_band_highpass_order"], ep["E1"]["per_band_lowpass_order"])  # 高通串联低通
        bands.append(filters.run_cascade(base, st))  # 在基础滤波信号上再滤波
    d1 = np.full_like(base, np.nan)  # 一阶差分，首个样本没有过去值
    d1[1:] = (base[1:] - base[:-1]) * fs  # 当前减前一个，再乘采样率
    d2 = np.full_like(base, np.nan)  # 二阶差分，前两个样本不可用
    d2[2:] = (d1[2:] - d1[1:-1]) * fs  # 一阶差分的差分
    return {"raw": x, "base": base, "bands": bands, "d1": d1, "d2": d2, "invalid_from": invalid_from, "fs": fs}  # 打包返回


def _hjorth(base, d1, d2, sl, eps0, eps1, eps2):
    """在一个窗口内计算方差、移动性、复杂度，并返回是否触及下限。"""
    v0 = base[sl].var(axis=0)  # 信号的总体方差
    v1 = d1[sl].var(axis=0)  # 一阶差分的总体方差
    v2 = d2[sl].var(axis=0)  # 二阶差分的总体方差
    hit = (v0 <= eps0) | (v1 <= eps1) | (v2 <= eps2)  # 是否有量触及下限
    mob = np.sqrt(np.maximum(v1, eps1) / np.maximum(v0, eps0))  # 移动性，单位 1/秒
    comp = np.sqrt(np.maximum(v2, eps2) / np.maximum(v1, eps1)) / mob  # 复杂度，无量纲
    return v0, mob, comp, hit  # 返回三个量和下限标记


def eeg_trial(pre, time_ms, params):
    """计算一次试验的全部脑电量（32 列都算，之后再按通道名分开头皮电极和眼电）。"""
    ep = params["eeg"]  # 脑电参数
    fs = pre["fs"]  # 采样率
    n0 = onset_index(time_ms, fs)  # 任务开始样本
    ref = slice(n0 - int(round(5 * fs)), n0 - int(round(2 * fs)))  # 参考窗 [-5,-2)
    task = slice(n0, n0 + int(round(10 * fs)))  # 任务窗 [0,10)
    if ref.start < 2 or task.stop > pre["base"].shape[0]:  # 窗口越界，或碰到差分不可用的头两个样本
        raise RuntimeError("脑电窗口超出记录范围")  # 停止
    eps = ep["E1"]["eps_power_uV2"]  # 功率下限
    e1, ref_e1, e1_hit = [], [], np.zeros(pre["base"].shape[1], dtype=bool)  # E1、参考窗对照、下限标记
    for xb in pre["bands"]:  # 逐个频带
        p_task = np.mean(xb[task] ** 2, axis=0)  # 任务窗内平方的平均
        p_ref = np.mean(xb[ref] ** 2, axis=0)  # 参考窗内平方的平均
        e1_hit |= (p_task <= eps) | (p_ref <= eps)  # 记录触及下限
        e1.append(np.log(np.maximum(p_task, eps) / np.maximum(p_ref, eps)))  # 对数功率比
        ref_e1.append(np.log(np.maximum(p_ref, eps)))  # 参考窗的对数功率（不做比值），对照用
    e2p = ep["E2"]  # E2 参数
    eps0, eps1, eps2 = e2p["eps0_uV2"], e2p["eps1_uV2_per_s2"], e2p["eps2_uV2_per_s4"]  # 三个下限
    v0t, mt, ct, hit_t = _hjorth(pre["base"], pre["d1"], pre["d2"], task, eps0, eps1, eps2)  # 任务窗
    v0r, mr, cr, hit_r = _hjorth(pre["base"], pre["d1"], pre["d2"], ref, eps0, eps1, eps2)  # 参考窗
    e2 = np.stack([np.log(np.maximum(v0t, eps0) / np.maximum(v0r, eps0)), mt - mr, ct - cr], axis=1)  # 方差对数比、移动性差、复杂度差
    ref_e2 = np.stack([np.log(np.maximum(v0r, eps0)), mr, cr], axis=1)  # 参考窗的绝对量，对照用
    raw = pre["raw"]  # 原始信号，用于平线检查
    flat = (np.ptp(raw[ref], axis=0) == 0) | (np.ptp(raw[task], axis=0) == 0)  # 参考窗或任务窗内逐点相等
    valid = (pre["invalid_from"] >= task.stop) & ~flat  # 任务窗结束前没有失效，且不是平线
    return {
        "E1": np.stack(e1, axis=1),  # 通道 × 3 个频带
        "REF_E1": np.stack(ref_e1, axis=1),  # 通道 × 3
        "E2": e2,  # 通道 × 3
        "REF_E2": ref_e2,  # 通道 × 3
        "valid": valid,  # 每个通道在本次试验是否有效
        "deg_E1": e1_hit,  # 每个通道：E1 的功率是否触及下限（任一频带、任务窗或参考窗）
        "deg_E2": hit_t | hit_r,  # 每个通道：E2 的三个方差是否有任一触及下限（任务窗或参考窗）
        "n0": n0,  # 任务开始样本，供记录
    }  # 返回本次试验的脑电结果
