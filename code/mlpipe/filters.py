"""因果滤波。全部用二阶节单向滤波，状态在一段记录内连续保持，不用双向滤波。"""
import numpy as np  # 数值计算
from scipy import signal  # 滤波器设计与滤波


def eeg_base_stages(fs, eeg_params):
    """按冻结参数生成脑电基础滤波的三级：高通、陷波、低通。返回二阶节列表。"""
    stages = []  # 依次存放每一级的二阶节
    for item in eeg_params["filter_order"]:  # 冻结参数里按顺序列出的三级
        if item["type"] == "butter_highpass":  # 巴特沃斯高通
            stages.append(signal.butter(item["order"], item["hz"], "highpass", fs=fs, output="sos"))  # 设计并加入
        elif item["type"] == "iirnotch":  # 陷波
            b, a = signal.iirnotch(item["hz"], item["Q"], fs=fs)  # 设计二阶陷波
            stages.append(signal.tf2sos(b, a))  # 转成二阶节后加入
        elif item["type"] == "butter_lowpass":  # 巴特沃斯低通
            stages.append(signal.butter(item["order"], item["hz"], "lowpass", fs=fs, output="sos"))  # 设计并加入
        else:  # 出现没见过的类型
            raise RuntimeError("未知的滤波器类型：" + str(item["type"]))  # 停止，不猜
    return stages  # 返回三级滤波器


def band_stages(fs, low_hz, high_hz, hp_order, lp_order):
    """一个频带 = 高通后串联低通，两者分开设计（F01 第 4 条：不能用一次带通设计代替）。"""
    hp = signal.butter(hp_order, low_hz, "highpass", fs=fs, output="sos")  # 该频带下限处的高通
    lp = signal.butter(lp_order, high_hz, "lowpass", fs=fs, output="sos")  # 该频带上限处的低通
    return [hp, lp]  # 先高通后低通


def lowpass_stage(fs, hz, order):
    """fNIRS 用的单级低通。"""
    return signal.butter(order, hz, "lowpass", fs=fs, output="sos")  # 返回二阶节


def run_cascade(x, stages):
    """把若干级滤波器依次作用在 x 上（时间在第 0 维）。每一级用“自己的第一个输入样本”做稳态初始化。"""
    y = np.asarray(x, dtype=np.float64)  # 统一用双精度
    for sos in stages:  # 逐级处理
        zi = signal.sosfilt_zi(sos)[:, :, None] * y[0][None, None, :]  # 稳态初始状态 × 该级首个输入样本（逐通道）
        y, _ = signal.sosfilt(sos, y, axis=0, zi=zi)  # 单向滤波，只用当前和过去的样本
    return y  # 返回滤波结果


def stage_gain(stages, freq_hz, fs):
    """计算若干级滤波器串联后在某个频率上的幅度增益，自检用。"""
    gain = 1.0  # 串联增益从 1 开始
    for sos in stages:  # 逐级相乘
        _, h = signal.sosfreqz(sos, worN=[freq_hz], fs=fs)  # 该级在指定频率的响应
        gain *= float(np.abs(h[0]))  # 乘上幅度
    return gain  # 返回总增益
