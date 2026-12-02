"""D 路线的合成数据：带运动想象段，并埋入一个已知的“脑电 → fNIRS”映射，用来检验生成器能否学到映射、验证指标是否算对。
格式与真实数据的 Session 完全相同；位置文件也是合成的，不读取任何真实文件。"""
import numpy as np  # 数值计算
from scipy.stats import gamma  # 血流反应曲线
from .data_io import Session  # 与真实数据相同的数据结构
from .synthetic import EEG_NAMES, NIRS_NAMES, forward_intensity  # 通道名与正向光强（与 ABC 合成数据共用）


def synthetic_montage(seed=5):
    """合成的位置：32 个电极和 36 个物理通道随机分布在单位球的上半部分，二维坐标取 (x, y)。"""
    rng = np.random.default_rng(seed)  # 固定种子

    def upper(n):  # 上半球上的 n 个点
        v = rng.normal(size=(n, 3))  # 随机方向
        v[:, 2] = np.abs(v[:, 2]) + 0.3  # 放到上半部分
        return v / np.linalg.norm(v, axis=1, keepdims=True)  # 归一到单位球

    npos = upper(36)  # 物理通道位置
    epos = upper(32)  # 电极位置
    epos[[EEG_NAMES.index("VEOG"), EEG_NAMES.index("HEOG")]] = np.nan  # 与真实位置文件相同：眼电位置为缺失
    return {"eeg_names": list(EEG_NAMES), "eeg_pos": epos,
            "nirs_names": [n[:-5] for n in NIRS_NAMES[:36]], "nirs_pos": npos, "nirs_xy": npos[:, :2].copy()}  # 与 load_montage 相同的格式


def channel_gain(montage):
    """已知映射里每个物理通道的反应增益：随位置平滑变化，在 0.3 到 1.0 之间。"""
    p = montage["nirs_pos"]  # 物理通道位置
    return 0.65 + 0.35 * np.tanh(2.0 * p[:, 0])  # 与 x 坐标单调相关


def make_d_session(subject, original_session, params, seed, montage, coupling=1.0, class_shift=0.5, n_trials=20):
    """生成一段带已知映射的合成记录。每次试验有一个强度 a（随类别平移，类内随机变化）：
    任务期间全部头皮电极的 10 Hz 节律按 a 减弱；每个物理通道的 HbO 反应为 增益×a×标准反应，HbR 为其 −0.3 倍。coupling=0 时 fNIRS 与 a 无关。"""
    rng = np.random.default_rng(seed)  # 固定种子
    fs_e, fs_n = 200.0, 10.0  # 两种采样率
    gap = rng.uniform(27.0, 29.0, size=n_trials)  # 相邻任务开始的间隔（秒）
    onset_e = 30.0 + np.concatenate([[0.0], np.cumsum(gap[:-1])])  # 脑电时钟下的任务开始
    onset_n = onset_e + 51.3  # fNIRS 时钟起点不同
    dur_e, dur_n = onset_e[-1] + 40.0, onset_n[-1] + 40.0  # 两段记录的长度
    labels = np.concatenate([rng.permutation([0, 1]) for _ in range(n_trials // 2)])  # 每对一类一次
    a = np.clip(0.25 + class_shift * labels + 0.5 * rng.uniform(size=n_trials), 0.0, 1.0)  # 每次试验的强度：类别平移 + 类内随机
    ne, nn = int(dur_e * fs_e), int(dur_n * fs_n)  # 样本数
    te = np.arange(ne) / fs_e  # 脑电时间轴
    eeg = rng.normal(0, 8.0, size=(ne, 32))  # 白噪声背景
    amp = np.full(ne, 6.0)  # 10 Hz 节律的幅度
    for k in range(n_trials):  # 逐次试验
        m = (te >= onset_e[k]) & (te < onset_e[k] + 10.0)  # 任务窗
        amp[m] = 6.0 * (1.0 - 0.8 * a[k])  # 按强度减弱
    eog = [EEG_NAMES.index(c) for c in params["eeg"]["eog_channels"]]  # 眼电通道不带节律
    brain = [i for i in range(32) if i not in eog]  # 头皮电极
    eeg[:, brain] += (amp * np.sin(2 * np.pi * 10.0 * te))[:, None]  # 全部头皮电极带这个节律
    eeg += 3.0  # 直流偏置
    tn = np.arange(nn) / fs_n  # fNIRS 时间轴
    th = np.arange(0, 32.05, 0.1)  # 反应函数时间轴
    h = gamma.pdf(th, 6) - gamma.pdf(th, 16) / 6.0  # 双伽马
    unit = np.convolve(np.ones(100), h)  # 单次 10 秒任务的反应
    h = h / unit.max()  # 归一到峰值 1
    drive = np.zeros(nn)  # 每次试验按强度加权的方波
    for k in range(n_trials):  # 逐次试验
        drive[(tn >= onset_n[k]) & (tn < onset_n[k] + 10.0)] = coupling * a[k]  # 任务期间为强度
    resp = np.convolve(drive, h)[:nn]  # 卷积
    g = channel_gain(montage)  # 通道增益
    hbo = rng.normal(0, 0.05, size=(nn, 36)) + resp[:, None] * g[None, :]  # HbO
    hbr = rng.normal(0, 0.03, size=(nn, 36)) - 0.3 * resp[:, None] * g[None, :]  # HbR
    inten = forward_intensity(hbo, hbr, rng.uniform(0.15, 0.45, size=72), params)  # 正向算出光强
    y2 = np.stack([labels, 1 - labels]).astype(int)  # 独热标签
    sess = Session(subject=subject, original_session=original_session, eeg=eeg, eeg_fs=fs_e, eeg_names=list(EEG_NAMES),
                   eeg_onset_ms=np.round(onset_e * 1000.0), eeg_codes=np.where(labels == 1, 16, 32),
                   nirs=inten, nirs_fs=fs_n, nirs_names=list(NIRS_NAMES),
                   nirs_onset_ms=np.round(onset_n * 1000.0), nirs_codes=np.where(labels == 1, 1, 2),
                   eeg_y=y2.copy(), nirs_y=y2.copy(), nirs_wavelengths=[760, 850])  # 打包
    return sess, a  # 返回记录和每次试验的强度（供自检核对）


def make_d_subject(subject, params, seed, montage, **kw):
    """一名合成被试：心算段（原第 2、4、6 段）和运动想象段（原第 1、3、5 段），映射相同。"""
    ma = [make_d_session(subject, s, params, seed * 100 + s, montage, **kw)[0] for s in (2, 4, 6)]  # 心算段
    mi = [make_d_session(subject, s, params, seed * 100 + s, montage, **kw)[0] for s in (1, 3, 5)]  # 运动想象段
    return ma, mi  # 返回
