"""合成数据。格式与真实数据的 Session 完全相同，用来在不碰真实数据的情况下检验整条流水线。"""
import numpy as np  # 数值计算
from scipy.stats import gamma  # 血流反应曲线
from .data_io import Session, load_channel_map  # 与真实数据相同的数据结构、冻结的通道映射

_CHMAP = load_channel_map()  # 通道名与真实数据完全相同，合成数据也要通过同样的输入核对
EEG_NAMES = list(_CHMAP["eeg_names"])  # 32 个脑电通道名（30 个头皮电极 + VEOG、HEOG）
NIRS_NAMES = list(_CHMAP["nirs_intensity_names"])  # 72 列 fNIRS 通道名：先 760 nm 后 850 nm


def forward_intensity(hbo_um, hbr_um, i0, params):
    """由浓度变化（微摩尔每升）按冻结的转换常数正向算出光强，用于检验代码能否把浓度解回来。"""
    npar = params["nirs"]  # fNIRS 参数
    ext = np.asarray(npar["extinction_decadic_M_inverse_cm_inverse"], dtype=np.float64)  # 消光系数
    amat = np.log(10.0) * np.diag(npar["distance_cm"] * np.asarray(npar["ppf"], dtype=np.float64)) @ ext  # 光密度 = amat × 浓度
    c_o, c_r = hbo_um / npar["output_scale_M_to_uM"], hbr_um / npar["output_scale_M_to_uM"]  # 换回摩尔每升
    od760 = amat[0, 0] * c_o + amat[0, 1] * c_r  # 760 nm 的光密度变化
    od850 = amat[1, 0] * c_o + amat[1, 1] * c_r  # 850 nm 的光密度变化
    return np.concatenate([i0[:36] * np.exp(-od760), i0[36:] * np.exp(-od850)], axis=1)  # 光强 = 参考光强 × exp(−光密度)


def make_session(subject, original_session, params, seed, eeg_effect=0.0, nirs_effect=0.0, n_trials=20,
                 negative_at=None, nan_eeg_at=None):
    """生成一段合成记录。eeg_effect 和 nirs_effect 控制心算试验里埋入的效应大小，0 表示两类没有差别。"""
    rng = np.random.default_rng(seed)  # 固定种子
    fs_e, fs_n = 200.0, 10.0  # 两种采样率
    gap = rng.uniform(27.0, 29.0, size=n_trials)  # 相邻任务开始的间隔（秒）
    onset_e = 30.0 + np.concatenate([[0.0], np.cumsum(gap[:-1])])  # 脑电时钟下的任务开始（秒）
    onset_n = onset_e + 51.3  # fNIRS 时钟的起点不同，这里固定差 51.3 秒
    dur_e, dur_n = onset_e[-1] + 40.0, onset_n[-1] + 40.0  # 两段记录各自的长度
    labels = np.concatenate([rng.permutation([0, 1]) for _ in range(n_trials // 2)])  # 每对一类一次，先后随机
    ne, nn = int(dur_e * fs_e), int(dur_n * fs_n)  # 样本数
    te = np.arange(ne) / fs_e  # 脑电时间轴
    eeg = rng.normal(0, 8.0, size=(ne, 32))  # 白噪声背景，微伏
    alpha_amp = np.full(ne, 6.0)  # 10 Hz 节律的幅度
    for k in range(n_trials):  # 逐次试验
        if labels[k] == 1:  # 心算试验
            m = (te >= onset_e[k]) & (te < onset_e[k] + 10.0)  # 任务窗
            alpha_amp[m] = 6.0 * (1.0 - eeg_effect)  # 节律幅度按效应大小减弱
    eeg[:, :10] += (alpha_amp * np.sin(2 * np.pi * 10.0 * te))[:, None]  # 前 10 个电极带这个节律
    eeg += 3.0  # 加一个直流偏置，检验高通和初始化
    tn = np.arange(nn) / fs_n  # fNIRS 时间轴
    th = np.arange(0, 32.05, 0.1)  # 反应函数时间轴
    h = gamma.pdf(th, 6) - gamma.pdf(th, 16) / 6.0  # 双伽马
    box = np.zeros(nn)  # 心算任务的方波
    for k in range(n_trials):  # 逐次试验
        if labels[k] == 1:  # 心算试验
            box[(tn >= onset_n[k]) & (tn < onset_n[k] + 10.0)] = 1.0  # 任务期间为 1
    resp = np.convolve(box, h)[:nn]  # 方波与反应函数卷积
    resp = resp / max(resp.max(), 1e-12)  # 归一到峰值 1
    hbo = rng.normal(0, 0.05, size=(nn, 36)) + 0.02 * tn[:, None] / 60.0  # 噪声加缓慢漂移（微摩尔每升）
    hbo[:, :9] += nirs_effect * resp[:, None]  # 前 9 个通道带任务反应
    hbr = rng.normal(0, 0.03, size=(nn, 36))  # 脱氧血红蛋白的噪声
    hbr[:, :9] -= 0.3 * nirs_effect * resp[:, None]  # 前 9 个通道：脱氧反向、幅度较小
    i0 = rng.uniform(0.15, 0.45, size=72)  # 各列的参考光强（伏）
    inten = forward_intensity(hbo, hbr, i0, params)  # 正向算出光强
    if negative_at is not None:  # 需要埋入负光强时
        ch, t_sec = negative_at  # 通道和时刻
        inten[int(t_sec * fs_n), ch] = -0.001  # 在指定时刻放一个负值
    if nan_eeg_at is not None:  # 需要埋入脑电非有限值时
        ch, t_sec = nan_eeg_at  # 通道和时刻
        eeg[int(t_sec * fs_e), ch] = np.nan  # 放一个缺失值
    y2 = np.stack([labels, 1 - labels]).astype(int)  # 独热标签：第 1 行心算、第 2 行静息，与真实文件相同
    return Session(subject=subject, original_session=original_session, eeg=eeg, eeg_fs=fs_e, eeg_names=list(EEG_NAMES),
                   eeg_onset_ms=np.round(onset_e * 1000.0), eeg_codes=np.where(labels == 1, 16, 32),
                   nirs=inten, nirs_fs=fs_n, nirs_names=list(NIRS_NAMES),
                   nirs_onset_ms=np.round(onset_n * 1000.0), nirs_codes=np.where(labels == 1, 1, 2),
                   eeg_y=y2.copy(), nirs_y=y2.copy(), nirs_wavelengths=[760, 850])  # 打包成与真实数据相同的结构


def make_subject(subject, params, seed, **kw):
    """生成一名合成被试的三个目标段（原始段号 2、4、6）。"""
    return [make_session(subject, s, params, seed * 100 + s, **kw) for s in params["data"]["original_target_sessions"]]  # 三段各用不同种子
