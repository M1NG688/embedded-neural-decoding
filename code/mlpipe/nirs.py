"""fNIRS：光强有效性与通道锁存、光密度、浓度转换、因果低通、N1/N2/N3 特征、参考窗对照、噪声诊断。"""
import numpy as np  # 数值计算
from scipy import signal  # 滤波
from scipy.stats import gamma  # 构造固定的血流反应模板
from . import filters  # 本项目的因果滤波
from .eeg import onset_index  # 与脑电相同的取样规则

N_PHYS = 36  # 物理通道数；前 36 列为 760 nm，后 36 列为 850 nm


def preprocess_nirs(intensity, fs, params):
    """对一整段光强做因果处理，返回低通后的浓度（样本 × 72：36 个 HbO 后接 36 个 HbR）和各物理通道的失效起点。"""
    npar = params["nirs"]  # 冻结参数里的 fNIRS 部分
    n = intensity.shape[0]  # 样本数
    start = int(npar["concentration_and_filter_start_index_zero_based"])  # 转换和低通的起点（零基 10）
    bad = ~np.isfinite(intensity) | (intensity <= 0)  # 非有限或非正的光强
    bad_phys = bad[:, :N_PHYS] | bad[:, N_PHYS:]  # 任一波长有问题，物理通道即有问题
    invalid_from = np.where(bad_phys.any(axis=0), bad_phys.argmax(axis=0), n)  # 每个物理通道的失效起点；没有则为 n
    i0 = intensity[:start].mean(axis=0)  # 最初 10 个样本的平均光强（首秒有问题的通道已在上一行被锁存）
    safe = np.where(bad, np.nan, intensity)  # 有问题的样本记为缺失，不取绝对值
    with np.errstate(invalid="ignore", divide="ignore"):  # 缺失值参与运算时不报警
        od = -np.log(safe / i0)  # 自然对数光密度变化
    for c in np.flatnonzero(invalid_from < n):  # 对被锁存的物理通道
        od[int(invalid_from[c]):, [c, c + N_PHYS]] = np.nan  # 从失效时刻起到本段结束，两个波长都记为缺失
    ext = np.asarray(npar["extinction_decadic_M_inverse_cm_inverse"], dtype=np.float64)  # 消光系数：行为 760/850，列为 HbO/HbR
    amat = np.log(10.0) * np.diag(npar["distance_cm"] * np.asarray(npar["ppf"], dtype=np.float64)) @ ext  # 光密度 = amat × 浓度
    inv = np.linalg.inv(amat)  # 求逆，由两个波长的光密度解出两种浓度
    scale = float(npar["output_scale_M_to_uM"])  # 摩尔每升换成微摩尔每升
    hbo = (inv[0, 0] * od[:, :N_PHYS] + inv[0, 1] * od[:, N_PHYS:]) * scale  # 氧合血红蛋白浓度变化
    hbr = (inv[1, 0] * od[:, :N_PHYS] + inv[1, 1] * od[:, N_PHYS:]) * scale  # 脱氧血红蛋白浓度变化
    conc = np.concatenate([hbo, hbr], axis=1)  # 36 个 HbO 后接 36 个 HbR
    filt = _filter_concentration(conc, fs, npar, start)
    return {"raw": intensity, "filt": filt, "invalid_from": invalid_from, "fs": fs, "i0": i0}  # 打包返回


def _filter_concentration(conc, fs, npar, start):
    """从浓度起点执行共用的因果低通。"""
    filt = np.full_like(conc, np.nan)  # 低通后的浓度；前 10 个位置保持“未初始化”
    sos = filters.lowpass_stage(fs, npar["filter"]["hz"], npar["filter"]["order"])  # 0.2 Hz 二阶低通
    filt[start:] = filters.run_cascade(conc[start:], [sos])  # 从第 11 个样本开始，用首个有效浓度做稳态初始化
    return filt


def preprocess_session(sess, params):
    """保留 D0 光强入口，并支持经核对的厂商 HbO/HbR 浓度。"""
    if sess.nirs_source == "intensity":
        return preprocess_nirs(sess.nirs, sess.nirs_fs, params)
    if sess.nirs_source != "concentration_mmol_L":
        raise ValueError(f"未知 fNIRS 输入类型：{sess.nirs_source}")
    raw, fs = sess.nirs, sess.nirs_fs  # 已核对单位和列配对
    npar = params["nirs"]
    n, columns = raw.shape
    half = columns // 2
    # 从每个参考窗和任务窗开始核对非有限值，段内一旦触发便锁存。
    monitored = np.zeros(n, dtype=bool)
    ref, task = (params["windows"][key] for key in ("reference_seconds", "task_seconds"))
    for time_ms in sess.nirs_onset_ms:
        m0 = onset_index(time_ms, fs)
        for a, b in (ref, task):
            monitored[max(0, m0 + round(a * fs)):m0 + round(b * fs)] = True
    bad = ~np.isfinite(raw)
    bad_phys = (bad[:, :half] | bad[:, half:]) & monitored[:, None]
    invalid_from = np.where(bad_phys.any(axis=0), bad_phys.argmax(axis=0), n)
    conc = raw * npar["concentration_scale_to_uM"]  # mmol/L → µM
    for col in np.flatnonzero(bad.any(axis=0)):
        # 窗外的缺失仅为滤波推进取前值，不把坏样本写回原始数据。
        previous = np.maximum.accumulate(np.where(bad[:, col], -1, np.arange(n)))
        missing = np.flatnonzero(bad[:, col])
        past = previous[missing]
        conc[missing, col] = np.where(past >= 0, conc[np.maximum(past, 0), col], 0.0)
    start = int(npar["concentration_and_filter_start_index_zero_based"])
    filt = _filter_concentration(conc, fs, npar, start)
    return {"raw": raw, "filt": filt, "invalid_from": invalid_from, "fs": fs}


def hrf_template(fs, params):
    """N3 用的固定模板：双伽马反应函数与 10 秒方波卷积，再经同一个低通（零初始状态），取前 100 点。"""
    npar = params["nirs"]  # fNIRS 参数
    t0, t1, dt = npar["N3"]["kernel_grid_seconds"]  # 反应函数的时间网格：0 到 32 秒，步长 0.1
    t = np.arange(t0, t1 + dt / 2, dt)  # 时间点
    h = gamma.pdf(t, 6, scale=1) - gamma.pdf(t, 16, scale=1) / 6.0  # 双伽马
    h = h / h.sum()  # 离散求和归一
    box = np.ones(int(round(10 * fs)))  # 10 秒方波
    full = np.convolve(box, h)  # 卷积
    sos = filters.lowpass_stage(fs, npar["filter"]["hz"], npar["filter"]["order"])  # 与信号相同的低通
    return signal.sosfilt(sos, full)[: len(box)]  # 零初始状态滤波后取前 100 点


def _slope(y, fs):
    """带截距的最小二乘斜率（每秒）。y 的第 0 维是时间。"""
    t = np.arange(y.shape[0]) / fs  # 时间轴，从 0 开始
    tc = t - t.mean()  # 去均值
    return (tc[:, None] * (y - y.mean(axis=0))).sum(axis=0) / (tc ** 2).sum()  # 协方差除以方差


def nirs_trial(pre, time_ms, params, template):
    """计算一次试验的 fNIRS 特征。返回各特征（72 个血红蛋白通道 × 若干量）和 36 个物理通道的有效性。"""
    npar = params["nirs"]  # fNIRS 参数
    fs = pre["fs"]  # 采样率
    m0 = onset_index(time_ms, fs)  # 任务开始样本
    ref = slice(m0 - int(round(5 * fs)), m0 - int(round(2 * fs)))  # 参考窗 [-5,-2)
    task = slice(m0, m0 + int(round(10 * fs)))  # 任务窗 [0,10)
    start = int(npar["concentration_and_filter_start_index_zero_based"])  # 浓度可用的起点
    if ref.start < start or task.stop > pre["filt"].shape[0]:  # 窗口越界或落在未初始化区
        raise RuntimeError("fNIRS 窗口超出可用范围")  # 停止
    x = pre["filt"]  # 低通后的浓度
    base = x[ref].mean(axis=0)  # 参考窗均值
    y = x[task] - base  # 减去参考窗均值
    mean = y.mean(axis=0)  # 任务窗均值
    n1 = np.stack([mean, _slope(y, fs)], axis=1)  # N1：均值、斜率
    yc = y - mean  # 去均值，用于中心矩
    m2 = (yc ** 2).mean(axis=0)  # 二阶中心矩（总体方差）
    floor = npar["N2"]["skew_kurt_zero_variance_floor_uM2"]  # 方差下限
    deg = ~(m2 > floor)  # 方差过小（或缺失）视为退化
    with np.errstate(invalid="ignore", divide="ignore"):  # 退化时的除法不报警
        skew = np.where(deg, 0.0, (yc ** 3).mean(axis=0) / m2 ** 1.5)  # 偏度，退化时记 0
        kurt = np.where(deg, 0.0, (yc ** 4).mean(axis=0) / m2 ** 2 - 3.0)  # 超额峰度，退化时记 0
    n2 = np.stack([y.max(axis=0), m2, skew, kurt], axis=1)  # N2：最大值、方差、偏度、超额峰度
    qc = template - template.mean()  # 模板去均值
    beta = (qc[:, None] * yc).sum(axis=0) / (qc ** 2).sum()  # 带截距回归中模板的系数
    n3 = np.stack([beta, mean], axis=1)  # N3：模板系数、均值
    ref_n = np.stack([base, _slope(x[ref], fs)], axis=1)  # 参考窗对照：绝对水平、参考窗内斜率（不减自身均值）
    raw = pre["raw"]  # 原始光强，用于平线检查
    flat_col = (np.ptp(raw[ref], axis=0) == 0) | (np.ptp(raw[task], axis=0) == 0)  # 每个波长列是否平线
    flat = flat_col[:N_PHYS] | flat_col[N_PHYS:]  # 任一波长平线，物理通道即无效
    valid = (pre["invalid_from"] >= task.stop) & ~flat  # 任务窗结束前未锁存且非平线
    valid_hb = np.concatenate([valid, valid])  # 两种色团共用物理通道的有效性
    for arr in (n1, n2, n3, ref_n):  # 无效通道的全部特征记为缺失
        arr[~valid_hb] = np.nan  # 之后由训练均值替代
    deg_hb = deg & valid_hb  # 只对有效通道记录数值退化
    return {"N1": n1, "N2": n2, "N3": n3, "REF_N": ref_n, "valid": valid, "degenerate": deg_hb, "m0": m0}  # 返回本次试验结果


def noise_diagnostic(intensity, names, params):
    """F01 第 2 条的描述性记录：每个物理通道的光密度一阶差分波动。只记录，不参与任何判定。"""
    start = int(params["nirs"]["concentration_and_filter_start_index_zero_based"])  # 首 10 个样本
    bad = ~np.isfinite(intensity) | (intensity <= 0)  # 非有限或非正
    i0 = intensity[:start].mean(axis=0)  # 首 10 个样本均值
    with np.errstate(invalid="ignore", divide="ignore"):  # 缺失时不报警
        od = -np.log(np.where(bad, np.nan, intensity) / i0)  # 自然对数光密度；有问题的样本记缺失，不取绝对值
    diff = np.diff(od, axis=0)  # 相邻差分
    std = np.full(od.shape[1], np.nan)  # 每列的差分标准差
    cnt = np.isfinite(diff).sum(axis=0)  # 每列有效差分数
    for j in range(od.shape[1]):  # 逐列
        d = diff[np.isfinite(diff[:, j]), j]  # 只取有限的差分
        if d.size > 0:  # 有有效差分
            std[j] = d.std()  # 总体标准差
    finite = std[np.isfinite(std)]  # 有限的指标
    denom = float(np.median(finite)) if finite.size else np.nan  # 同段 72 列指标的中位数
    ok = np.isfinite(denom) and denom > 0  # 分母是否可用
    rows = []  # 逐物理通道的记录
    for c in range(N_PHYS):  # 36 个物理通道
        r760 = std[c] / denom if ok and np.isfinite(std[c]) else np.nan  # 760 nm 的比值
        r850 = std[c + N_PHYS] / denom if ok and np.isfinite(std[c + N_PHYS]) else np.nan  # 850 nm 的比值
        both = np.isfinite(r760) and np.isfinite(r850)  # 两个波长都可用
        reason = "" if both else ("分母不可用" if not ok else "某波长无有效差分")  # 不可用的原因
        rows.append({
            "physical_channel_index": c,  # 物理通道序号
            "physical_channel_name": names[c].replace("lowWL", ""),  # 物理通道名
            "od_diff_std_760": std[c], "od_diff_std_850": std[c + N_PHYS],  # 两个波长的原始指标
            "valid_diff_count_760": int(cnt[c]), "valid_diff_count_850": int(cnt[c + N_PHYS]),  # 有效差分数
            "session_median_72": denom,  # 分母
            "ratio_760": r760, "ratio_850": r850,  # 两个波长的比值
            "ratio_physical_max": max(r760, r850) if both else np.nan,  # 物理通道取两者较大值
            "has_nonpositive": bool((intensity[:, c] <= 0).any() or (intensity[:, c + N_PHYS] <= 0).any()),  # 是否出现过非正光强
            "unavailable_reason": reason,  # 不可用原因（可用时为空）
        })  # 加入记录
    return rows  # 返回 36 条记录
