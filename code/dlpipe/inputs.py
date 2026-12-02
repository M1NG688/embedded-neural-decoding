"""第二阶段的网络输入（DL-01 v1.1 第 3 节、第 6 节）。前端完全复用第一阶段已审核的 mlpipe 函数，不改。
每名被试得到：第一阶段的特征表（身份、有效性、接受条件都与第一阶段相同）+ 与其逐行对应的网络输入数组。"""
import math  # 向上取整
import numpy as np  # 数值计算
from mlpipe import eeg as eegmod, nirs as nirsmod  # 第一阶段的前端
from mlpipe.featuretable import build_subject_table  # 第一阶段的特征表（提供身份、有效性、接受条件）
from mlpipe.data_io import validate_session  # 输入核对

FS_DL = 100  # 网络输入的 EEG 采样率
SIGMA_FLOOR = 1e-6  # 参考窗标准差下限（微伏）


def onset_100(time_ms):
    """100 Hz 下的任务开始样本：⌈t×100/1000 − 1e−9⌉（DL-01 3.1 第 1 条）。"""
    return int(math.ceil(time_ms * FS_DL / 1000.0 - 1e-9))  # 返回


def decimate(base):
    """在全段 200 Hz 基础滤波输出上取偶数下标，得到 100 Hz（降采样算模型第一层，不做任何算术）。"""
    return base[::2]  # 每隔一个样本取一个


def window_offsets(params, fs):
    """把冻结方案中的参考窗与任务窗转换成相对起点的样本偏移。"""
    windows = params["windows"]  # 时间窗定义，单位为秒
    ref_start, ref_stop = (int(round(s * fs)) for s in windows["reference_seconds"])
    task_start, task_stop = (int(round(s * fs)) for s in windows["task_seconds"])
    return ref_start, ref_stop, task_start, task_stop  # 四个半开窗口边界


def baseline_correct(task, ref, valid):
    """EEG 参考窗基线校正：每个有效通道的任务窗除以它在参考窗内的总体标准差（下限 1e−6）。
    task: 通道×1000，ref: 通道×300，valid: 通道。无效通道按掩码直接赋 0，不参与算术。返回（校正后的输入, 触及下限的通道标记）。"""
    out = np.zeros_like(task, dtype=np.float64)  # 先全部置 0
    hit = np.zeros(task.shape[0], dtype=bool)  # 触及下限
    for c in np.flatnonzero(valid):  # 只处理有效通道
        if not (np.isfinite(task[c]).all() and np.isfinite(ref[c]).all()):  # 有效通道出现非有限值
            raise RuntimeError("有效 EEG 通道出现非有限值，已停止")  # 视为输入错误
        sd = float(ref[c].std())  # 参考窗总体标准差（ddof=0）
        hit[c] = sd <= SIGMA_FLOOR  # 是否触及下限
        out[c] = task[c] / max(sd, SIGMA_FLOOR)  # 除以标准差
    return out, hit  # 返回


def build_dl_subject(sessions, params, chmap):
    """一名被试的第一阶段特征表 + 网络输入。返回 (table, inputs)。inputs 的每个数组第 0 维与 table 的行一一对应：
    eeg (试验, 30, 1000)、eog (试验, 2, 1000)、eeg_ref (试验, 30, 300)、nirs (试验, 72, 100)、nirs_ref (试验, 72, 30)，
    以及 DL 专用的有效性 eeg_valid_dl、eog_valid_dl（在第一阶段有效性的基础上，再要求 100 Hz 窗口内未失效）和下限标记。"""
    table, _ = build_subject_table(sessions, params, chmap)  # 与第一阶段完全相同的表
    ep = params["eeg"]  # 脑电参数
    er0, er1, et0, et1 = window_offsets(params, FS_DL)  # EEG 网络的样本偏移
    acc = {k: [] for k in ("eeg", "eog", "eeg_ref", "nirs", "nirs_ref", "eeg_valid_dl", "eog_valid_dl", "eeg_sigma_floor", "eog_sigma_floor", "n0_100")}  # 累积
    row = 0  # 表中的行号
    template = None  # N3 模板（只为调用 nirs_trial 取有效性与 m0）
    for sess in sessions:  # 逐段（顺序与 build_subject_table 相同）
        y = validate_session(sess, params, chmap)  # 输入核对
        names = sess.eeg_names  # 通道名
        eog_idx = [names.index(c) for c in ep["eog_channels"]]  # 眼电
        brain_idx = [i for i in range(len(names)) if i not in eog_idx]  # 头皮电极
        epre = eegmod.preprocess_eeg(sess.eeg, sess.eeg_fs, params)  # 与第一阶段相同的因果前端
        npre = nirsmod.preprocess_session(sess, params)  # 与第一阶段相同的 fNIRS 处理
        nr0, nr1, nt0, nt1 = window_offsets(params, sess.nirs_fs)  # fNIRS 的样本偏移
        if template is None:  # 模板
            template = nirsmod.hrf_template(sess.nirs_fs, params)  # 生成
        b100 = decimate(epre["base"])  # 100 Hz 的基础滤波信号（样本 × 32）
        for k in range(len(y)):  # 逐次试验
            if int(table["trial_ordinal"][row]) != k + 1 or int(table["original_session"][row]) != sess.original_session:  # 行对应核对
                raise RuntimeError("网络输入与第一阶段特征表的行不对应")  # 停止
            n0 = onset_100(sess.eeg_onset_ms[k])  # 100 Hz 任务开始
            if n0 + er0 < 0 or n0 + et1 > b100.shape[0]:  # 窗口越界
                raise RuntimeError("EEG 100 Hz 窗口超出记录范围")  # 停止
            stop200 = 2 * (n0 + et1)  # 100 Hz 任务窗结束对应的 200 Hz 样本
            alive = epre["invalid_from"] >= stop200  # 100 Hz 窗口内没有失效（比第一阶段的窗口最多晚 1 个 200 Hz 样本）
            ev = table["eeg_valid"][row] & alive[brain_idx]  # 头皮电极的 DL 有效性
            gv = table["eog_valid"][row] & alive[eog_idx]  # 眼电的 DL 有效性
            task = b100[n0 + et0:n0 + et1].T  # 通道 × 任务窗样本
            ref = b100[n0 + er0:n0 + er1].T  # 通道 × 参考窗样本
            e_in, e_hit = baseline_correct(task[brain_idx], ref[brain_idx], ev)  # 头皮电极
            o_in, o_hit = baseline_correct(task[eog_idx], ref[eog_idx], gv)  # 眼电（R1-EOG 对照）
            eref = np.where(ev[:, None], ref[brain_idx], 0.0)  # EEG 参考窗原始值（R1-EEG-REF），无效通道按掩码置 0
            m0 = nirsmod.nirs_trial(npre, sess.nirs_onset_ms[k], params, template)["m0"]  # fNIRS 任务开始（与第一阶段相同）
            if int(m0) != int(table["nirs_m0"][row]):  # 与特征表一致
                raise RuntimeError("fNIRS 任务开始样本与特征表不一致")  # 停止
            x = npre["filt"]  # 低通后的 HbO/HbR（相对本段初始光强 I0 的浓度变化）
            nv = np.concatenate([table["nirs_valid"][row], table["nirs_valid"][row]])  # 72 路有效性（HbO、HbR 共用物理通道）
            seg_task = x[m0 + nt0:m0 + nt1].T  # 血红蛋白通道 × 任务窗样本
            seg_ref = x[m0 + nr0:m0 + nr1].T  # 血红蛋白通道 × 参考窗样本
            nt = np.zeros(seg_task.shape)  # 无效通道保留为 0
            nr = np.zeros(seg_ref.shape)  # 无效通道保留为 0
            for h in np.flatnonzero(nv):  # 只处理有效的路
                if not (np.isfinite(seg_task[h]).all() and np.isfinite(seg_ref[h]).all()):  # 有效路出现非有限值
                    raise RuntimeError("有效 fNIRS 通道出现非有限值，已停止")  # 视为输入错误
                nt[h] = seg_task[h] - seg_ref[h].mean()  # 任务窗减参考窗均值（与第一阶段 B 相同）
                nr[h] = seg_ref[h]  # 参考窗原始值（R1-NIRS-REF，不减本次试验参考均值）
            acc["eeg"].append(e_in); acc["eog"].append(o_in); acc["eeg_ref"].append(eref)  # 脑电三种输入
            acc["nirs"].append(nt); acc["nirs_ref"].append(nr)  # fNIRS 两种输入
            acc["eeg_valid_dl"].append(ev); acc["eog_valid_dl"].append(gv)  # DL 有效性
            acc["eeg_sigma_floor"].append(e_hit); acc["eog_sigma_floor"].append(o_hit)  # 下限标记
            acc["n0_100"].append(n0)  # 记录
            row += 1  # 下一行
    if row != len(table["label"]):  # 行数核对
        raise RuntimeError("网络输入的行数与特征表不一致")  # 停止
    inputs = {k: np.asarray(v) for k, v in acc.items()}  # 转成数组
    inputs["nirs_valid72"] = np.concatenate([table["nirs_valid"], table["nirs_valid"]], axis=1)  # 72 路有效性
    return table, inputs  # 返回
