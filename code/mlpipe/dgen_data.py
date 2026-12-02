"""D 路线的数据准备（DGEN-01 v1.2 第 3、4 节）：空间对应、0.5 秒功率包络、生成目标。只做固定的因果处理，不拟合。"""
import os  # 路径
import numpy as np  # 数值计算
from scipy.io import loadmat  # 读取位置文件
from . import eeg as eegmod  # 脑电前处理（与 A 共用）
from . import nirs as nirsmod  # fNIRS 处理（与 B 共用）
from .data_io import validate_session  # 输入核对

N_BINS = 20  # 任务窗分成 20 格
BIN_SAMPLES = 100  # 每格 100 个脑电样本（0.5 秒）
N_PHYS = 36  # 物理通道数


def load_montage(raw_root, params, subjects):
    """读取各被试的电极与光极三维位置和二维坐标，断言全部一致后返回一份。"""
    d = params["data"]  # 数据路径模板
    ref = None  # 第一名被试的位置，作比较基准
    for s in subjects:  # 逐名被试
        e = loadmat(os.path.join(raw_root, d["eeg_path_template"].format(subject=s), "mnt.mat"), squeeze_me=True, struct_as_record=False)["mnt"]  # 脑电位置
        n = loadmat(os.path.join(raw_root, d["nirs_path_template"].format(subject=s), "mnt.mat"), squeeze_me=True, struct_as_record=False)["mnt"]  # fNIRS 位置
        cur = {"eeg_names": [str(c) for c in e.clab], "eeg_pos": np.asarray(e.pos_3d, float).T,  # 32 个电极的名称与三维位置
               "nirs_names": [str(c) for c in n.clab], "nirs_pos": np.asarray(n.pos_3d, float).T,  # 36 个物理通道的名称与三维位置
               "nirs_xy": np.stack([np.asarray(n.x, float), np.asarray(n.y, float)], axis=1)}  # 二维坐标
        if ref is None:  # 第一名
            ref = cur  # 作为基准
        elif cur["eeg_names"] != ref["eeg_names"] or cur["nirs_names"] != ref["nirs_names"] or \
                not np.array_equal(cur["eeg_pos"], ref["eeg_pos"], equal_nan=True) or not np.array_equal(cur["nirs_pos"], ref["nirs_pos"], equal_nan=True) or \
                not np.array_equal(cur["nirs_xy"], ref["nirs_xy"], equal_nan=True):  # 与基准不同（缺失位置也须一致）
            raise RuntimeError(f"被试{s}的电极或光极位置与被试{subjects[0]}不一致，已停止")  # 按协议停止
    eog = params["eeg"]["eog_channels"]  # 眼电通道名
    brain = [i for i, c in enumerate(ref["eeg_names"]) if c not in eog]  # 头皮电极
    bad_eeg = [ref["eeg_names"][i] for i in range(len(ref["eeg_names"])) if not np.isfinite(ref["eeg_pos"][i]).all()]  # 位置非有限的电极
    if any(c not in eog for c in bad_eeg) or not (np.isfinite(ref["eeg_pos"][brain]).all() and np.isfinite(ref["nirs_pos"]).all()
                                                   and np.isfinite(ref["nirs_xy"]).all()):  # 头皮电极与光极位置须有限（眼电位置在原文件中为缺失，且不进入生成器）
        raise RuntimeError("位置文件中头皮电极或光极的位置含非有限值：" + ",".join(bad_eeg))  # 停止
    ref["eeg_pos_nonfinite"] = bad_eeg  # 记录位置缺失的电极（应只有眼电）
    return ref  # 返回一份位置


def neighbour_matrix(montage, params):
    """每个 fNIRS 物理通道在 30 个头皮电极中取最近的 4 个，权重为 1/(距离+1e−5) 并归一化。返回 36×30 矩阵和近邻名单。"""
    eog = params["eeg"]["eog_channels"]  # 眼电通道名
    brain = [i for i, c in enumerate(montage["eeg_names"]) if c not in eog]  # 头皮电极的位置
    ep = montage["eeg_pos"][brain]  # 30 个头皮电极的三维位置
    W = np.zeros((N_PHYS, len(brain)))  # 权重矩阵
    names = []  # 近邻名单，供核对
    for c in range(N_PHYS):  # 逐个物理通道
        d = np.linalg.norm(ep - montage["nirs_pos"][c], axis=1)  # 到每个头皮电极的距离
        idx = np.argsort(d, kind="stable")[:4]  # 最近的 4 个
        w = 1.0 / (d[idx] + 1e-5)  # 距离倒数
        W[c, idx] = w / w.sum()  # 归一化到和为 1
        names.append([montage["eeg_names"][brain[j]] for j in idx])  # 记录近邻名称
    return W, names  # 返回


def trial_envelope(bands, n0, brain_idx, eps):
    """一次试验的 0.5 秒功率包络：只读取频带信号的参考窗 [n0−1000, n0−400) 和任务窗 [n0, n0+2000)。
    返回 30 个电极 × 3 个频带 × 20 格的对数功率比。"""
    env = np.empty((len(brain_idx), len(bands), N_BINS))  # 结果
    for b, xb in enumerate(bands):  # 逐个频带（E1 的三个带通输出）
        p_ref = np.mean(xb[n0 - 1000:n0 - 400, brain_idx] ** 2, axis=0)  # 参考窗 [-5,-2) 的平均功率
        seg = xb[n0:n0 + N_BINS * BIN_SAMPLES, brain_idx] ** 2  # 任务窗的平方
        p_bin = seg.reshape(N_BINS, BIN_SAMPLES, len(brain_idx)).mean(axis=1)  # 每格平均功率
        env[:, b, :] = np.log(np.maximum(p_bin, eps) / np.maximum(p_ref, eps)).T  # 对数功率比
    return env  # 返回


def build_d_subject(sessions, params, chmap):
    """对一名被试的若干段（心算段或运动想象段）提取 D 所需的量：功率包络、生成目标、有效性、标签和身份。"""
    ep = params["eeg"]  # 脑电参数
    eps = ep["E1"]["eps_power_uV2"]  # 功率下限（与 E1 相同）
    out = {k: [] for k in ("ENV", "YT", "eeg_valid", "nirs_valid", "subject", "original_session", "trial_ordinal", "label")}  # 逐试验累积
    template = None  # fNIRS 特征模板（这里只为调用同一段有效性代码）
    for sess in sessions:  # 逐段
        y = validate_session(sess, params, chmap)  # 输入核对（与 ABC 相同）
        names = sess.eeg_names  # 通道名
        eog_idx = [names.index(c) for c in ep["eog_channels"]]  # 眼电位置
        brain_idx = [i for i in range(len(names)) if i not in eog_idx]  # 头皮电极位置
        epre = eegmod.preprocess_eeg(sess.eeg, sess.eeg_fs, params)  # 与 A 完全相同的因果前端
        npre = nirsmod.preprocess_nirs(sess.nirs, sess.nirs_fs, params)  # 与 B 完全相同的 fNIRS 处理
        if template is None:  # 模板
            template = nirsmod.hrf_template(sess.nirs_fs, params)  # 生成
        for k in range(len(y)):  # 逐次试验
            et = eegmod.eeg_trial(epre, sess.eeg_onset_ms[k], params)  # 脑电有效性与任务开始样本
            env = trial_envelope(epre["bands"], et["n0"], brain_idx, eps)  # 30 个电极 × 3 个频带 × 20 格
            nt = nirsmod.nirs_trial(npre, sess.nirs_onset_ms[k], params, template)  # 只取其有效性与任务开始样本
            m0 = nt["m0"]  # fNIRS 任务开始样本
            x = npre["filt"]  # 低通后的浓度
            yt = (x[m0:m0 + 100] - x[m0 - 50:m0 - 20].mean(axis=0)).T  # 生成目标：任务窗减参考窗均值，72×100
            out["ENV"].append(env)  # 包络
            out["YT"].append(yt)  # 目标
            out["eeg_valid"].append(et["valid"][brain_idx])  # 头皮电极有效性
            out["nirs_valid"].append(nt["valid"])  # 物理通道有效性（目标是否可用）
            out["subject"].append(sess.subject)  # 被试
            out["original_session"].append(sess.original_session)  # 原始段号
            out["trial_ordinal"].append(k + 1)  # 段内序号
            out["label"].append(int(y[k]))  # 标签（心算段：心算 1；运动想象段：按同一编码规则，只用于类内置换）
    return {k: np.asarray(v) for k, v in out.items()}  # 转成数组


def generator_inputs(env, eeg_valid, W):
    """把一批试验的包络变成生成器输入：每个（试验，物理通道）一个 6×20 数组，以及生成通道是否有效。
    env: 试验 × 30 × 3 × 20；eeg_valid: 试验 × 30；W: 36 × 30。返回 X: 试验 × 36 × 6 × 20，gen_valid: 试验 × 36。"""
    v = eeg_valid.astype(np.float64)  # 有效电极为 1
    Wv = W[None, :, :] * v[:, None, :]  # 只保留有效近邻的权重
    s = Wv.sum(axis=2)  # 每个通道有效近邻权重之和
    gen_valid = s > 0  # 至少一个近邻有效
    Wn = np.where(s[:, :, None] > 0, Wv / np.where(s[:, :, None] > 0, s[:, :, None], 1.0), 0.0)  # 在有效近邻中重新归一化
    env0 = np.where(eeg_valid[:, :, None, None], env, 0.0)  # 无效电极的包络置 0（不参与）
    local = np.einsum("tcj,tjbk->tcbk", Wn, env0)  # 局部：4 近邻加权
    n_ok = v.sum(axis=1)  # 每次试验的有效电极数
    glob = env0.sum(axis=1) / np.maximum(n_ok, 1)[:, None, None]  # 全局：有效电极的平均
    X = np.concatenate([local, np.repeat(glob[:, None], local.shape[1], axis=1)], axis=2)  # 拼成 6 路：局部 3 + 全局 3
    return X, gen_valid  # 返回
