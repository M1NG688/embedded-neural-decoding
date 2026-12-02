"""SNN-02 的输入（补充方案 v0.3.1 第 4.1、4.2 节）。
- 路线一：与第二阶段 R1-A、R2-B 完全相同的输入（EEG 任务窗按参考窗标准差缩放；fNIRS 任务窗减参考均值后按训练部分逐行标准化）。
- S2A-II：在整段 100 Hz 基础滤波信号上连续运行 4 个频带的因果滤波（二阶高通串联二阶低通，稳态初值，不在试次边界重置），
  再按本试次参考窗基础信号的标准差逐电极缩放，无效电极置 0。数组较大，建缓存时一次算好（a2_task、a2_ref），训练时按批从内存映射读取。
- S2B-II：由第二阶段的 fNIRS 任务窗（μM，已减参考均值）生成水平 L（5 点块平均）与差分 D（每步差值，L[−1]=0），144 路按训练部分 z 标准化。"""
import numpy as np  # 数组
import torch  # 张量
from mlpipe import eeg as eegmod, filters  # 第一阶段的因果前端与滤波器
from mlpipe import evaluate as EV  # 接受条件、训练可用数检查
from mlpipe.featuretable import take_rows  # 表
from mlpipe.data_io import validate_session  # 输入核对
from dlpipe.inputs import decimate, window_offsets, SIGMA_FLOOR  # 与第二阶段相同的降采样、窗口与标准差下限
from dlpipe.standardize import RowStandardizer  # 与第二阶段相同的逐行标准化
from . import config as C2  # 臂定义

BANDS = [(4.0, 8.0), (8.0, 13.0), (13.0, 20.0), (20.0, 30.0)]  # 4 个频带（Hz）
FS = 100  # 100 Hz
BLOCK = 5  # B-II 块长（0.5 秒）


# ---------------------------------------------------------------- 缓存：S2A-II 频带信号
def build_a2_subject(sessions, params, chmap, table, inputs):
    """一名被试的 S2A-II 输入。table、inputs 来自 dlpipe.inputs.build_dl_subject（行顺序相同）。
    返回 a2_task (试次, 4, 30, 1000)、a2_ref (试次, 4, 30, 300)，float32；并核对任务窗基础信号 ÷ 标准差与第二阶段 R1-A 输入一致。"""
    ep = params["eeg"]  # 脑电参数
    r0, r1, t0, t1 = window_offsets(params, FS)  # 参考窗与任务窗偏移
    stages = [filters.band_stages(FS, lo, hi, 2, 2) for lo, hi in BANDS]  # 每个频带：二阶高通 + 二阶低通
    task_out, ref_out, row = [], [], 0  # 结果
    for sess in sessions:  # 逐段（顺序与特征表相同）
        y = validate_session(sess, params, chmap)  # 输入核对
        names = sess.eeg_names  # 通道名
        eog_idx = [names.index(c) for c in ep["eog_channels"]]  # 眼电
        brain = [i for i in range(len(names)) if i not in eog_idx]  # 头皮电极
        b100 = decimate(eegmod.preprocess_eeg(sess.eeg, sess.eeg_fs, params)["base"])[:, brain]  # 100 Hz 基础滤波（样本 × 30）
        banded = [filters.run_cascade(b100, st) for st in stages]  # 整段连续因果滤波（每段开头稳态初值）
        for k in range(len(y)):  # 逐试次
            if int(table["trial_ordinal"][row]) != k + 1 or int(table["original_session"][row]) != sess.original_session:
                raise RuntimeError("S2A-II 输入与特征表的行不对应")  # 停止
            n0 = int(inputs["n0_100"][row]); ev = inputs["eeg_valid_dl"][row]  # 任务开始、DL 有效性
            ref_window = slice(n0 + r0, n0 + r1)  # 参考窗
            task_window = slice(n0 + t0, n0 + t1)  # 任务窗
            ref = b100[ref_window].T  # 参考窗基础信号
            sd = np.maximum(ref.std(axis=1), SIGMA_FLOOR)  # 逐电极总体标准差（ddof=0，下限 1e−6）
            chk = np.where(ev[:, None], b100[task_window].T / sd[:, None], 0.0)  # 与 R1-A 输入的核对量
            if np.abs(chk - inputs["eeg"][row]).max() > 1e-9:  # 缩放口径必须与第二阶段一致
                raise RuntimeError("S2A-II 的逐试次缩放与 R1-A 输入不一致")  # 停止
            t = np.zeros((len(banded), *chk.shape), dtype=np.float32)  # 无效电极保持 0
            r = np.zeros((len(banded), *ref.shape), dtype=np.float32)  # 无效电极保持 0
            for bi, xb in enumerate(banded):  # 逐频带
                t[bi][ev] = (xb[task_window].T / sd[:, None])[ev]  # 任务窗
                r[bi][ev] = (xb[ref_window].T / sd[:, None])[ev]  # 参考窗
            if not (np.isfinite(t).all() and np.isfinite(r).all()):
                raise RuntimeError("S2A-II 输入出现非有限值，已停止")  # 停止
            task_out.append(t); ref_out.append(r); row += 1  # 加入
    if row != len(table["label"]):
        raise RuntimeError("S2A-II 输入的行数与特征表不一致")  # 停止
    return np.stack(task_out), np.stack(ref_out)  # 返回


# ---------------------------------------------------------------- S2B-II 的 L / D
def level_diff(nirs):
    """nirs: (试次, 72, 100) μM（已减参考均值）。返回 (试次, 144, 20)：前 72 行为 L（5 点块平均），后 72 行为 D = L[k] − L[k−1]，L[−1] = 0。"""
    L = nirs.reshape(nirs.shape[0], nirs.shape[1], -1, BLOCK).mean(-1)  # 块平均
    D = L - np.concatenate([np.zeros_like(L[:, :, :1]), L[:, :, :-1]], axis=2)  # 每步差值（μM / 0.5 秒）
    return np.concatenate([L, D], axis=1)  # 144 路


# ---------------------------------------------------------------- 每次拟合的输入准备
class Rows:
    """大数组（内存映射）的若干行：只记行号，按批读取，避免每次拟合把整个训练部分读进内存。"""

    def __init__(self, a, rows):
        self.a, self.rows = a, np.asarray(rows)  # 数组、行号

    def __len__(self):
        return len(self.rows)  # 行数

    def __getitem__(self, idx):
        return self.a[self.rows[idx]]  # 读取这些行

    def sub(self, idx):
        return Rows(self.a, self.rows[idx])  # 子集


class Inputs:
    """若干行的输入：键 → 数组（内存数组或内存映射），按批取出时转成 float32 张量。"""

    def __init__(self, arrays, shapes):
        self.arrays, self.shapes = arrays, shapes  # 键 → 数组；键 → 送入网络前的变形
        self.n = len(next(iter(arrays.values())))  # 行数

    def batch(self, idx):
        return {k: torch.from_numpy(np.ascontiguousarray(a[idx], dtype=np.float32)).reshape(len(idx), *self.shapes[k])
                for k, a in self.arrays.items()}  # 返回

    def subset(self, idx):
        return Inputs({k: (a.sub(idx) if isinstance(a, Rows) else a[idx]) for k, a in self.arrays.items()}, self.shapes)  # 子集


def _nirs_std(pool, fit_rows):
    st = RowStandardizer().fit(pool.x["nirs"][fit_rows], pool.x["nirs_valid72"][fit_rows])  # 只用被接受的训练试次与有效值
    return st, lambda rows: st.transform(pool.x["nirs"][rows], pool.x["nirs_valid72"][rows])  # 返回


def _ld_std(pool, fit_rows):
    v = lambda rows: np.concatenate([pool.x["nirs_valid72"][rows]] * 2, axis=1).astype(bool)  # L、D 两路共用物理通道有效性
    st = RowStandardizer().fit(level_diff(pool.x["nirs"][fit_rows]), v(fit_rows))  # 逐路 μ、σ（训练部分全部步；无训练有效值 → inactive 置 0）
    return st, lambda rows: st.transform(level_diff(pool.x["nirs"][rows]), v(rows)).transpose(0, 2, 1)  # (试次, 20, 144)


def prepare(pool, arm, train_rows, eval_rows_list, params):
    """返回 {"train": Inputs（只含被接受的训练试次）, "ytr", "evals": [Inputs（该组评估行全部）], "std", "counts", "n_train"}。
    标准化统计只从本次拟合训练部分中该臂被接受的试次拟合（C 臂用 C 自身的接受集合）；验证、测试只应用。"""
    need = C2.NEED[arm]  # 接受条件
    ttab = take_rows(pool.t, train_rows)  # 训练表
    acc = EV.accept_mask(ttab, need, params)  # 被接受的训练试次
    counts = EV._check_train_counts(ttab["label"], acc, params)  # 每类可用数门槛（不足即失败）
    tr = train_rows[acc]  # 实际训练行
    std, makers, shapes = {}, {}, {}  # 标准化记录、取数函数、形状
    if arm in ("S3-A", "S3-A-PLIF"):  # EEG 与 S2A-I 相同
        makers["x"] = lambda rows: Rows(pool.x["eeg"], rows)  # 按批读取
        shapes["x"] = (1, *pool.x["eeg"].shape[1:])  # 以缓存的通道数与时间长度为准
    if arm in ("S3-B", "S3-B-PLIF"):  # fNIRS 与 S2B-I 相同的逐行标准化
        st, f = _nirs_std(pool, tr)  # 只用训练部分拟合
        std["nirs"] = st.record()  # 记录
        makers["x"] = f  # 取数
        shapes["x"] = (1, *pool.x["nirs"].shape[1:])  # 以缓存的通道数与时间长度为准
    if arm in ("S2A-I", "S2C-FEAT-I"):  # EEGNet 输入：与 R1-A 相同（逐试次缩放已在输入中完成）
        key = "x" if arm == "S2A-I" else "xe"
        makers[key] = lambda rows: Rows(pool.x["eeg"], rows); shapes[key] = (1, *pool.x["eeg"].shape[1:])  # 按批读取
    if arm in ("S2B-I", "S2C-FEAT-I"):  # fNIRSNet 输入：与 R2-B 相同的逐行标准化
        key = "x" if arm == "S2B-I" else "xn"
        st, f = _nirs_std(pool, tr); std["nirs"] = st.record(); makers[key] = f; shapes[key] = (1, *pool.x["nirs"].shape[1:])  # 标准化
    if arm in ("S2A-II", "S2C-FEAT-II"):  # 频带信号（缓存）
        makers["task"] = lambda rows: Rows(pool.x["a2_task"], rows); shapes["task"] = pool.x["a2_task"].shape[1:]  # 任务窗
        makers["ref"] = lambda rows: Rows(pool.x["a2_ref"], rows); shapes["ref"] = pool.x["a2_ref"].shape[1:]  # 参考窗
    if arm in ("S2B-II", "S2C-FEAT-II"):  # L/D
        st, f = _ld_std(pool, tr); std["ld"] = st.record(); makers["ld"] = f  # 标准化
        channels, samples = pool.x["nirs"].shape[1:]  # 缓存的通道和任务窗长度
        shapes["ld"] = (samples // BLOCK, 2 * channels)  # 块数和水平／差分通道数
    build = lambda rows: Inputs({k: m(rows) for k, m in makers.items()}, shapes)  # 取数（标准化的键在此算好，其余键为内存映射的子集）
    return {"train": build(tr), "ytr": pool.t["label"][tr].astype(np.int64), "evals": [build(r) for r in eval_rows_list],
            "std": std, "counts": counts, "n_train": int(len(tr)), "train_rows": tr}  # 返回

