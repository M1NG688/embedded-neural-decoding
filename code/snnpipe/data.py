"""每次拟合的输入准备（SNN-01 v1.2 第 2 节）：取网络输入数组 → （fNIRS）按当前训练部分逐行标准化 → 确定编码起点 r₀ 与开关 → UP/DOWN 编码。
标准化统计量、r₀ 只从当前拟合的训练部分（该结构自己的被接受训练试次）得到；验证、测试只应用。"""
import numpy as np  # 数组
from mlpipe import evaluate as EV  # 接受条件、训练可用数检查
from mlpipe.featuretable import take_rows  # 表
from dlpipe.standardize import RowStandardizer  # 与第二阶段相同的逐行标准化
from . import config as SC  # 结构定义
from . import kernels as K  # 编码器

SIGMA_FLOOR = 1e-6  # 与第二阶段相同的标准差下限
CHUNK = 256  # 分块编码的试次数（只影响内存，不影响结果）


def _self_std(arr, valid):
    """EEG 参考窗对照：每试次每有效电极除以参考窗自身的总体标准差（下限 1e−6）；无效电极置 0。"""
    out = np.zeros(arr.shape, dtype=np.float64)  # 先置 0
    for i, c in zip(*np.nonzero(valid)):  # 只处理有效位置
        v = arr[i, c]  # 序列
        if not np.isfinite(v).all():  # 非有限
            raise RuntimeError("EEG 参考窗有效电极出现非有限值，已停止")  # 停止
        out[i, c] = v / max(float(v.std()), SIGMA_FLOOR)  # 除以自身标准差
    return out  # 返回


def _branch_arrays(pool, key, vkey, rows):
    """取某分支的输入与有效性（有效性 (试次, 路)）。"""
    x = pool.x[key][rows].astype(np.float64)  # (试次, 路, 时间)
    v = pool.x[vkey][rows].astype(bool)  # (试次, 路)
    if key in SC.SELF_STD:  # EEG 参考窗：自身标准差
        x = _self_std(x, v)  # 归一化
    return x, v  # 返回


def prepare(pool, struct, train_rows, eval_rows_list, settings, params):
    """返回：
    train: {分支: uint8 脉冲 (n,T,2C)}、ytr（被接受训练试次的标签）、evals: [ {分支: uint8 脉冲} … ]（每组评估行全部编码，评分时再按接受集合取）、
    enc_eval: [ {分支: (比较次数, 加减次数)} … ]、std: {分支: 标准化记录}、counts: 训练可用数、diag: 训练侧编码诊断。"""
    need = SC.NEED[struct]  # 接受条件
    ttab = take_rows(pool.t, train_rows)  # 训练表
    acc = EV.accept_mask(ttab, need, params)  # 被接受的训练试次
    counts = EV._check_train_counts(ttab["label"], acc, params)  # 每类可用数门槛（不足即失败）
    tr = train_rows[acc]  # 实际训练行
    out = {"train": {}, "evals": [dict() for _ in eval_rows_list], "enc_eval": [dict() for _ in eval_rows_list], "std": {}, "diag": {}}  # 结果
    for br, (key, vkey, start, T, _hz) in SC.BRANCHES[struct].items():  # 逐分支
        theta = np.float32(settings[br]["theta"])  # 阈值
        if SC.STANDARDIZE[key]:  # fNIRS：按训练部分逐行标准化（拟合需要全部训练数组，fNIRS 数组小）
            xtr, vtr = _branch_arrays(pool, key, vkey, tr)  # 训练输入
            st = RowStandardizer().fit(xtr, vtr)  # 只用被接受的训练试次与有效值拟合
            out["std"][br] = st.record()  # 记录
            inactive = st.inactive_  # inactive 行
        else:  # EEG 类：不需要训练侧统计
            st, inactive = None, np.zeros(pool.x[vkey].shape[1], dtype=bool)  # 无

        def encode_chunk(x, v):  # 对一小块试次编码
            z = st.transform(x, v) if st is not None else np.where(v[:, :, None], x, 0.0)  # 标准化（无效与 inactive 置 0）
            if not np.isfinite(z).all():  # 输入须有限
                raise RuntimeError("SNN 输入出现非有限值，已停止")  # 停止
            enabled = v & ~inactive[None, :]  # 编码器开关：无效通道与 inactive 行全程关闭
            if start == "baseline":  # fNIRS 任务窗：r₀ = −μ/σ（生理基线 q=0 在标准化坐标中的位置）
                r0 = np.broadcast_to((-st.mean_ / st.scale_)[None, :], v.shape).copy()  # 逐路
                r0[:, inactive] = 0.0  # inactive 行不发放，起点无关紧要
            else:  # 其余：窗内第一个样本
                r0 = z[:, :, 0].copy()  # 第一个样本，不发脉冲
            spikes, ncmp, nadd = K.encode_updown(np.ascontiguousarray(z, dtype=np.float32), np.ascontiguousarray(r0, dtype=np.float32),
                                                 theta, np.ascontiguousarray(enabled))  # 编码
            return spikes, ncmp, nadd, enabled  # 返回

        def encode(rows_or_arrays):  # 分块编码，限制每个工作进程的内存
            if isinstance(rows_or_arrays, tuple):  # 已取出的数组（训练部分）
                x_all, v_all = rows_or_arrays  # 数组
                parts = [(x_all[i:i + CHUNK], v_all[i:i + CHUNK]) for i in range(0, len(v_all), CHUNK)]  # 分块
            else:  # 行号：逐块从数据池取
                parts = (_branch_arrays(pool, key, vkey, rows_or_arrays[i:i + CHUNK]) for i in range(0, len(rows_or_arrays), CHUNK))  # 生成器
            res = [encode_chunk(x, v) for x, v in parts]  # 逐块
            return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]),
                    np.concatenate([r[2] for r in res]), np.concatenate([r[3] for r in res]))  # 合并

        s_tr, _, _, en_tr = encode((xtr, vtr) if st is not None else tr)  # 训练部分（fNIRS 已取出用于拟合；EEG 类逐块从数据池取）
        out["train"][br] = s_tr  # 保存
        per_trial = s_tr.reshape(len(tr), -1).sum(1)  # 每试次总脉冲数
        n_paths = np.maximum(en_tr.sum(1), 1)  # 每试次开启的路数
        out["diag"][br] = {"mean_spikes_per_enabled_path_per_trial": float((per_trial / n_paths).mean()),
                           "zero_spike_trial_fraction": float((per_trial == 0).mean()), "T": int(T)}  # 训练侧诊断（不用于选择）
        for gi, rows in enumerate(eval_rows_list):  # 每组评估行
            s_e, ncmp, nadd, _ = encode(rows)  # 逐块编码
            out["evals"][gi][br] = s_e  # 保存
            out["enc_eval"][gi][br] = (ncmp, nadd)  # 编码器运算次数（逐试次）
    out["ytr"] = pool.t["label"][tr].astype(np.int64)  # 训练标签
    out["counts"] = counts  # 训练可用数
    out["n_train"] = int(len(tr))  # 训练试次数
    return out  # 返回
