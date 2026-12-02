"""把一名被试的各段记录变成“每次试验一行”的特征表。只做固定的因果处理，不拟合任何东西。"""
import numpy as np  # 数值计算
from . import eeg as eegmod  # 脑电处理
from . import nirs as nirsmod  # fNIRS 处理
from .data_io import validate_session, load_channel_map  # 输入核对、通道映射


def _flat(arr, idx):
    """取出指定通道后按“通道优先”展平成一维。"""
    return arr[idx].reshape(-1)  # 第 0 维是通道，逐通道依次排开


def feature_layout(params, chmap=None):
    """返回每个特征字段的逐列名称，与特征矩阵的列顺序一一对应，写进输出供核对。"""
    chmap = chmap or load_channel_map()  # 通道映射
    eog = params["eeg"]["eog_channels"]  # 眼电通道名
    brain = [c for c in chmap["eeg_names"] if c not in eog]  # 30 个头皮电极，按文件顺序
    intensity_names = chmap["nirs_intensity_names"]  # 低波长列在前，高波长列在后
    suffix = "|HbO" if chmap.get("nirs_source") == "concentration_mmol_L" else "lowWL"  # 第一组列的后缀
    phys = [n.removesuffix(suffix) for n in intensity_names[:len(intensity_names) // 2]]  # 保留物理通道顺序
    hb = [f"HbO|{p}" for p in phys] + [f"HbR|{p}" for p in phys]  # 72 个血红蛋白通道：先 HbO 后 HbR
    bands = ["theta", "alpha", "beta"]  # E1 的三个频带
    e2n = ["logvar_ratio", "mobility_diff", "complexity_diff"]  # E2 的三个量
    r2n = ["ref_logvar", "ref_mobility", "ref_complexity"]  # 参考窗 E2 对照的三个量
    lay = {
        "E1": [f"{c}|{b}" for c in brain for b in bands],  # 30×3
        "REF_E1": [f"{c}|ref_ln_power_{b}" for c in brain for b in bands],  # 30×3
        "E2": [f"{c}|{q}" for c in brain for q in e2n],  # 30×3
        "REF_E2": [f"{c}|{q}" for c in brain for q in r2n],  # 30×3
        "EOG_E1": [f"{c}|{b}" for c in eog for b in bands],  # 2×3
        "EOG_E2": [f"{c}|{q}" for c in eog for q in e2n],  # 2×3
        "N1": [f"{h}|{q}" for h in hb for q in ("mean", "slope")],  # 72×2
        "N2": [f"{h}|{q}" for h in hb for q in ("max", "var", "skew", "excess_kurtosis")],  # 72×4
        "N3": [f"{h}|{q}" for h in hb for q in ("hrf_beta", "mean")],  # 72×2
        "REF_N": [f"{h}|{q}" for h in hb for q in ("ref_level", "ref_slope")],  # 72×2
    }  # 各字段的列名
    channels = {"brain_eeg": brain, "eog": list(eog), "nirs_physical": phys, "hb": hb}  # 通道顺序（无效通道序号即按这些列表从 0 计数）
    return {"features": lay, "channels": channels, "channel_map_sha256": chmap["_sha256"]}  # 返回


def build_subject_table(sessions, params, chmap=None):
    """输入一名被试的若干段，返回字典：各特征矩阵、有效性、退化标记、标签和身份信息；以及噪声诊断记录。"""
    chmap = chmap or load_channel_map()  # 冻结的通道映射
    ep = params["eeg"]  # 脑电参数
    rows = {k: [] for k in ("E1", "E2", "REF_E1", "REF_E2", "EOG_E1", "EOG_E2", "N1", "N2", "N3", "REF_N")}  # 各特征逐试验累积
    meta = {k: [] for k in ("subject", "original_session", "target_session", "trial_ordinal", "pair_id", "position_in_pair",
                            "label", "n_valid_eeg", "n_valid_eog", "n_valid_nirs", "n_degenerate",
                            "eeg_n0", "nirs_m0")}  # 身份与计数
    masks = {k: [] for k in ("eeg_valid", "eog_valid", "nirs_valid",
                             "deg_E1", "deg_E2", "deg_EOG_E1", "deg_EOG_E2", "deg_N2")}  # 逐通道的有效性与退化标记
    diag = []  # fNIRS 噪声诊断记录
    template = None  # N3 模板，第一次用到时生成
    for t_idx, sess in enumerate(sessions):  # 逐段
        y = validate_session(sess, params, chmap)  # 核对采样率、形状、通道顺序、波长配对、事件与标签结构
        names = sess.eeg_names  # 脑电通道名
        eog_idx = [names.index(c) for c in ep["eog_channels"]]  # 眼电通道的位置（按名字找）
        brain_idx = [i for i in range(len(names)) if i not in eog_idx]  # 其余为头皮电极
        if len(brain_idx) != ep["brain_channels"]:  # 头皮电极数与冻结参数不符
            raise RuntimeError("头皮电极数与冻结参数不一致")  # 停止
        epre = eegmod.preprocess_eeg(sess.eeg, sess.eeg_fs, params)  # 整段脑电因果预处理
        npre = nirsmod.preprocess_session(sess, params)  # 按数据起点进入共用浓度处理
        if template is None:  # 模板只依赖采样率和参数
            template = nirsmod.hrf_template(sess.nirs_fs, params)  # 生成 N3 模板
        noise = nirsmod.noise_diagnostic(sess.nirs, sess.nirs_names, params) if sess.nirs_source == "intensity" else []  # OD 诊断需要光强
        for r in noise:  # 该段物理通道的噪声记录
            r.update({"subject": sess.subject, "original_session": sess.original_session})  # 补上身份
            diag.append(r)  # 加入诊断表（只记录，特征表不使用）
        for k in range(len(y)):  # 逐次试验
            et = eegmod.eeg_trial(epre, sess.eeg_onset_ms[k], params)  # 脑电各量（用脑电自己的时钟）
            nt = nirsmod.nirs_trial(npre, sess.nirs_onset_ms[k], params, template)  # fNIRS 各量（用 fNIRS 自己的时钟）
            ev = et["valid"][brain_idx]  # 头皮电极有效性
            gv = et["valid"][eog_idx]  # 眼电通道有效性
            for key in ("E1", "E2", "REF_E1", "REF_E2"):  # 头皮电极的四组量
                a = et[key].copy()  # 复制以免改动原数组
                a[~et["valid"]] = np.nan  # 无效通道的特征记缺失
                rows[key].append(_flat(a, brain_idx))  # 30 个电极 × 3
            for key, src in (("EOG_E1", "E1"), ("EOG_E2", "E2")):  # 眼电对照，与同名脑电特征同定义
                a = et[src].copy()  # 复制
                a[~et["valid"]] = np.nan  # 无效记缺失
                rows[key].append(_flat(a, eog_idx))  # 2 个眼电通道 × 3
            for key in ("N1", "N2", "N3", "REF_N"):  # fNIRS 四组量
                rows[key].append(nt[key].reshape(-1))  # 72 个血红蛋白通道，通道优先
            masks["eeg_valid"].append(ev)  # 头皮电极有效性
            masks["eog_valid"].append(gv)  # 眼电有效性
            masks["nirs_valid"].append(nt["valid"])  # 物理通道有效性
            masks["deg_E1"].append(et["deg_E1"][brain_idx] & ev)  # 头皮电极 E1 触及下限（只对有效通道记录）
            masks["deg_E2"].append(et["deg_E2"][brain_idx] & ev)  # 头皮电极 E2 触及下限
            masks["deg_EOG_E1"].append(et["deg_E1"][eog_idx] & gv)  # 眼电 E1 触及下限
            masks["deg_EOG_E2"].append(et["deg_E2"][eog_idx] & gv)  # 眼电 E2 触及下限
            masks["deg_N2"].append(nt["degenerate"])  # 血红蛋白通道 N2 方差触及下限
            meta["subject"].append(sess.subject)  # 被试
            meta["original_session"].append(sess.original_session)  # 原始段号
            meta["target_session"].append(t_idx + 1)  # 目标段序号 1..3
            meta["trial_ordinal"].append(k + 1)  # 段内第几次试验
            paired = params["data"].get("paired_trials", True)  # DB 无相邻配对定义
            meta["pair_id"].append(k // 2 + 1 if paired else -1)  # -1 表示不适用
            meta["position_in_pair"].append(k % 2 + 1 if paired else -1)  # 对内位置
            meta["label"].append(int(y[k]))  # 标签：心算 1，静息 0
            meta["n_valid_eeg"].append(int(ev.sum()))  # 有效头皮电极数
            meta["n_valid_eog"].append(int(gv.sum()))  # 有效眼电通道数
            meta["n_valid_nirs"].append(int(nt["valid"].sum()))  # 有效物理通道数
            meta["n_degenerate"].append(int((et["deg_E1"] & et["valid"]).sum() + (et["deg_E2"] & et["valid"]).sum()
                                            + nt["degenerate"].sum()))  # 触及下限的（通道×特征组）总数，含眼电
            meta["eeg_n0"].append(et["n0"])  # 脑电任务开始样本
            meta["nirs_m0"].append(nt["m0"])  # fNIRS 任务开始样本
    table = {k: np.asarray(v, dtype=np.float64) for k, v in rows.items()}  # 特征转成矩阵
    table.update({k: np.asarray(v) for k, v in meta.items()})  # 加入身份信息
    table.update({k: np.asarray(v, dtype=bool) for k, v in masks.items()})  # 加入有效性与退化标记
    return table, diag  # 返回特征表和噪声诊断记录


def concat_tables(tables):
    """把若干被试的特征表按行拼起来。"""
    keys = tables[0].keys()  # 所有字段
    return {k: np.concatenate([t[k] for t in tables], axis=0) for k in keys}  # 逐字段拼接


def take_rows(table, idx):
    """按行号取子表。"""
    return {k: v[idx] for k, v in table.items()}  # 每个字段取相同的行
