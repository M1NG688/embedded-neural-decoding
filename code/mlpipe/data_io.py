"""读取 Shin 2017 的原始 MATLAB 文件，并核对输入的身份与结构。只读，不修改任何原始文件。"""
from pathlib import Path  # 从代码位置定位冻结输入
import os  # 拼接路径
import json  # 读取通道映射快照
from dataclasses import dataclass  # 用数据类保存一段记录
import numpy as np  # 数值计算
from scipy.io import loadmat  # 读取 MATLAB 文件
from .params import file_sha256  # 计算文件哈希

# 冻结的实际通道映射快照（TRAIN-01 送审包内），以及登记的哈希
CHANNEL_MAP_PATH = str(Path(__file__).resolve().parents[2].joinpath('交接输出', '2026-10-14_TRAIN-01_数据核验与ABC可训练协议', 'TRAIN-01_实际通道映射.json'))
FROZEN_CHANNEL_MAP_SHA256 = "c3d0f1308db9fe8bdad2a6dd8ff018d4ca9606218607b77a81494e004ddcc0ee"
TRIALS_PER_SESSION = 20  # 每个目标段的正式试验数（数据核验已确认）
WAVELENGTHS_NM = [760, 850]  # 两个波长，前 36 列为 760 nm，后 36 列为 850 nm


@dataclass
class Session:
    """一名被试的一段记录（一个原始 session），两种信号各带自己的时钟。"""
    subject: int  # 被试编号 1..29
    original_session: int  # 原始段号（心算/静息为 2、4、6）
    eeg: np.ndarray  # 脑电，样本 × 32 列，微伏
    eeg_fs: float  # 脑电采样率
    eeg_names: list  # 脑电各列的通道名
    eeg_onset_ms: np.ndarray  # 脑电时钟下每次任务开始的时刻（毫秒）
    eeg_codes: np.ndarray  # 脑电的事件编码（16=心算，32=静息）
    nirs: np.ndarray  # fNIRS 光强，样本 × 72 列，伏
    nirs_fs: float  # fNIRS 采样率
    nirs_names: list  # fNIRS 各列的通道名
    nirs_onset_ms: np.ndarray  # fNIRS 时钟下每次任务开始的时刻（毫秒）
    nirs_codes: np.ndarray  # fNIRS 的事件编码（1=心算，2=静息）
    eeg_y: np.ndarray = None  # 脑电标记里的 2 行独热标签（mrk.y），用于交叉核对
    nirs_y: np.ndarray = None  # fNIRS 标记里的 2 行独热标签
    nirs_wavelengths: list = None  # fNIRS 文件里记录的波长
    nirs_source: str = "intensity"  # 旧数据默认从光强起步


def load_channel_map(path=CHANNEL_MAP_PATH):
    """读取冻结的通道映射快照，并核对哈希。"""
    sha = file_sha256(path)  # 计算哈希
    if sha != FROZEN_CHANNEL_MAP_SHA256:  # 与登记不一致
        raise RuntimeError("通道映射快照的哈希与登记不一致，已停止：" + sha)  # 停止
    with open(path, encoding="utf-8") as f:  # 读取
        m = json.load(f)  # 解析
    m["_sha256"] = sha  # 记下哈希
    return m  # 返回


def _cells(path, name):
    """读取 cnt 或 mrk，返回 6 个原始段的结构体列表。"""
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)  # 读文件，结构体转成带属性的对象
    return list(np.atleast_1d(mat[name]))  # 6 个单元依次对应原始第 1 到第 6 段


def load_subject(raw_root, subject, params, sessions=None):
    """读取一名被试的若干原始段，返回 Session 列表。默认只读冻结参数规定的目标段。"""
    data = params["data"]  # 冻结参数里的数据部分
    if sessions is None:  # 没指定就用目标段（2、4、6）
        sessions = data["original_target_sessions"]  # 取冻结参数里的目标段
    eeg_dir = os.path.join(raw_root, data["eeg_path_template"].format(subject=subject))  # 该被试的脑电目录
    nirs_dir = os.path.join(raw_root, data["nirs_path_template"].format(subject=subject))  # 该被试的 fNIRS 目录
    eeg_cnt = _cells(os.path.join(eeg_dir, "cnt.mat"), "cnt")  # 脑电连续数据
    eeg_mrk = _cells(os.path.join(eeg_dir, "mrk.mat"), "mrk")  # 脑电标记
    nirs_cnt = _cells(os.path.join(nirs_dir, "cnt.mat"), "cnt")  # fNIRS 连续数据
    nirs_mrk = _cells(os.path.join(nirs_dir, "mrk.mat"), "mrk")  # fNIRS 标记
    out = []  # 存放结果
    for s in sessions:  # 逐个原始段
        i = s - 1  # 文件里从 0 计数
        out.append(Session(
            subject=subject, original_session=s,  # 身份
            eeg=np.asarray(eeg_cnt[i].x, dtype=np.float64),  # 脑电数据
            eeg_fs=float(eeg_cnt[i].fs),  # 脑电采样率
            eeg_names=[str(c) for c in eeg_cnt[i].clab],  # 脑电通道名
            eeg_onset_ms=np.asarray(eeg_mrk[i].time, dtype=np.float64),  # 脑电任务开始时刻
            eeg_codes=np.asarray(eeg_mrk[i].event.desc, dtype=np.int64),  # 脑电事件编码
            nirs=np.asarray(nirs_cnt[i].x, dtype=np.float64),  # fNIRS 光强
            nirs_fs=float(nirs_cnt[i].fs),  # fNIRS 采样率
            nirs_names=[str(c) for c in nirs_cnt[i].clab],  # fNIRS 通道名
            nirs_onset_ms=np.asarray(nirs_mrk[i].time, dtype=np.float64),  # fNIRS 任务开始时刻
            nirs_codes=np.asarray(nirs_mrk[i].event.desc, dtype=np.int64),  # fNIRS 事件编码
            eeg_y=np.asarray(eeg_mrk[i].y, dtype=np.int64),  # 脑电独热标签
            nirs_y=np.asarray(nirs_mrk[i].y, dtype=np.int64),  # fNIRS 独热标签
            nirs_wavelengths=[int(w) for w in np.atleast_1d(nirs_cnt[i].wavelengths)],  # 文件里的波长
        ))  # 加入列表
    return out  # 返回该被试的各段


def _fail(sess, msg):
    """抛出带被试和段号的输入错误。"""
    raise RuntimeError(f"被试{sess.subject}第{sess.original_session}段：{msg}")  # 停止，不猜


def validate_session(sess, params, chmap):
    """核对一段记录的采样率、形状、通道顺序、波长配对、事件时间与标签结构。任何一项不符就停止。"""
    if sess.eeg_fs != float(params["eeg"]["fs_hz"]):  # 脑电采样率
        _fail(sess, f"脑电采样率 {sess.eeg_fs} 不是冻结的 {params['eeg']['fs_hz']}")
    if sess.nirs_fs != float(params["nirs"]["fs_hz"]):  # fNIRS 采样率
        _fail(sess, f"fNIRS 采样率 {sess.nirs_fs} 不是冻结的 {params['nirs']['fs_hz']}")
    if sess.eeg.ndim != 2 or sess.eeg.shape[1] != len(chmap["eeg_names"]):  # 脑电列数
        _fail(sess, f"脑电形状 {sess.eeg.shape} 与通道映射不符")
    if list(sess.eeg_names) != list(chmap["eeg_names"]):  # 脑电通道名及顺序
        _fail(sess, "脑电通道名或顺序与冻结的通道映射不一致")
    if sess.nirs.ndim != 2 or sess.nirs.shape[1] != len(chmap["nirs_intensity_names"]):  # fNIRS 列数
        _fail(sess, f"fNIRS 形状 {sess.nirs.shape} 与通道映射不符")
    if list(sess.nirs_names) != list(chmap["nirs_intensity_names"]):  # fNIRS 通道名及顺序
        _fail(sess, "fNIRS 通道名或顺序与冻结的通道映射不一致")
    half = sess.nirs.shape[1] // 2  # 前后两组列按物理通道一一配对
    suffixes = {"intensity": ("lowWL", "highWL"), "concentration_mmol_L": ("|HbO", "|HbR")}
    if sess.nirs_source not in suffixes or sess.nirs.shape[1] != 2 * half:
        _fail(sess, "不支持的 fNIRS 输入类型或列数")
    left, right = suffixes[sess.nirs_source]
    for j in range(half):  # 按来源校验波长或血红蛋白对
        lo, hi = sess.nirs_names[j], sess.nirs_names[j + half]
        if not (lo.endswith(left) and hi.endswith(right) and lo[:-len(left)] == hi[:-len(right)]):
            _fail(sess, f"第 {j} 个物理通道配对不正确：{lo} / {hi}")
    if sess.nirs_wavelengths is not None and list(sess.nirs_wavelengths) != WAVELENGTHS_NM:  # 文件记录的波长
        _fail(sess, f"fNIRS 波长 {sess.nirs_wavelengths} 不是 {WAVELENGTHS_NM}")
    for name, t, codes in (("脑电", sess.eeg_onset_ms, sess.eeg_codes), ("fNIRS", sess.nirs_onset_ms, sess.nirs_codes)):  # 两种信号的事件
        if len(t) != TRIALS_PER_SESSION:  # 试验数
            _fail(sess, f"{name}任务开始时刻有 {len(t)} 个，应为 {TRIALS_PER_SESSION}")
        if len(codes) != len(t):  # 编码与时刻一一对应
            _fail(sess, f"{name}事件编码 {len(codes)} 个，与时刻 {len(t)} 个不一致")
        if not np.isfinite(t).all() or not (np.diff(t) > 0).all():  # 有限且严格递增
            _fail(sess, f"{name}任务开始时刻不是有限且严格递增的")
    ec, nc = params["data"]["eeg_event_codes"], params["data"]["nirs_event_codes"]  # 编码表
    for name, y, codes, cmap in (("脑电", sess.eeg_y, sess.eeg_codes, ec), ("fNIRS", sess.nirs_y, sess.nirs_codes, nc)):  # 独热标签交叉核对
        if y is None:  # 合成数据也会给出，真实数据一定有
            _fail(sess, f"{name}缺少独热标签，无法交叉核对")
        y = np.asarray(y)  # 转数组
        if y.shape != (2, len(codes)) or not np.array_equal(y[0], (codes == cmap["MA"]).astype(int)) \
                or not np.array_equal(y[1], (codes == cmap["BL"]).astype(int)):  # 第 1 行对应心算、第 2 行对应静息
            _fail(sess, f"{name}独热标签与事件编码不一致")
    lab = session_labels(sess, params)  # 统一标签并核对两种信号逐次一致
    if int(lab.sum()) != TRIALS_PER_SESSION // 2:  # 两类各一半
        _fail(sess, f"心算试验 {int(lab.sum())} 次，应为 {TRIALS_PER_SESSION // 2}")
    if params["data"].get("paired_trials", True) and not all(lab[k] != lab[k + 1] for k in range(0, TRIALS_PER_SESSION, 2)):  # D0 保留成对约束
        _fail(sess, "相邻两次试验不是“一次心算一次静息”的成对结构")
    return lab  # 返回统一标签


def session_labels(sess, params):
    """把两种信号各自的事件编码统一成 心算=1、静息=0，并核对两者逐次一致。"""
    data = params["data"]  # 冻结参数里的数据部分
    ec, nc = data["eeg_event_codes"], data["nirs_event_codes"]  # 两种信号的编码表
    if not set(np.unique(sess.eeg_codes)) <= {ec["MA"], ec["BL"]}:  # 脑电出现了表外的编码
        _fail(sess, "脑电事件编码不在预期范围")
    if not set(np.unique(sess.nirs_codes)) <= {nc["MA"], nc["BL"]}:  # fNIRS 出现了表外的编码
        _fail(sess, "fNIRS 事件编码不在预期范围")
    y_eeg = (sess.eeg_codes == ec["MA"]).astype(np.int64)  # 脑电：心算记 1
    y_nirs = (sess.nirs_codes == nc["MA"]).astype(np.int64)  # fNIRS：心算记 1
    if len(y_eeg) != len(y_nirs) or not np.array_equal(y_eeg, y_nirs):  # 两者数量或顺序不一致
        _fail(sess, "两种信号的标签不一致")
    return y_eeg  # 返回统一标签
