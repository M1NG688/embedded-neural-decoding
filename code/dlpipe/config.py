"""读取并核对 DL-01 v1.1（冻结）与增补件 A1 的参数；给出三条路线的结构、候选、种子、设备的固定定义。"""
from pathlib import Path  # 从代码位置定位冻结输入
import json  # 读取参数
from mlpipe.params import file_sha256  # 与第一阶段相同的哈希函数

DL_PARAM_PATH = str(Path(__file__).resolve().parents[2].joinpath('项目规划', 'DL-01_冻结参数_v1.1_20261015.json'))  # 冻结参数（开源前改为配置项）
FROZEN_DL_SHA256 = "fe53fec1c27fcc963d17395339bbcb101b7abedb8035b46cda40d10c0cfe1eaf"  # 登记的哈希
A1_PARAM_PATH = str(Path(__file__).resolve().parents[2].joinpath('项目规划', 'DL-01_增补件A1_冻结参数_v1.1_20261015.json'))  # 增补件 A1 冻结副本（开源前改为配置项）
FROZEN_A1_SHA256 = "53e16c5e66666cd6e722cc2533892940e8a6807c8ee1eff59fa3be282c3eec74"  # 2026-10-15 冻结登记的哈希；不一致时拒绝正式运行
S1_PATH = str(Path(__file__).resolve().parents[2].joinpath('项目规划', 'DL-01_增补件A1_补充说明S1_冻结_v1.0_20261015.md'))  # 补充说明 S1 冻结副本（开源前改为配置项）
FROZEN_S1_SHA256 = "de176dfdd91dc6522fd8183f74731d72d891759f5be2beb2de0f4737f0282136"  # 2026-10-15 冻结登记的哈希

ROUTE_STRUCTURES = {  # 每条路线需要训练的结构（C-DEC 由 A、B 组合，不训练）
    "R1": ["R1-A", "R1-B", "R1-C-FEAT", "R1-EEG-REF", "R1-NIRS-REF", "R1-EOG"],
    "R2": ["R2-A", "R2-B", "R2-C-FEAT", "R2-EOG"],
    "R3": ["R3-A", "R3-B", "R3-C-FEAT", "R3-EOG"],
}
STRUCTURE_ID = {"R1-A": 1, "R1-B": 2, "R1-C-FEAT": 3, "R1-EEG-REF": 4, "R1-NIRS-REF": 5, "R1-EOG": 6,
                "R2-A": 7, "R2-B": 8, "R2-C-FEAT": 9, "R2-EOG": 10,
                "R3-A": 11, "R3-B": 12, "R3-C-FEAT": 13, "R3-EOG": 14}  # 种子里的结构号（DL-01 v1.1 与 A1 第 5 节）
NEED_BY_SUFFIX = {"A": "eeg", "B": "nirs", "C-FEAT": "both", "C-DEC": "both", "EEG-REF": "eeg", "NIRS-REF": "nirs", "EOG": "eog"}  # 接受条件
INPUT_KEYS_BY_SUFFIX = {"A": ["eeg"], "B": ["nirs"], "C-FEAT": ["eeg", "nirs"], "EEG-REF": ["eeg_ref"], "NIRS-REF": ["nirs_ref"], "EOG": ["eog"]}  # 输入
CONTROL_SUFFIXES = ("EEG-REF", "NIRS-REF", "EOG")  # 对照：固定设置，不做内层搜索
TASK_ID = {"T1": 1, "T2": 2}  # 种子里的任务号
CPU_STRUCTURES = {"R1-B", "R1-NIRS-REF", "R2-A", "R2-B", "R2-C-FEAT", "R2-EOG"}  # fNIRS 小网络与路线 2 固定用 CPU 训练（S1-1，已冻结）


def suffix(struct):
    """结构编号的后缀，例如 R1-C-FEAT → C-FEAT。"""
    return struct[3:]  # 返回


def need(struct):
    """该结构的试验接受条件。"""
    return NEED_BY_SUFFIX[suffix(struct)]  # 返回


def is_control(struct):
    """是否为对照。"""
    return suffix(struct) in CONTROL_SUFFIXES  # 判断


def device_kind(struct):
    """该结构固定使用的设备类型：cpu 或 cuda。"""
    return "cpu" if struct in CPU_STRUCTURES else "cuda"  # 返回


def load_dl_params(path=DL_PARAM_PATH, require_frozen=True):
    """读取冻结的 DL-01 v1.1 参数并核对哈希。"""
    sha = file_sha256(path)  # 哈希
    if require_frozen and sha != FROZEN_DL_SHA256:  # 与登记不一致
        raise RuntimeError("DL-01 参数文件哈希与冻结登记不一致，已停止：" + sha)  # 停止
    with open(path, encoding="utf-8") as f:  # 读取
        p = json.load(f)  # 解析
    p["_sha256"] = sha  # 记下
    return p  # 返回


def load_a1_params(path=A1_PARAM_PATH):
    """读取增补件 A1 参数并记录哈希（冻结前只记录，不核对登记值）。"""
    sha = file_sha256(path)  # 哈希
    with open(path, encoding="utf-8") as f:  # 读取
        p = json.load(f)  # 解析
    p["_sha256"] = sha  # 记下
    p["_frozen"] = FROZEN_A1_SHA256 is not None and sha == FROZEN_A1_SHA256  # 是否为已冻结版本
    return p  # 返回


def load_s1(path=None):
    """核对补充说明 S1 的冻结哈希（缺失或改动即停止），返回哈希与它覆盖的设置（写入运行身份）。"""
    import os  # 路径
    path = path or S1_PATH  # 调用时才取路径（便于自检替换）
    if not os.path.exists(path):  # 缺失
        raise RuntimeError("补充说明 S1 冻结文件缺失，已停止：" + path)  # 停止
    sha = file_sha256(path)  # 哈希
    if sha != FROZEN_S1_SHA256:  # 与登记不一致
        raise RuntimeError("补充说明 S1 文件哈希与冻结登记不一致，已停止：" + sha)  # 停止
    return {"_sha256": sha, "overrides": {"S1-1_cpu_structures": sorted(CPU_STRUCTURES), "S1-1_cpu_adam": "foreach=True,fused=False",
                                          "S1-2_merge_criterion": "outputs_finite_then_abs(diff)<=1e-4+1e-4*abs(orig)",
                                          "S1-3_run_order": "R1R2_then_R3", "S1-4_finite_check": "foreach_non_finite_check_on_cuda"}}  # 返回


def net_cfg(dlp, a1):
    """建网络所需的三条路线设置。"""
    return {"r1": dlp["route1"], "r2": a1["route2_fNIRSNet"], "r3": a1["route3_ModernTCN_small"]}  # 返回


def candidates(dlp, a1, struct, kf_from_b=None):
    """某个结构的候选列表（固定枚举顺序）。对照只有一个固定设置（序号 0）。
    R1-C-FEAT 按 A1：只取 v1.1 的 12 组枚举中 Kf 等于同折 R1-B 选出值的 4 组（序号保持 12 组中的原序号）。"""
    sfx = suffix(struct)  # 后缀
    if struct.startswith("R1"):  # 路线 1
        if sfx == "A":  # EEG：0–3
            return [dict(c, Kf=None) for c in dlp["candidates"]["enumeration_R1-A"]]  # 不用 Kf
        if sfx == "B":  # fNIRS：0–11
            return list(dlp["candidates"]["enumeration_R1-B_and_R1-C-FEAT"])  # 复制
        if sfx == "C-FEAT":  # 融合：Kf 沿用 R1-B 的选择
            if kf_from_b is None:  # 必须先有 R1-B 的结果
                raise RuntimeError("R1-C-FEAT 需要同一外层折 R1-B 选出的 Kf")  # 停止
            return [c for c in dlp["candidates"]["enumeration_R1-B_and_R1-C-FEAT"] if c["Kf"] == kf_from_b]  # 4 组
        fx = dlp["controls"]["fixed_setting"]  # 对照的固定设置
        return [{"index": dlp["training"]["control_candidate_index"], "F1_D_F2": fx["F1_D_F2"], "dropout": fx["dropout"],
                 "Kf": 15 if sfx == "NIRS-REF" else None, "epochs": fx["epochs"]}]  # 一个候选
    if struct.startswith("R2"):  # 路线 2：(F1, F2) 三组
        cs = [dict(c, Kf=None, dropout=0.0) for c in a1["route2_fNIRSNet"]["candidates"]]  # 候选（无失活；Kf 不用）
    else:  # 路线 3：(D, 失活率) 四组
        cs = [dict(c, Kf=None) for c in a1["route3_ModernTCN_small"]["candidates"]]  # 候选
    if sfx == "EOG":  # 对照：候选序号 0，固定 150 轮
        return [dict(cs[0], epochs=dlp["controls"]["fixed_setting"]["epochs"])]  # 一个候选
    return cs  # 返回


def fit_seed(struct, task, outer, cand_index, inner_index):
    """每次拟合的种子：20261015 + 1e7×结构号 + 1e5×任务号 + 1000×外层被试号 + 10×候选序号 + 内层序号（最终为 0）。"""
    return 20261015 + 10 ** 7 * STRUCTURE_ID[struct] + 10 ** 5 * TASK_ID[task] + 1000 * int(outer) + 10 * int(cand_index) + int(inner_index)  # 返回
