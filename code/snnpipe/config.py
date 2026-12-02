"""读取并核对 SNN-01 v1.2 冻结参数；给出结构、候选、种子、接受条件等固定定义。"""
from pathlib import Path  # 从代码位置定位冻结输入
import json  # 读参数
import math  # 对数
from mlpipe.params import file_sha256  # 与前两阶段相同的哈希函数

SNN_PARAM_PATH = str(Path(__file__).resolve().parents[2].joinpath('项目规划', 'SNN-01_冻结参数_v1.3_20261021.json'))  # 冻结副本 v1.3（开源前改为配置项）
FROZEN_SNN_SHA256 = "3d4446e09d94940ca5ca518f472bb4223e7039fdc9a63aedb6b3188b9ac09759"  # 2026-10-21 v1.3 冻结登记的哈希（用户批准）

MAIN = ["S-A", "S-B", "S-C"]  # 主模型（S-C 依赖同折 S-A、S-B 的选择）
CONTROLS = ["S-EEG-REF", "S-NIRS-REF", "S-EOG"]  # 对照（固定设置）
TRAINED = MAIN + CONTROLS  # 需要训练的结构；S-C-DEC 由 S-A、S-B 组合
STRUCTURE_ID = {"S-A": 15, "S-B": 16, "S-C": 17, "S-EEG-REF": 18, "S-NIRS-REF": 19, "S-EOG": 20}  # 种子里的结构号（方案第 4 节）
TASK_ID = {"T1": 1, "T2": 2}  # 任务号
NEED = {"S-A": "eeg", "S-B": "nirs", "S-C": "both", "S-C-DEC": "both", "S-EEG-REF": "eeg", "S-NIRS-REF": "nirs", "S-EOG": "eog"}  # 接受条件
HIDDEN = {"eeg": 64, "nirs": 32}  # 隐藏层规模（方案 3.2）
# 每个结构的分支：分支名 → (输入数组键, 有效性键, 编码起点规则, 时间步, 时钟Hz)
BRANCHES = {
    "S-A": {"eeg": ("eeg", "eeg_valid_dl", "first", 1000, 100)},
    "S-B": {"nirs": ("nirs", "nirs_valid72", "baseline", 100, 10)},
    "S-C": {"eeg": ("eeg", "eeg_valid_dl", "first", 1000, 100), "nirs": ("nirs", "nirs_valid72", "baseline", 100, 10)},
    "S-EOG": {"eeg": ("eog", "eog_valid_dl", "first", 1000, 100)},
    "S-EEG-REF": {"eeg": ("eeg_ref", "eeg_valid_dl", "first", 300, 100)},
    "S-NIRS-REF": {"nirs": ("nirs_ref", "nirs_valid72", "first", 30, 10)},
}
STANDARDIZE = {"nirs": True, "nirs_ref": True, "eeg": False, "eog": False, "eeg_ref": False}  # fNIRS 两种输入按训练部分逐行标准化；EEG 类不需要
SELF_STD = {"eeg_ref"}  # EEG 参考窗对照：每试次每电极除以参考窗自身的总体标准差（与 θ 的单位“参考窗标准差”一致；下限 1e−6）


def load_params(path=None, require_frozen=True):
    """读取冻结参数并核对哈希。"""
    path = path or SNN_PARAM_PATH  # 调用时取路径
    sha = file_sha256(path)  # 哈希
    if require_frozen and sha != FROZEN_SNN_SHA256:  # 不一致
        raise RuntimeError("SNN-01 参数文件哈希与冻结登记不一致，已停止：" + sha)  # 停止
    with open(path, encoding="utf-8") as f:  # 读取
        p = json.load(f)  # 解析
    p["_sha256"] = sha  # 记下
    return p  # 返回


def expected_U(struct):
    """每个接受试次的 U（方案第 5 节）：Σ_分支 H×该分支执行步数 + 2×主时钟步数。S-A 66000、S-B 3400、S-C 69200。"""
    steps = {br: v[3] for br, v in BRANCHES[struct].items()}  # 各分支步数
    T = steps["eeg"] if "eeg" in steps else next(iter(steps.values()))  # 主时钟步数
    return sum(HIDDEN[kind_of(br)] * t for br, t in steps.items()) + 2 * T  # 合计


def logical_counts(struct):
    """v1.3 第 7 节逻辑计数（每个接受试次固定，按冻结的逐步算法）：PLIF 每分支 H×T_br 次偏置加法、漏电乘法、比较，2H×T_br 次加减；
    LI 两个输出神经元每个主时钟步偏置加法 1、乘法 1、加减 2；窗口平均每个输出神经元 T−1 次加法、1 次乘法。"""
    steps = {br: v[3] for br, v in BRANCHES[struct].items()}  # 各分支步数
    T = steps["eeg"] if "eeg" in steps else next(iter(steps.values()))  # 主时钟步数
    branches = {br: {"plif_updates": HIDDEN[kind_of(br)] * t, "plif_bias_adds": HIDDEN[kind_of(br)] * t, "plif_leak_mults": HIDDEN[kind_of(br)] * t,
                     "plif_addsub": 2 * HIDDEN[kind_of(br)] * t, "plif_compares": HIDDEN[kind_of(br)] * t} for br, t in steps.items()}  # 分支
    readout = {"li_bias_adds": 2 * T, "li_leak_mults": 2 * T, "li_addsub": 4 * T, "window_avg_adds": 2 * (T - 1), "window_avg_mults": 2}  # 读出
    return {"readout": readout, "branches": branches}  # 返回


def max_AC(struct, n_inputs):
    """每个试次 AC 的理论上限（全部输入、全部隐藏神经元每步都发放）：用于核验计数合法范围。"""
    out = 0  # 合计
    for br, v in BRANCHES[struct].items():  # 逐分支
        H, T = HIDDEN[kind_of(br)], v[3]  # 规模与步数
        out += T * n_inputs[br] * H + (T - 1) * H * H + T * H * 2  # 输入、循环（末步不计）、读出
    return out  # 返回


def kind_of(branch):
    """分支类型（eeg 或 nirs），决定隐藏层规模与候选表。"""
    return "eeg" if branch == "eeg" else "nirs"  # 返回


def a_from_tau(tau0):
    """PLIF 参数初值：k = sigmoid(a) = 1/τ₀ ⇒ a₀ = −ln(τ₀ − 1)。"""
    return -math.log(float(tau0) - 1.0)  # 返回


def candidates(snn, struct, inherited=None):
    """候选列表（序号从 0 开始；θ 变化最快，其次 τ₀，最后 λ）。对照为一个固定设置；S-C 为继承的一个设置。"""
    c = snn["candidates"]  # 候选表
    if struct in ("S-A", "S-B"):  # 主模型
        tab = c["S-A"] if struct == "S-A" else c["S-B"]  # 对应表
        thetas = tab["theta_ref_std"] if struct == "S-A" else tab["theta_std_units"]  # 阈值
        out, idx = [], 0  # 结果
        for lam in tab["lambda_rate"]:  # 最慢
            for tau in tab["tau0_steps"]:  # 其次
                for th in thetas:  # 最快
                    out.append({"index": idx, "theta": float(th), "tau0": float(tau), "lambda": float(lam)}); idx += 1  # 加入
        return out  # 8 组
    if struct == "S-C":  # 双模态：只继承同折 S-A、S-B 选出的设置
        if inherited is None:  # 必须先有
            raise RuntimeError("S-C 需要同一外层折 S-A、S-B 选出的设置")  # 停止
        a, b = inherited  # 两个分支的设置
        return [{"index": 0, "eeg": {k: a[k] for k in ("theta", "tau0", "lambda")}, "nirs": {k: b[k] for k in ("theta", "tau0", "lambda")},
                 "from_S-A": a["index"], "from_S-B": b["index"]}]  # 一个设置
    fx = c["controls_fixed"]  # 对照
    th = fx[struct]["theta"]  # 阈值
    return [{"index": 0, "theta": float(th), "tau0": float(fx["all"]["tau0_steps"]), "lambda": float(fx["all"]["lambda_rate"])}]  # 一个设置


def branch_settings(struct, cand):
    """每个分支的 (θ, τ₀, λ)。"""
    if struct == "S-C":  # 双模态
        return {"eeg": cand["eeg"], "nirs": cand["nirs"]}  # 两个分支
    br = list(BRANCHES[struct])[0]  # 单分支
    return {br: {"theta": cand["theta"], "tau0": cand["tau0"], "lambda": cand["lambda"]}}  # 返回


def fit_seed(struct, task, outer, cand_index, inner_index):
    """种子公式同第二阶段：20261015 + 1e7×结构号 + 1e5×任务号 + 1000×外层被试号 + 10×候选序号 + 内层序号（最终为 0）。"""
    return 20261015 + 10 ** 7 * STRUCTURE_ID[struct] + 10 ** 5 * TASK_ID[task] + 1000 * int(outer) + 10 * int(cand_index) + int(inner_index)  # 返回
