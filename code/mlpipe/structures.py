"""候选结构的定义：34 个 ABC 结构从冻结清单读取（核对哈希与合法性），另加 TRAIN-01 第 9 节的 5 个混杂对照。"""
from pathlib import Path  # 从代码位置定位冻结输入
import json  # 读取清单
from .params import DEFAULT_ABC34_PATH, file_sha256  # 冻结清单的位置、哈希计算

FROZEN_ABC34_SHA256 = "bbc6a5818d70381113d67c8e0e50e78b9026844883b479031317683f06d887f0"  # 登记的清单哈希

# 5 个对照：编号、特征字段、接受条件。全部用 LDA，单头。
CONTROLS = [
    ("EEG-REF-E1-LDA", "REF_E1", "eeg"),  # 参考窗的绝对对数功率
    ("EEG-REF-E2-LDA", "REF_E2", "eeg"),  # 参考窗的绝对对数方差、移动性、复杂度
    ("NIRS-REF-LDA", "REF_N", "nirs"),  # 参考窗的绝对水平与斜率
    ("EOG-E1-LDA", "EOG_E1", "eog"),  # 眼电通道按 E1 的定义
    ("EOG-E2-LDA", "EOG_E2", "eog"),  # 眼电通道按 E2 的定义
]
LEGAL = {"A": ({"E1", "E2"}, {None}, {None}), "B": ({None}, {"N1", "N2", "N3"}, {None}),
         "C": ({"E1", "E2"}, {"N1", "N2", "N3"}, {"FEAT", "DEC"})}  # 各组允许的（脑电特征、fNIRS 特征、融合方式）


ML01_PATH = str(Path(__file__).resolve().parents[2].joinpath('交接输出', '2026-10-14_ML-01_传统路线矩阵审核', 'ML-01_76种候选结构.json'))  # 76 种候选清单（含 D42）
FROZEN_ML01_SHA256 = "7196b7928d75eeb195e93724e3225fa03e9978c07ded37f099dd0701038d18e9"  # 登记的清单哈希
D_CONTROLS = ["D1-N1-LDA", "D3-E1-N1-FEAT-LDA"]  # 类别内打乱配对对照只评估这两个结构（DGEN-01 10.2）


def load_d_structures(path=ML01_PATH):
    """D 路线的 42 个结构，从 ML-01 清单读取并核对。生成分支的特征字段为 GEN_N1/GEN_N2/GEN_N3。"""
    sha = file_sha256(path)  # 清单哈希
    if sha != FROZEN_ML01_SHA256:  # 与登记不一致
        raise RuntimeError("ML-01 清单哈希与登记不一致，已停止：" + sha)  # 停止
    with open(path, encoding="utf-8") as f:  # 读取
        doc = json.load(f)  # 解析
    out, seen = [], set()  # 结果与已见编号
    for c in doc["candidates"]:  # 逐个候选
        if not c["group"].startswith("D"):  # 只取 D 组
            continue  # 跳过 ABC
        if c["id"] in seen:  # 编号重复
            raise RuntimeError("ML-01 清单中编号重复：" + c["id"])  # 停止
        seen.add(c["id"])  # 记下
        n = c["nirs_features"]  # 两个来源共用的 N 特征组
        if n not in ("N1", "N2", "N3") or c["classifier_family"] not in ("LDA", "SVM"):  # 不合法
            raise RuntimeError("D 组出现不合法的组合：" + c["id"])  # 停止
        if c["group"] == "D1" and c["eeg_features"] is None and c["fusion"] is None:  # 只用生成信号
            branches, need = [("gen", "GEN_" + n)], "d13"  # 一个分支
        elif c["group"] == "D2" and c["eeg_features"] is None and c["fusion"] in ("FEAT", "DEC"):  # 真实 fNIRS + 生成
            branches, need = [("nirs", n), ("gen", "GEN_" + n)], "d2"  # 真实在前、生成在后
        elif c["group"] == "D3" and c["eeg_features"] in ("E1", "E2") and c["fusion"] in ("FEAT", "DEC"):  # 脑电 + 生成
            branches, need = [("eeg", c["eeg_features"]), ("gen", "GEN_" + n)], "d13"  # 脑电在前、生成在后
        else:  # 其他组合
            raise RuntimeError("D 组出现不合法的组合：" + c["id"])  # 停止
        out.append({"id": c["id"], "group": c["group"], "branches": branches, "fusion": c["fusion"],
                    "family": c["classifier_family"], "need": need, "is_control": False})  # 加入
    if [sum(1 for s in out if s["group"] == g) for g in ("D1", "D2", "D3")] != [6, 12, 24]:  # 数量必须是 6、12、24
        raise RuntimeError("D 组的结构数量不是 6、12、24")  # 停止
    return out, sha  # 返回


def load_structures(path=DEFAULT_ABC34_PATH, include_controls=True):
    """返回结构列表。每个结构是一个字典：编号、组、各分支的特征字段、融合方式、分类器家族、接受条件。"""
    sha = file_sha256(path)  # 清单哈希
    if sha != FROZEN_ABC34_SHA256:  # 与登记不一致
        raise RuntimeError("ABC34 清单哈希与登记不一致，已停止：" + sha)  # 停止
    with open(path, encoding="utf-8") as f:  # 读取冻结清单
        doc = json.load(f)  # 解析
    items = doc["candidates"] if isinstance(doc, dict) else doc  # 取候选列表
    out, seen = [], set()  # 结果与已见编号
    for c in items:  # 逐个候选
        if c["id"] in seen:  # 编号重复
            raise RuntimeError("ABC34 清单中编号重复：" + c["id"])  # 停止
        seen.add(c["id"])  # 记下
        eeg_ok, nirs_ok, fus_ok = LEGAL.get(c["group"], (set(), set(), set()))  # 该组的合法取值
        if c["eeg_features"] not in eeg_ok or c["nirs_features"] not in nirs_ok or c["fusion"] not in fus_ok \
                or c["classifier_family"] not in ("LDA", "SVM"):  # 组合不合法
            raise RuntimeError("ABC34 清单中出现不合法的组合：" + c["id"])  # 停止
        branches = []  # 该结构用到的分支，脑电在前、fNIRS 在后
        if c["eeg_features"]:  # 有脑电分支
            branches.append(("eeg", c["eeg_features"]))  # 例如 ("eeg", "E1")
        if c["nirs_features"]:  # 有 fNIRS 分支
            branches.append(("nirs", c["nirs_features"]))  # 例如 ("nirs", "N1")
        need = "both" if len(branches) == 2 else branches[0][0]  # 接受条件：两路都要，或只要一路
        out.append({"id": c["id"], "group": c["group"], "branches": branches, "fusion": c["fusion"],
                    "family": c["classifier_family"], "need": need, "is_control": False})  # 加入列表
    if len(out) != 34:  # 数量必须是 34
        raise RuntimeError(f"ABC34 清单有 {len(out)} 个结构，不是 34")  # 停止
    if include_controls:  # 需要对照时
        for cid, key, need in CONTROLS:  # 逐个对照
            out.append({"id": cid, "group": "CONTROL", "branches": [(need, key)], "fusion": None,
                        "family": "LDA", "need": need, "is_control": True})  # 单头 LDA
    return out, sha  # 返回全部结构和清单哈希
