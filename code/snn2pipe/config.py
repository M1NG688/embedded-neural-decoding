"""SNN-02 的臂、候选、种子、接受条件与路线一超参数继承（补充方案 v0.3.1 第 4、5 节）。
E_max 与检查点间隔由合成计时确定后登记在预算文件中；未登记时正式入口拒绝运行（6号 清单 §7）。"""
import hashlib  # 来源哈希
import json  # 读记录
import os  # 路径
import datetime  # 批准/取消时间字段
import re  # SHA-256 字段

TRAINED = ["S2A-I", "S2A-II", "S2B-I", "S2B-II", "S2C-FEAT-I", "S2C-FEAT-II"]  # 需要训练的臂（C-FEAT 依赖同折 A、B 的选择）
DEC = {"S2C-DEC-I": ("S2A-I", "S2B-I"), "S2C-DEC-II": ("S2A-II", "S2B-II")}  # 决策融合：两路概率等权平均，不训练
ARM_ORDER = ["S2A-I", "S2A-II", "S2B-I", "S2B-II", "S2C-DEC-I", "S2C-FEAT-I", "S2C-DEC-II", "S2C-FEAT-II"]  # 臂 ID 顺序（方案第 7 节）
NEED = {"S2A-I": "eeg", "S2A-II": "eeg", "S2B-I": "nirs", "S2B-II": "nirs",
        "S2C-FEAT-I": "both", "S2C-FEAT-II": "both", "S2C-DEC-I": "both", "S2C-DEC-II": "both"}  # 接受条件（C：有效头皮电极 ≥ 24 且有效物理通道 ≥ 29）
GROUP = {"S2A-I": "A", "S2A-II": "A", "S2B-I": "B", "S2B-II": "B", "S2C-FEAT-I": "C", "S2C-FEAT-II": "C", "S2C-DEC-I": "C", "S2C-DEC-II": "C"}  # 组
REFERENCE = {"A": "R1-A", "B": "R2-B", "C": "R1-C-DEC"}  # 同组参照（方案第 6 节）
STRUCTURE_ID = {"S2A-I": 21, "S2A-II": 22, "S2B-I": 23, "S2B-II": 24, "S2C-FEAT-I": 25, "S2C-FEAT-II": 26}  # 种子里的结构号（接在 SNN-01 的 15–20 之后）
TASK_ID = {"T1": 1, "T2": 2}  # 任务号
TAU0 = 2.0  # 全部候选 τ₀ = 2
ROUTE = {"S2A-I": 1, "S2B-I": 1, "S2C-FEAT-I": 1, "S2C-DEC-I": 1, "S2A-II": 2, "S2B-II": 2, "S2C-FEAT-II": 2, "S2C-DEC-II": 2}  # 路线


def candidates(arm):
    """候选（序号从 0 开始；表中第一个设置变化最快）。"""
    if arm in ("S2A-I", "S2B-I"):  # λ ∈ {0, 1}
        return [{"index": i, "lambda": float(lam), "tau0": TAU0} for i, lam in enumerate((0, 1))]  # 2 个
    if arm == "S2A-II":  # K ∈ {2, 4} 变化最快，其次第二层是否循环；λ = 1
        return [{"index": i, "K": K, "rec2": rec, "lambda": 1.0, "tau0": TAU0} for i, (rec, K) in enumerate((r, k) for r in (False, True) for k in (2, 4))]  # 4 个
    if arm == "S2B-II":  # 第一层是否循环；λ = 1
        return [{"index": i, "rec1": rec, "lambda": 1.0, "tau0": TAU0} for i, rec in enumerate((False, True))]  # 2 个
    raise RuntimeError(f"{arm} 没有内层候选（C-FEAT 只继承同折 A、B 的选择）")  # C-FEAT


def feat_setting(arm, chosen_a, chosen_b):
    """C-FEAT 的唯一设置：只继承同折 A、B 选出的超参数（不继承权重）。λ_A、λ_B 分别取自 A、B。"""
    return {"index": 0, "A": dict(chosen_a), "B": dict(chosen_b), "lambda_A": float(chosen_a["lambda"]), "lambda_B": float(chosen_b["lambda"])}  # 返回


def fit_seed(arm, task, outer, cand_index, inner_index):
    """种子公式同第二阶段与 SNN-01：20261015 + 1e7×结构号 + 1e5×任务号 + 1000×外层被试号 + 10×候选序号 + 内层序号（最终为 0）。"""
    return 20261015 + 10 ** 7 * STRUCTURE_ID[arm] + 10 ** 5 * TASK_ID[task] + 1000 * int(outer) + 10 * int(cand_index) + int(inner_index)  # 返回


def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()  # 返回


def registry_path():
    """第二阶段来源登记的位置：<项目根目录>/项目规划/<登记文件名>。"""
    from . import SOURCE_REGISTRY_NAME  # 文件名
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "项目规划", SOURCE_REGISTRY_NAME)  # 返回


def load_registry(path=None):
    """读取第二阶段来源登记，并核对它的哈希等于代码中绑定的独立锚（不从待核目录生成期望值）。"""
    from . import SOURCE_REGISTRY_SHA256  # 锚
    p = path or registry_path()  # 路径
    if sha_file(p) != SOURCE_REGISTRY_SHA256:
        raise RuntimeError("第二阶段来源登记的哈希与代码绑定的值不一致，拒绝使用")  # 停止
    return json.load(open(p, encoding="utf-8"))  # 返回


def check_source(dl_dir, rel, registry):
    """待读文件必须在登记中，且实际哈希等于登记值（本地目录自己的清单不作为依据）。返回哈希。"""
    want = registry["files"].get(rel)  # 登记值
    if want is None:
        raise RuntimeError(f"{rel} 不在第二阶段来源登记中，拒绝读取")  # 停止
    got = sha_file(os.path.join(dl_dir, rel))  # 实际
    if got != want:
        raise RuntimeError(f"{rel} 与第二阶段来源登记的哈希不符（不是获审正式运行的原件）")  # 停止
    if sha_file(os.path.join(dl_dir, "run_identity.json")) != registry["dl_run_identity_sha256"]:
        raise RuntimeError("第二阶段结果目录的 run_identity.json 与来源登记不符")  # 停止
    return got  # 返回


def inherit_route1(dl_dir, task, outer, registry=None):
    """路线一逐外层折继承第二阶段同一折 R1-A、R2-B 在开发数据上选出的设置（方案 4.1）；另读同折 R1-B 的设置，
    只用于计算 C 组参照 R1-C-DEC（= 同折 R1-A + R1-B）的运算计数，不用于 SNN 网络。
    返回 {"R1-A", "R2-B", "R1-B": 候选, "sources": {文件: sha256}}。错折、错任务、缺字段、重复都拒绝；不读取任何测试 BA。"""
    out, src = {}, {}  # 结果、来源
    for cfg, need in (("R1-A", ("F1_D_F2", "dropout")), ("R2-B", ("F1", "F2")), ("R1-B", ("F1_D_F2", "dropout", "Kf"))):  # 三个参照
        path = os.path.join(dl_dir, "models", f"{task}_{cfg}.json")  # 第二阶段模型记录（含每折选择）
        check_source(dl_dir, f"models/{task}_{cfg}.json", registry or load_registry())  # 先对照独立登记
        recs = [r for r in json.load(open(path, encoding="utf-8")) if int(r["outer_fold"]) == int(outer)]  # 本折
        if len(recs) != 1:  # 必须恰好一条
            raise RuntimeError(f"{path} 中 {task} 外层折 {outer} 的记录数为 {len(recs)}，应为 1")  # 停止
        r = recs[0]  # 记录
        if r.get("task") != task or r.get("config_id") != cfg:  # 身份
            raise RuntimeError(f"{path} 的记录身份不符：{r.get('task')}/{r.get('config_id')}")  # 停止
        c = r["chosen_candidate"]  # 开发数据上选出的设置
        miss = [k for k in need if k not in c]  # 必需字段
        if miss:
            raise RuntimeError(f"{path} 外层折 {outer} 的选择缺字段 {miss}")  # 停止
        out[cfg] = dict(c); src[os.path.basename(path)] = sha_file(path)  # 记录
    out["sources"] = src  # 来源哈希
    return out  # 返回


WORKERS_CAP = 16  # 用户批准的资源规则：SNN 只用 CPU，最多 16 个进程


def _check_approval(ap, path, b, synthetic):
    """核对批准记录；返回 (policy, h)。policy=limit 时 h 为正数；policy=none 时 h=None。
    正式运行要求 supersedes 指向旧批准；合成测试允许旧批准为空（supersedes=None）。"""
    if ap.get("budget_sha256") != sha_file(path) or ap.get("approved_by") != "用户" or ap.get("approved_workers") != b["workers"] or not ap.get("approved_at"):
        raise RuntimeError("批准记录与预算文件不符（哈希、批准人、进程数或时间缺失），拒绝运行")  # 停止
    if not (isinstance(ap.get("approved_workers"), int) and not isinstance(ap.get("approved_workers"), bool) and ap["approved_workers"] > 0):
        raise RuntimeError("批准记录的 approved_workers 不是正整数")  # 停止
    try:
        datetime.datetime.fromisoformat(ap["approved_at"])  # 允许带时区/日期
    except (TypeError, ValueError):
        raise RuntimeError("批准记录的 approved_at 不是有效 ISO 时间")  # 停止
    policy = ap.get("deadline_policy", "limit")  # 缺省按旧行为 limit
    if not isinstance(policy, str):
        raise RuntimeError("deadline_policy 字段不是字符串")  # 停止
    if policy == "limit":
        h = ap.get("wall_clock_limit_hours")  # 墙钟上限（执行约束，不改实验预算）
        if not (isinstance(h, (int, float)) and not isinstance(h, bool) and h > 0):
            raise RuntimeError("批准记录缺少有效的墙钟上限 wall_clock_limit_hours")  # 停止
        return policy, h
    if policy == "none":
        if ap.get("wall_clock_limit_hours") is not None:
            raise RuntimeError("deadline_policy=none 时不得同时给出 wall_clock_limit_hours")  # 停止
        c = ap.get("deadline_cancelled")  # 取消记录
        if not isinstance(c, dict) or c.get("by") != "用户" or not isinstance(c.get("reason"), str) or not c.get("reason").strip():
            raise RuntimeError("deadline_policy=none 缺少 deadline_cancelled（by/at/reason）")  # 停止
        try:
            datetime.datetime.fromisoformat(c.get("at"))  # at 必须是有效 ISO 时间
        except (TypeError, ValueError):
            raise RuntimeError("deadline_cancelled.at 不是有效 ISO 时间")  # 停止
        sup = c.get("supersedes_approval_sha256")  # 被取代的旧批准
        if synthetic:
            if sup is not None and not (isinstance(sup, str) and re.fullmatch(r"[0-9a-f]{64}", sup)):
                raise RuntimeError("合成迁移的 supersedes_approval_sha256 非法")  # 停止
        elif not (isinstance(sup, str) and re.fullmatch(r"[0-9a-f]{64}", sup)):
            raise RuntimeError("正式迁移的 supersedes_approval_sha256 必须是旧批准的 SHA-256")  # 停止
        return policy, None
    raise RuntimeError(f"未知 deadline_policy：{policy!r}")  # 停止


def load_budget(path, synthetic, approval=None):
    """预算文件：{"kind": "formal"|"synthetic", "max_epochs", "checkpoint_every", "workers", "threads_per_process": 1, …}。
    正式运行必须有批准记录；合成运行可选批准记录（用于同一预算切换 limited/none 的自检）。
    批准记录：budget_sha256、approved_by、approved_workers、approved_at，以及 deadline_policy=limit/none。
    返回（预算, 批准记录或 None）。"""
    if path is None or not os.path.exists(path):
        raise RuntimeError("预算文件不存在：E_max 与检查点间隔尚未登记，入口拒绝运行")  # 停止
    b = json.load(open(path, encoding="utf-8"))  # 读取
    if b.get("kind") != ("synthetic" if synthetic else "formal"):
        raise RuntimeError("预算类型与运行模式不符（合成预算只能用于合成运行，正式预算只能用于正式运行）")  # 停止
    for k in ("max_epochs", "checkpoint_every", "workers"):
        if not (isinstance(b.get(k), int) and not isinstance(b.get(k), bool) and b[k] > 0):
            raise RuntimeError(f"预算文件的 {k} 缺失或不是正整数")  # 停止
    if b["max_epochs"] % b["checkpoint_every"] or b["workers"] > WORKERS_CAP or b.get("threads_per_process") != 1:
        raise RuntimeError("预算不合规：E_max 须为检查点间隔的整数倍，进程数 ≤ 16，每进程 1 线程")  # 停止
    if synthetic:
        if approval is None:
            h = b.get("wall_clock_limit_hours")  # 合成运行可选的墙钟上限（自检用）
            if h is not None and not (isinstance(h, (int, float)) and not isinstance(h, bool) and h > 0):
                raise RuntimeError("合成预算的 wall_clock_limit_hours 非法")  # 停止
            return b, None  # 合成运行无需批准
        if not os.path.exists(approval):
            raise RuntimeError("合成运行给出了批准路径但文件不存在")  # 停止
        ap = json.load(open(approval, encoding="utf-8"))  # 批准记录
        _check_approval(ap, path, b, synthetic=True)  # 同一套正式批准校验函数
        return b, ap  # 返回
    if approval is None or not os.path.exists(approval):
        raise RuntimeError("正式运行需要用户批准记录（--approval），草案预算不能直接使用")  # 停止
    ap = json.load(open(approval, encoding="utf-8"))  # 批准记录
    _check_approval(ap, path, b, synthetic=False)  # 校验
    return b, ap  # 返回
