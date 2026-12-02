"""第二阶段的统计（DL-01 v1.1 第 7 节；A1 第 6 节）：路线 1 的 6 项确认性检验族（Holm），其余比较全部探索性。
配对按（任务、被试、结构）唯一，拒绝重复、缺失、非有限，并确认被试恰好是应有的集合。"""
import math  # 有限性
from mlpipe import metrics as MT  # 第一阶段的配对检验与 Holm


def _per_subject(rows, task, cid):
    """{被试: 全体试验平衡准确率}；重复或非有限即报错。"""
    out = {}  # 结果
    for m in rows:  # 逐行
        if m["task"] == task and m["config_id"] == cid:  # 匹配
            s = int(m["subject"]); v = float(m["all_trial_BA"])  # 被试与成绩
            if s in out:  # 重复
                raise RuntimeError(f"{task} {cid} 被试 {s} 重复")  # 停止
            if not math.isfinite(v):  # 非有限
                raise RuntimeError(f"{task} {cid} 被试 {s} 成绩非有限")  # 停止
            out[s] = v  # 记录
    return out  # 返回


def compare(rows, task, a, b, expected):
    """a − b 的按被试配对比较。两方被试集合须完全相同；返回检验结果与是否完整。"""
    x, y = _per_subject(rows, task, a), _per_subject(rows, task, b)  # 两方
    item = {"task": task, "comparison": f"{a}_minus_{b}", "a": a, "b": b}  # 身份
    if not x or not y:  # 一方缺失
        item["status"] = "missing"; return item, False  # 返回
    if sorted(x) != sorted(y):  # 被试不一致
        raise RuntimeError(f"{task} {a} 与 {b} 的被试集合不一致，不能配对")  # 停止
    subs = sorted(x)  # 被试
    item.update(MT.paired_test([x[k] for k in subs], [y[k] for k in subs], {"statistics": STAT}))  # 差值、区间、原始 p
    item.update({"subjects": subs, "status": "computed"})  # 记录
    return item, subs == sorted(expected)  # 是否为应有的全部被试


STAT = None  # 统计设置（由 run 时注入 TRAIN-01 的 statistics 段）


def confirmatory_family(rows, expected, params):
    """路线 1 的 6 项确认性检验：每个任务 R1-C-FEAT 对 R1-A、对 R1-B、对第一阶段 C-E1-N1-FEAT-LDA；6 项齐全且被试完整才给 Holm 结论。"""
    global STAT
    STAT = params["statistics"]  # 注入
    tests, complete = [], True  # 结果、是否完整
    for task in ("T1", "T2"):  # 两个任务
        for b in ("R1-A", "R1-B", "C-E1-N1-FEAT-LDA"):  # 三个比较对象
            item, ok = compare(rows, task, "R1-C-FEAT", b, expected)  # 比较
            complete &= ok and item["status"] == "computed"  # 完整性
            tests.append(item)  # 加入
    if complete:  # 6 项齐全
        adj, rej = MT.holm([t["p_value"] for t in tests])  # Holm
        for t, a_, r in zip(tests, adj, rej):  # 写回
            t.update({"p_holm_family_of_6": a_, "reject_at_0.05": r})  # 记录
    return {"family_status": "complete_family_of_6" if complete else "incomplete_raw_only_pending_merge",
            "family_definition": "路线 1 专属：T1/T2 × (R1-C-FEAT − R1-A, R1-C-FEAT − R1-B, R1-C-FEAT − 第一阶段 C-E1-N1-FEAT-LDA)，Holm over 6",
            "expected_subjects": sorted(expected), "tests": tests}  # 返回


def exploratory(rows, expected, params, routes):
    """全部探索性比较（不校正）：各路线 C-DEC 对 C-FEAT；各路线 A、B、C-FEAT 对第一阶段参照；路线 2、3 的 C-FEAT 对本路线 A、B；
    路线之间同组比较（R2、R3 对 R1，R3 对 R2）。"""
    global STAT
    STAT = params["statistics"]  # 注入
    pairs = []  # 比较清单
    for r in routes:  # 逐路线
        pairs += [(f"{r}-C-DEC", f"{r}-C-FEAT"), (f"{r}-A", "A-E1-LDA"), (f"{r}-B", "B-N1-LDA")]  # 路线内与跨阶段
        if r != "R1":  # 路线 1 的这几项已在确认性族中
            pairs += [(f"{r}-C-FEAT", f"{r}-A"), (f"{r}-C-FEAT", f"{r}-B"), (f"{r}-C-FEAT", "C-E1-N1-FEAT-LDA")]  # 路线 2、3
    for g in ("A", "B", "C-FEAT", "C-DEC"):  # 路线之间
        for a, b in (("R2", "R1"), ("R3", "R1"), ("R3", "R2")):  # 组合
            if a in routes and b in routes:  # 都运行了
                pairs.append((f"{a}-{g}", f"{b}-{g}"))  # 加入
    out = []  # 结果
    for task in ("T1", "T2"):  # 两个任务
        for a, b in pairs:  # 逐项
            item, ok = compare(rows, task, a, b, expected)  # 比较
            item.update({"status_of_inference": "exploratory", "holm": "not_applied", "complete_subject_set": ok})  # 标记
            out.append(item)  # 加入
    return {"definition": "全部探索性（A1 第 6 节，结果前规定）：报告差值、重抽样区间与未校正 p 值，不作确认性或择优显著性结论", "tests": out}  # 返回
