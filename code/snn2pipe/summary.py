"""SNN-02 的统计与上板资格（补充方案 v0.3.1 第 6、7 节）。
统计（探索性）：16 项 = A 4 + B 4 + C 8（臂 × T1/T2），被试级全体试次 BA 差 d = BA_SNN − BA_参照，单侧配对 t、δ = 0.05、16 项 Holm；
R1-B 只做描述（差值与区间，不给 p 值）。上板资格：共同接受集合上逐折纯乘法比值，任务内对非 NA 折等权，T1 与 T2 都 ≤ 0.8 才满足代理。"""
import math  # 数学
import numpy as np  # 数组
from scipy import stats as SS  # t 分布
from mlpipe import evaluate as EV, metrics as MT  # 全体试次 BA、Holm
from snnpipe.stats import noninferiority_t  # 单侧配对 t（含 sd=0 退化分支，沿用继承规则）
from . import config as C2  # 臂定义

DELTA = 0.05  # 探索性检验界值
RATIO_MAX = 0.8  # 代理阈值
TESTED = ["S2A-I", "S2A-II", "S2B-I", "S2B-II", "S2C-DEC-I", "S2C-FEAT-I", "S2C-DEC-II", "S2C-FEAT-II"]  # 进入检验族的臂（× T1/T2 = 16）


def subject_ba(rows):
    """rows：逐试次记录（含 task、arm 或参照名 cfg、subject、label、score、accepted）。返回 {(task, 名称): {被试: BA}}，被拒绝的试次按判错计。"""
    groups, seen = {}, set()  # 分组、已见试次
    for r in rows:
        key = (r["task"], r["name"], int(r["subject"]), int(r["original_session"]), int(r["trial_ordinal"]))  # 试次身份
        if key in seen:
            raise RuntimeError(f"逐试次记录重复：{key}")  # 不靠字典覆盖或合并
        seen.add(key)  # 记录
        groups.setdefault((r["task"], r["name"], int(r["subject"])), []).append(r)  # 归组
    out = {}  # 结果
    for (task, name, s), lst in groups.items():
        y = np.array([int(r["label"]) for r in lst]); acc = np.array([int(r["accepted"]) == 1 for r in lst])  # 标签与接受
        score = np.array([float(r["score"]) if r["accepted"] in (1, "1") else np.nan for r in lst])  # 分数
        d = out.setdefault((task, name), {})  # 该组（每个被试只来自一组记录，归组时已合并，这里再拒绝非法值）
        if not ((acc & ~np.isfinite(score)).sum() == 0 and set(np.unique(y)) <= {0, 1}):
            raise RuntimeError(f"{task} {name} 被试 {s} 的接受试次分数非有限或标签非法")  # 停止
        d[s] = float(EV.all_trial_ba(y, score, acc))  # 全体试次 BA
    return out  # 返回


def family16(sba, expected):
    """16 项探索性单侧配对 t（δ = 0.05）+ Holm；被试集合不完整时只报原始 p，不给 Holm 结论。另附 B 臂对 R1-B 的描述。"""
    tests, complete = [], True  # 结果
    for task in ("T1", "T2"):
        for arm in TESTED:
            ref = C2.REFERENCE[C2.GROUP[arm]]  # 同组参照
            x, y = sba.get((task, arm), {}), sba.get((task, ref), {})  # 被试级
            item = {"task": task, "arm": arm, "reference": ref, "delta": DELTA}  # 身份
            if not x or not y:
                item["status"] = "missing"; complete = False; tests.append(item); continue  # 缺失
            if sorted(x) != sorted(y):
                raise RuntimeError(f"{task} {arm} 与 {ref} 的被试集合不一致，不能配对")  # 停止
            subs = sorted(x); d = [x[s] - y[s] for s in subs]  # 配对差
            if not all(math.isfinite(v) and -1.0 <= v <= 1.0 for v in d):
                raise RuntimeError(f"{task} {arm} 与 {ref} 的 BA 差非法")  # 停止
            item.update(noninferiority_t(d, DELTA)); item.update({"subjects": subs, "status": "computed"})  # 计算
            complete &= subs == sorted(expected)  # 完整
            tests.append(item)  # 加入
    if complete:
        adj, rej = MT.holm([t["p_one_sided"] for t in tests])  # Holm（16 项）
        for t, a_, r_ in zip(tests, adj, rej):
            t.update({"p_holm_family_of_16": a_, "noninferior_at_0.05": bool(r_)})  # 写回
    desc = []  # R1-B 只做描述
    for task in ("T1", "T2"):
        for arm in ("S2B-I", "S2B-II"):
            x, y = sba.get((task, arm), {}), sba.get((task, "R1-B"), {})  # 被试级
            if x and y and sorted(x) == sorted(y):
                d = np.array([x[s] - y[s] for s in sorted(x)]); n = len(d); se = d.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")  # 差值
                h = float(SS.t.ppf(0.975, n - 1)) * se if n > 1 else float("nan")  # 半宽
                desc.append({"task": task, "arm": arm, "reference": "R1-B", "mean_d": float(d.mean()), "ci95": [float(d.mean() - h), float(d.mean() + h)], "n": n})  # 描述
    return {"family_status": "complete_family_of_16" if complete else "incomplete_raw_only", "tests": tests, "r1b_descriptive_only": desc,
            "definition": "补充方案预先列明的探索性检验：H0 mean(d) <= -0.05；单侧配对 t；16 项 Holm；参照 A:R1-A、B:R2-B、C:R1-C-DEC",
            "interpretation": "未证实非劣效不等于已证明劣效；原测试数据已启发本方案的设计，检验为探索性；准确率是否可接受由用户判断"}  # 返回


def fold_ratios(arm_rows, ref_mult, ref_acc):
    """一个臂、一个任务：arm_rows 为逐试次记录；ref_mult[外层折] 为参照每试次的纯乘法（固定值）；ref_acc[(外层折, 被试, 段, 序号)] 为参照是否接受。
    返回 {外层折: {"ratio", "n_common", "n_test", "coverage"}}，无共同接受试次的折 ratio 为 None（NA，不补 0）。"""
    folds = {}  # 分组
    for r in arm_rows:
        folds.setdefault(int(r["outer_fold"]), []).append(r)  # 归组
    out = {}  # 结果
    for f, lst in sorted(folds.items()):
        common = [r for r in lst if int(r["accepted"]) == 1 and ref_acc[(f, int(r["subject"]), int(r["original_session"]), int(r["trial_ordinal"]))]]  # 共同接受
        if not common:
            out[f] = {"ratio": None, "n_common": 0, "n_test": len(lst), "coverage": 0.0}; continue  # NA
        if not (ref_mult[f] > 0 and math.isfinite(ref_mult[f])):
            raise RuntimeError(f"外层折 {f} 的参照乘法次数非法，无法计算比值")  # 不静默置 0
        m = float(np.mean([int(r["ops_mult"]) for r in common]))  # 共同集合上的平均乘法
        out[f] = {"ratio": m / ref_mult[f], "n_common": len(common), "n_test": len(lst), "coverage": len(common) / len(lst)}  # 比值
    return out  # 返回


def task_ratio(per_fold):
    """任务内对非 NA 的折等权平均；返回 (r, 参与折数)。没有任何非 NA 折时 r 为 None。"""
    vals = [v["ratio"] for v in per_fold.values() if v["ratio"] is not None]  # 非 NA
    return (float(np.mean(vals)) if vals else None), len(vals)  # 返回


def check_arm_values(group, arms):
    """自动筛选前逐项核对：比值为 None（全部折 NA 或无法计算）、非有限或为负，BA 不在 [0,1]，参数量非正或非有限，都不得静默删除或参与。
    返回问题清单（空表示可以自动筛选）。"""
    bad = []  # 问题
    for a, v in arms.items():
        for k in ("r_T1", "r_T2"):
            x = v.get(k)
            if x is None:
                bad.append(f"{a} 的 {k} 无法判定（全部折 NA 或分母无效）")  # 不能静默删除候选
            elif not (isinstance(x, (int, float)) and math.isfinite(x) and x >= 0):
                bad.append(f"{a} 的 {k} 非法：{x}")  # 非有限或负
        for k in ("BA_T1", "BA_T2"):
            x = v.get(k)
            if not (isinstance(x, (int, float)) and math.isfinite(x) and 0.0 <= x <= 1.0):
                bad.append(f"{a} 的 {k} 非法：{x}")  # BA
        x = v.get("params")
        if not (isinstance(x, (int, float)) and math.isfinite(x) and x > 0):
            bad.append(f"{a} 的部署参数量非法：{x}")  # 参数量
    return bad  # 返回


def choose_deploy(group, arms):
    """arms：{臂: {"r_T1", "r_T2", "BA_T1", "BA_T2", "params"}}（同组全部臂）。返回 {"arm", "meets_proxy", "note", "problems"}。
    先 check_arm_values：有任何问题就不自动选择（arm 为 None），把问题交用户判断。
    有合格臂（T1、T2 都 ≤ 0.8）：在合格臂中按 帕累托(BA_T1, BA_T2) → 平均 BA 高 → 参数量少 → 臂 ID 顺序；
    都不合格：max(r_T1, r_T2) 小 → (r_T1 + r_T2)/2 小 → 参数量少 → 臂 ID 顺序，标为"例外基准（未满足代理）"。"""
    bad = check_arm_values(group, arms)  # 核对
    if bad:
        return {"arm": None, "meets_proxy": None, "note": "无法自动判定，交用户", "problems": bad}  # 停止自动筛选
    order = {a: i for i, a in enumerate(C2.ARM_ORDER)}  # 臂 ID 顺序
    ok = {a: v for a, v in arms.items() if v["r_T1"] <= RATIO_MAX and v["r_T2"] <= RATIO_MAX}  # 合格
    if ok:
        pareto = [a for a, v in ok.items() if not any(w["BA_T1"] >= v["BA_T1"] and w["BA_T2"] >= v["BA_T2"] and (w["BA_T1"] > v["BA_T1"] or w["BA_T2"] > v["BA_T2"])
                                                     for b, w in ok.items() if b != a)]  # 帕累托
        pick = sorted(pareto, key=lambda a: (-(ok[a]["BA_T1"] + ok[a]["BA_T2"]) / 2, ok[a]["params"], order[a]))[0]  # 选择
        return {"arm": pick, "meets_proxy": True, "note": "合格臂中按帕累托 → 平均 BA → 参数量 → 臂 ID 选择（看到测试分数之后的部署选择，事后选择）", "problems": []}  # 返回
    pick = sorted(arms, key=lambda a: (max(arms[a]["r_T1"], arms[a]["r_T2"]), (arms[a]["r_T1"] + arms[a]["r_T2"]) / 2, arms[a]["params"], order[a]))[0]  # 兜底
    return {"arm": pick, "meets_proxy": False, "note": "例外基准（未满足代理）", "problems": []}  # 返回
