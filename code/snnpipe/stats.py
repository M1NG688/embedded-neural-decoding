"""第三阶段的统计（SNN-01 v1.2 第 6 节）。
确认性：6 项均值非劣效检验，目标量为被试级全体试次 BA 差 d = BA_S − BA_R1 的均值 μ_d；H₀：μ_d ≤ −0.03；
主检验为单侧配对 t（df = n−1），6 项 Holm 校正；配套单侧 95% t 下限（未校正，描述）；均值重抽样下限与 Wilcoxon 只作描述，与主检验不等价。
探索性：沿用第二阶段的双侧配对比较（dlpipe.stats.compare），不校正。"""
import math  # 数学
import numpy as np  # 数组
from scipy import stats as SS  # t 分布与 Wilcoxon
from mlpipe import metrics as MT  # Holm
from dlpipe import stats as DS  # 配对取数与探索性比较

DELTA = 0.03  # 非劣效界值（用户确认）
PAIRS = [("S-A", "R1-A"), ("S-B", "R1-B"), ("S-C", "R1-C-FEAT")]  # 确认性 3 对 × 2 个任务
BOOT_REPS, BOOT_SEED = 10000, 20261021  # 描述性重抽样


def noninferiority_t(d, delta=DELTA):
    """单侧配对 t 非劣效：t = (mean(d)+δ)/(sd(d)/√n)，sd 为样本标准差（ddof=1）；p = P(T_{n−1} ≥ t)。
    全部差值相同（sd = 0）时走单独分支：mean(d) > −δ 则 p = 0，否则 p = 1。返回统计量、p、单侧 95% t 下限。"""
    d = np.asarray(d, dtype=np.float64)  # 差值
    n, m = len(d), float(d.mean())  # 人数、均值
    if np.all(d == d[0]):  # 全部相同（显式分支，不依赖浮点除零）
        return {"n": n, "mean_d": m, "sd_d": 0.0, "t": None, "df": n - 1, "p_one_sided": 0.0 if m > -delta else 1.0,
                "lower95_t_unadjusted": m, "degenerate_all_equal": True}  # 返回
    sd = float(d.std(ddof=1))  # 样本标准差
    se = sd / math.sqrt(n)  # 标准误
    t = (m + delta) / se  # 统计量
    p = float(SS.t.sf(t, df=n - 1))  # 单侧 p
    lo = m - float(SS.t.ppf(0.95, df=n - 1)) * se  # 单侧 95% 下限（未校正）
    return {"n": n, "mean_d": m, "sd_d": sd, "t": t, "df": n - 1, "p_one_sided": p, "lower95_t_unadjusted": lo, "degenerate_all_equal": False}  # 返回


def descriptive(d, delta=DELTA):
    """描述性稳健性报告（与主检验不等价）：均值的配对重抽样单侧 95% 百分位下限；对 d+δ 的单侧 Wilcoxon（位置，不是均值）。"""
    d = np.asarray(d, dtype=np.float64)  # 差值
    rng = np.random.default_rng(BOOT_SEED)  # 固定种子
    idx = rng.integers(0, len(d), size=(BOOT_REPS, len(d)))  # 按被试重抽样
    lo = float(np.quantile(d[idx].mean(1), 0.05))  # 5% 分位数
    x = d + delta  # 平移
    if np.all(x == 0):  # 全零：Wilcoxon 无定义
        w = None  # 记 NA
    else:
        w = float(SS.wilcoxon(x, zero_method="wilcox", alternative="greater", method="approx").pvalue)  # 单侧
    return {"bootstrap_mean_lower95_unadjusted": lo, "bootstrap_reps": BOOT_REPS, "bootstrap_seed": BOOT_SEED,
            "wilcoxon_location_p_one_sided": w, "note": "描述性，与均值 t 主检验不等价；Wilcoxon 检验位置而非均值"}  # 返回


def confirmatory_family(rows, expected):
    """6 项非劣效检验。rows 含 S 与 R1 的被试级记录；6 项齐全且被试恰为 expected 才给 Holm 结论。"""
    tests, complete = [], True  # 结果
    for task in ("T1", "T2"):  # 两个任务
        for s, r in PAIRS:  # 三对
            x, y = DS._per_subject(rows, task, s), DS._per_subject(rows, task, r)  # 被试级（重复、非有限即报错）
            item = {"task": task, "comparison": f"{s}_minus_{r}", "a": s, "b": r, "delta": DELTA}  # 身份
            if not x or not y:  # 缺失
                item["status"] = "missing"; complete = False; tests.append(item); continue  # 记录
            if sorted(x) != sorted(y):  # 被试不一致
                raise RuntimeError(f"{task} {s} 与 {r} 的被试集合不一致，不能配对")  # 停止
            subs = sorted(x)  # 被试
            d = [x[k] - y[k] for k in subs]  # 配对差
            item.update(noninferiority_t(d)); item.update(descriptive(d)); item.update({"subjects": subs, "status": "computed"})  # 计算
            complete &= subs == sorted(expected)  # 被试完整
            tests.append(item)  # 加入
    if complete:  # 6 项齐全
        adj, rej = MT.holm([t["p_one_sided"] for t in tests])  # Holm
        for t, a_, r_ in zip(tests, adj, rej):  # 写回
            t.update({"p_holm_family_of_6": a_, "noninferior_at_0.05": bool(r_)})  # 记录
    return {"family_status": "complete_family_of_6" if complete else "incomplete_raw_only",
            "family_definition": "SNN-01：T1/T2 × (S-A 对 R1-A, S-B 对 R1-B, S-C 对 R1-C-FEAT)；H0: mean(d) <= -0.03；单侧配对 t；Holm over 6",
            "target": "被试级全体试次 BA 差的均值", "expected_subjects": sorted(expected), "tests": tests,
            "interpretation": "非劣效不成立不等于已证明劣效；δ 在已知 R1 结果后设定"}  # 返回


def exploratory(rows, expected, train01_params):
    """探索性比较（不校正，沿用第二阶段的双侧配对比较）：S 对第一阶段参照；S-C-DEC 对 S-C；S 对路线 2、3 的同组；对照不在此列（另在汇总中报告）。"""
    DS.STAT = train01_params["statistics"]  # 注入重抽样与 Wilcoxon 设置
    pairs = [("S-A", "A-E1-LDA"), ("S-B", "B-N1-LDA"), ("S-C", "C-E1-N1-FEAT-LDA"), ("S-C-DEC", "S-C")]  # 跨阶段与组合
    for g_s, g_r in (("S-A", "A"), ("S-B", "B"), ("S-C", "C-FEAT")):  # 与路线 2、3 的同组比较
        for r in ("R2", "R3"):
            pairs.append((g_s, f"{r}-{g_r}"))  # 加入
    out = []  # 结果
    for task in ("T1", "T2"):  # 两个任务
        for a, b in pairs:  # 逐项
            item, ok = DS.compare(rows, task, a, b, expected)  # 比较
            item.update({"status_of_inference": "exploratory", "holm": "not_applied", "complete_subject_set": ok})  # 标记
            out.append(item)  # 加入
    return {"definition": "SNN-01 第 6 节探索性比较：报告差值、重抽样区间与未校正 p 值", "tests": out}  # 返回
