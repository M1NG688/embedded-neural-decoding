"""指标与统计。主口径是“全体试验”：被拒绝的试验按判错计入，分母固定为名义试验数。"""
import numpy as np  # 数值计算
from scipy import stats  # 符号秩检验
from sklearn.metrics import roc_auc_score  # 曲线下面积（只在保留试验上算）


def _core(y, pred, acc):
    """由标签、预测、是否接受，算出准确率、两类召回、平衡准确率、宏平均 F1。pred 中被拒绝的为 −1。
    某一类的名义数为 0 时，该类召回、平衡准确率和宏 F1 记为缺失，不用分母取 1 的办法凑出数值。"""
    n = len(y)  # 名义试验数
    correct = (pred == y) & acc  # 给出输出且判对
    rec, f1 = [], []  # 两类召回、两类 F1
    for k in (0, 1):  # 静息 0、心算 1
        nk = int((y == k).sum())  # 该类名义数
        tp = int((correct & (y == k)).sum())  # 判对的该类试验
        fp = int((acc & (pred == k) & (y != k)).sum())  # 被错判成该类的
        fn = nk - tp  # 该类里没判对的（含被拒绝的）
        rec.append(tp / nk if nk > 0 else np.nan)  # 召回 = 判对数 / 名义数；该类不存在时缺失
        f1.append(2 * tp / (2 * tp + fp + fn) if nk > 0 and (2 * tp + fp + fn) > 0 else np.nan)  # F1；该类不存在时缺失
    both = not np.isnan(rec).any()  # 两类是否都存在
    return {"accuracy": float(correct.sum() / n) if n else np.nan, "recall_BL": rec[0], "recall_MA": rec[1],
            "BA": float(np.mean(rec)) if both else np.nan, "macro_F1": float(np.mean(f1)) if both else np.nan}  # 返回


def subject_metrics(y, score, accepted, position, params):
    """一名被试在一个结构、一个任务上的全部指标。score 中被拒绝的为缺失。"""
    y = np.asarray(y)  # 标签
    acc = np.asarray(accepted).astype(bool)  # 是否被接受
    pred = np.where(acc, (np.nan_to_num(score, nan=-1.0) > 0).astype(int), -1)  # 预测；被拒绝的记 −1
    out = {"all_trial_" + k: v for k, v in _core(y, pred, acc).items()}  # 全体试验口径
    out["n_nominal"] = int(len(y))  # 名义试验数
    for k, name in ((0, "BL"), (1, "MA")):  # 两类的计数与覆盖率
        nk = int((y == k).sum())  # 名义数
        out[f"n_nominal_{name}"] = nk  # 记录
        out[f"n_accepted_{name}"] = int((acc & (y == k)).sum())  # 被接受数
        out[f"coverage_{name}"] = out[f"n_accepted_{name}"] / nk if nk > 0 else np.nan  # 覆盖率；该类不存在时缺失
    frac = params["quality"]["retained_test_metrics_minimum_per_class_fraction"]  # 保留样本指标的门槛
    cov = [out["coverage_BL"], out["coverage_MA"]]  # 两类覆盖率
    ok = (not np.isnan(cov).any()) and min(cov) >= frac  # 两类都存在且保留比例都达标才可评
    out["retained_evaluable"] = bool(ok)  # 是否可评
    if ok:  # 可评时才算保留样本指标
        r = _core(y[acc], pred[acc], np.ones(int(acc.sum()), dtype=bool))  # 只在保留试验上算
        out.update({"retained_" + k: v for k, v in r.items()})  # 加入
        out["retained_AUC"] = float(roc_auc_score(y[acc], np.asarray(score)[acc])) if len(np.unique(y[acc])) == 2 else np.nan  # 两类齐全才算
    for p in (1, 2):  # 按对内第 1、第 2 位置分层
        m = np.asarray(position) == p  # 该位置的试验
        for k, name in ((0, "BL"), (1, "MA")):  # 该位置两类的名义数、接受数、覆盖率
            nk = int((y[m] == k).sum())  # 名义数
            ak = int((acc[m] & (y[m] == k)).sum())  # 接受数
            out[f"position{p}_n_nominal_{name}"] = nk  # 记录
            out[f"position{p}_n_accepted_{name}"] = ak  # 记录
            out[f"position{p}_coverage_{name}"] = ak / nk if nk > 0 else np.nan  # 覆盖率；该类不存在时缺失
        out[f"position{p}_evaluable"] = bool((y[m] == 0).any() and (y[m] == 1).any())  # 两类都存在才可评
        out[f"all_trial_BA_position{p}"] = _core(y[m], pred[m], acc[m])["BA"] if m.any() else np.nan  # 不可评时为缺失
    return out  # 返回


def bootstrap_ci(values, reps, seed, level=0.95):
    """对被试重抽样的百分位区间。返回均值的下限和上限。"""
    v = np.asarray(values, dtype=np.float64)  # 每名被试一个值
    rng = np.random.default_rng(seed)  # 固定种子
    idx = rng.integers(0, len(v), size=(reps, len(v)))  # 每次有放回地抽同样多的被试
    means = v[idx].mean(axis=1)  # 每次重抽样的均值
    a = (1 - level) / 2  # 单侧尾部
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))  # 百分位区间


def summarize(values, params):
    """一组被试级指标的汇总：均值、样本标准差（除以 n−1）、中位数、四分位距、重抽样区间。缺失值的被试不参与，并记录人数。"""
    v = np.asarray(values, dtype=np.float64)  # 每名被试一个值
    n_missing = int(np.isnan(v).sum())  # 缺失的被试数
    v = v[~np.isnan(v)]  # 只用有值的被试
    if len(v) == 0:  # 全部缺失
        return {"n_subjects": 0, "n_missing": n_missing}  # 只报告人数
    st = params["statistics"]  # 统计设置
    lo, hi = bootstrap_ci(v, st["bootstrap_repetitions"], st["bootstrap_seed"])  # 95% 区间
    q1, q3 = np.quantile(v, [0.25, 0.75])  # 四分位数
    return {"n_subjects": int(len(v)), "n_missing": n_missing, "mean": float(v.mean()),
            "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "median": float(np.median(v)),
            "IQR": float(q3 - q1), "ci95_low": lo, "ci95_high": hi}  # 返回汇总


def paired_test(a, b, params):
    """同一批被试的配对比较 a − b：差值的重抽样区间和双侧符号秩检验。a、b 须按同样的被试顺序排列。"""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)  # 每名被试的差值
    st = params["statistics"]  # 统计设置
    lo, hi = bootstrap_ci(d, st["bootstrap_repetitions"], st["bootstrap_seed"])  # 差值均值的区间
    n_zero = int((d == 0).sum())  # 差值为零的被试数
    if n_zero == len(d):  # 全部为零
        p = 1.0  # 按冻结规则记 p=1
    else:  # 否则做符号秩检验
        w = st["Wilcoxon"]  # 冻结的检验设置
        p = float(stats.wilcoxon(d, zero_method=w["zero_method"], alternative=w["alternative"], method=w["method"]).pvalue)  # p 值
    return {"mean_difference": float(d.mean()), "ci95_low": lo, "ci95_high": hi, "n_zero_differences": n_zero, "p_value": p}  # 返回


def holm(p_values, alpha=0.05):
    """Holm 校正。返回调整后的 p 值和是否拒绝。"""
    p = np.asarray(p_values, dtype=np.float64)  # 原始 p 值
    order = np.argsort(p)  # 从小到大的顺序
    adj = np.empty_like(p)  # 调整后的 p 值
    running = 0.0  # 保证调整后单调不减
    for rank, i in enumerate(order):  # 依次处理
        running = max(running, (len(p) - rank) * p[i])  # 乘以剩余个数
        adj[i] = min(1.0, running)  # 上限为 1
    return adj.tolist(), (adj <= alpha).tolist()  # 返回


def confirmatory_family(subject_rows, params, expected_subjects):
    """冻结的确认性检验族：T1、T2 各两项（C 对 A、C 对 B），共 4 项，统一做 Holm 校正。
    只有 4 项都能算、且每项的被试集合都等于 expected_subjects 时，才给出正式的校正结论；
    否则只保存已能算的原始检验，状态标为“不完整，待合并”，不在缩小的家族上做校正。"""
    st = params["statistics"]  # 统计设置
    ref_a, ref_b, ref_c = st["confirmatory_references"]  # 三个参照结构
    family = [(t, name, other) for t in ("T1", "T2") for name, other in (("C_vs_A", ref_a), ("C_vs_B", ref_b))]  # 固定的 4 项
    expected = sorted(int(s) for s in expected_subjects)  # 应有的被试

    def per_subject(task, cid):  # 某任务某结构的 {被试: 全体试验平衡准确率}
        return {int(m["subject"]): m["all_trial_BA"] for m in subject_rows if m["task"] == task and m["config_id"] == cid}  # 字典

    tests, complete = [], True  # 检验结果、家族是否完整
    for task, name, other in family:  # 逐项
        c, o = per_subject(task, ref_c), per_subject(task, other)  # 两个结构的被试级成绩
        item = {"task": task, "comparison": name}  # 身份
        if not c or not o:  # 有一方没运行
            item["status"] = "missing"  # 缺失
            complete = False  # 家族不完整
        elif sorted(c) != sorted(o):  # 两方的被试不一致
            raise RuntimeError(f"{task} {name}：两个结构的被试集合不一致，不能配对")  # 停止，不悄悄取交集
        else:  # 可以配对
            subs = sorted(c)  # 按被试编号排序
            item.update(paired_test([c[s] for s in subs], [o[s] for s in subs], params))  # 配对比较
            item["subjects"] = subs  # 记录参与的被试
            item["status"] = "computed"  # 已计算
            if subs != expected:  # 被试集合不是应有的全部
                complete = False  # 不能作为正式结论
        tests.append(item)  # 加入
    if complete:  # 4 项齐全、被试完整
        adj, rej = holm([t["p_value"] for t in tests])  # 在固定的 4 项上校正
        for t, a, r in zip(tests, adj, rej):  # 写回
            t.update({"p_holm_family_of_4": a, "reject_at_0.05": r})  # 调整后的 p 值与结论
    return {"family_status": "complete_family_of_4" if complete else "incomplete_raw_only_pending_merge",
            "family_definition": "T1/T2 × (C_vs_A, C_vs_B), Holm over 4", "expected_subjects": expected, "tests": tests}  # 返回
