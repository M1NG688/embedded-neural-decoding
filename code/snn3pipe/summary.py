"""SNN-03 汇总：BA、95% CI、平均运算量，以及与传统/深度参照的比值。"""  # 模块说明
import json  # 读参照
import math  # 数学
import os  # 路径
import numpy as np  # 数组
from scipy import stats as SS  # t 分布
from mlpipe import evaluate as EV, params as P  # BA 与参数
from dlpipe import config as DCF  # 第二阶段参数
from snn2pipe import ops as O2  # 深度参照计数
from . import config as C3  # 臂
from . import ops as OP  # SNN3 计数
from . import ops_trad as OT  # 传统计数

KEYS = ("mult", "add", "cmp", "special", "mem")  # 五类
TRAD = {"A": "A-E1-LDA", "B": "B-N1-LDA", "C": "C-E1-N3-DEC-LDA"}  # 传统路线


def subject_ba(rows):  # 被试级 BA
    out = {}  # 结果
    for r in rows:  # 逐试次
        out.setdefault(int(r["subject"]), []).append(r)  # 分组
    vals = {}  # BA
    for s, lst in out.items():  # 逐被试
        y = np.array([int(r["label"]) for r in lst])  # 标签
        acc = np.array([int(r["accepted"]) == 1 for r in lst])  # 接受
        score = np.array([float(r["score"]) if r["accepted"] in (1, "1") else np.nan for r in lst])  # 分数
        vals[s] = float(EV.all_trial_ba(y, score, acc))  # 全体试次 BA
    return vals  # 返回


def mean_ci(vals):  # 均值与 95% CI
    x = np.array([vals[k] for k in sorted(vals)], dtype=float)  # 被试级
    n = len(x)  # 人数
    mean = float(x.mean()) if n else float("nan")  # 均值
    if n < 2:  # 不足
        return mean, [float("nan"), float("nan")], n  # 返回
    se = float(x.std(ddof=1) / math.sqrt(n))  # 标准误
    h = float(SS.t.ppf(0.975, n - 1)) * se  # 半宽
    return mean, [mean - h, mean + h], n  # 返回


def _ref_mult(task, outer, group, ref_dir):  # 深度参照每试次乘法
    if not ref_dir:  # 没有参照目录
        return None  # 无
    p = os.path.join(ref_dir, "folds", f"{task}_s{outer:02d}", "S2A-I_model.json")  # 模型记录
    if not os.path.isfile(p):  # 缺
        return None  # 无
    m = json.load(open(p, encoding="utf-8"))  # 读取
    return float(O2.reference_ops(group, m["inherit"], DCF.load_dl_params(), P.load_params())["mult"])  # 计数


def _ratio(rows, task, group, ref_dir):  # 逐折比值
    vals, trad = [], []  # 深度、传统
    folds = {}  # 分折
    for r in rows:  # 逐试次
        if int(r["accepted"]) == 1:  # 接受
            folds.setdefault(int(r["outer_fold"]), []).append(float(r["ops_mult"]))  # 乘法
    route = TRAD[group]  # 传统路线
    tmult = float(OT.route_ops(route, P.load_params())["mult"])  # 传统乘法
    for f, mults in sorted(folds.items()):  # 逐折
        arm = float(np.mean(mults))  # 本折平均
        r = _ref_mult(task, f, group, ref_dir)  # 深度参照
        if r:  # 有
            vals.append(arm / r)  # 深度比值
        trad.append(arm / tmult)  # 传统比值
    return (float(np.mean(vals)) if vals else None), (float(np.mean(trad)) if trad else None)  # 返回


def summarize(folds, ref_dir=None):  # 汇总
    """folds: {(task, arm): rows}；ref_dir 为 SNN2 正式结果目录（可无）。"""  # 函数说明
    out = {"arms": {}, "definition": "被试级全体试次 BA；被拒绝按判错计；95% CI 为被试间 t 区间；比值为同折 SDK 乘法均值 / 参照乘法"}  # 结果
    for arm in C3.ARM_ORDER:  # 逐臂
        item = {}  # 该臂
        group = C3.GROUP[arm]  # 组
        for task in ("T1", "T2"):  # 两个任务
            rows = folds.get((task, arm), [])  # 记录
            if not rows:  # 缺
                continue  # 跳过
            sba = subject_ba(rows)  # 被试
            mean, ci, n = mean_ci(sba)  # 汇总
            acc = [r for r in rows if int(r["accepted"]) == 1]  # 接受
            ops = {k: float(np.mean([float(r["ops_" + k]) for r in acc])) if acc else None for k in KEYS}  # 运算
            rates = [float(r["test_rate"]) for r in rows if r.get("test_rate") not in (None, "")]  # 测试发放率
            rd, rt = _ratio(rows, task, group, ref_dir)  # 比值
            item[task] = {"BA_mean": mean, "BA_ci95": ci, "n_subjects": n, "ops_mean": ops,
                          "test_rate_mean": float(np.mean(rates)) if rates else None,
                          "ratio_deep": rd, "ratio_trad": rt, "reference": C3.REFERENCE[group]}  # 任务项
        if item:  # 有结果
            out["arms"][arm] = item  # 加入
    return out  # 返回