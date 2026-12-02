"""准确率补充统计：只用已有逐试次结果，复用 mlpipe.metrics。"""
import argparse  # 参数
import csv  # 表格
import json  # JSON
import math  # 数学
import os  # 路径
import sys  # 导入项目代码
from pathlib import Path  # 路径
import numpy as np  # 数值
import openpyxl  # 工作簿
from scipy import stats as SS  # 秩相关
ROOT = Path(__file__).resolve().parent.parent  # 项目根
sys.path.insert(0, str(ROOT / "code"))  # 导入路径
from mlpipe import metrics as M, params as P  # 指标与参数

DEPLOYED = ["A-E1-LDA", "R1-A", "B-N1-LDA", "R2-B", "C-E1-N3-DEC-LDA", "R1-C-DEC",
            "S3-A", "S3-B", "S3-C-DEC"]  # 九条主路线
NEURON = ["S3-A-PLIF", "S3-B-PLIF"]  # 离线神经元对照
DEFAULT_ROUTES = DEPLOYED + NEURON  # 默认连同对照一起算
GROUPS = {"A": ("A-E1-LDA", "R1-A", "S3-A"), "B": ("B-N1-LDA", "R2-B", "S3-B"),
          "C": ("C-E1-N3-DEC-LDA", "R1-C-DEC", "S3-C-DEC")}  # 每组传统、深度、SNN
WB = ROOT / "交接输出/2026-11-04_HW01_节点与内存新版/outputs/hw01-node-memory/六路线板上实测结果_节点与内存完善版_20261104.xlsx"  # 时延


def read_trials(task, route):  # 读一条路线一个任务
    if route in ("A-E1-LDA", "B-N1-LDA", "C-E1-N3-DEC-LDA"):  # 传统
        p = ROOT / "results" / "ABC_正式_20261014_01" / "trials" / f"{task}_{route}.csv"  # 单文件
        files = [p]  # 一个
    else:  # 深度/SNN
        base = ROOT / "results" / ("DL_正式_R1R2_20261016_01" if route.startswith("R") else "SNN3_formal_20261104")
        files = sorted((base / "folds").glob(f"{task}_s*/{route}_trials.csv"))  # 逐折
    rows = []  # 结果
    for f in files:  # 逐文件
        with open(f, encoding="utf-8-sig") as fh:  # 表
            for r in csv.DictReader(fh):  # 逐试次
                if r["task"] != task:  # 只取任务
                    continue
                rows.append({"subject": int(r["subject"]), "label": int(r["label"]), "accepted": int(r["accepted"]),
                             "score": float(r["score"]) if r["score"] not in ("", None) else float("nan"),
                             "position": int(r.get("position_in_pair") or 1)})  # 统一字段
    if not rows:  # 没有
        raise RuntimeError(f"{task}/{route} 没有逐试次结果")
    return rows  # 返回


def subject_table(task, route, params):  # 逐被试指标
    rows = read_trials(task, route)  # 全部
    by = {}  # 分组
    for r in rows:  # 逐试次
        by.setdefault(r["subject"], []).append(r)  # 加入
    out = {}  # 结果
    for s in sorted(by):  # 逐被试
        rr = by[s]  # 本组
        y = np.array([r["label"] for r in rr])  # 标签
        score = np.array([r["score"] for r in rr])  # 分数
        acc = np.array([r["accepted"] for r in rr])  # 接受
        pos = np.array([r["position"] for r in rr])  # 对内位置
        out[s] = M.subject_metrics(y, score, acc, pos, params)  # 指标
    if sorted(out) != list(range(1, 30)):  # 必须 29 人
        raise RuntimeError(f"{task}/{route} 被试集合不是 1–29：{sorted(out)}")
    return out  # 返回


def mean_ci(vals, params):  # 均值与 bootstrap CI
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], dtype=float)  # 有效
    st = params["statistics"]  # 设置
    lo, hi = M.bootstrap_ci(v, st["bootstrap_repetitions"], st["bootstrap_seed"])  # 区间
    return float(v.mean()), lo, hi, int(len(v))  # 返回


def rank_biserial(a, b):  # 配对秩二列相关
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)  # 差值
    d = d[d != 0]  # 去掉零
    if len(d) == 0:  # 全零
        return 0.0  # 零
    r = SS.rankdata(np.abs(d))  # 绝对秩
    plus, minus = float(r[d > 0].sum()), float(r[d < 0].sum())  # 正负秩和
    return (plus - minus) / (plus + minus)  # 返回


def write_csv(path, header, rows):  # 写 CSV
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # 文件
        w = csv.writer(f)  # 写
        w.writerow(header)  # 表头
        w.writerows(rows)  # 内容


def load_summary():  # 主表 BA 均值
    out = {}  # 结果
    for run in ("ABC_正式_20261014_01", "DL_正式_R1R2_20261016_01"):  # 两个来源
        p = ROOT / "results" / run / "summary.csv"  # 文件
        with open(p, encoding="utf-8-sig") as f:  # 表
            for r in csv.DictReader(f):  # 逐行
                if r["metric"] == "all_trial_BA":  # 只看 BA
                    out[(r["task"], r["config_id"])] = float(r["mean"])  # 记录
    p = ROOT / "results/SNN3_formal_20261104/summary.json"  # SNN 主表
    if p.is_file():  # 正式训练完成
        d = json.load(open(p, encoding="utf-8"))  # 读取
        for arm, tasks in d["arms"].items():  # 逐臂
            for task, v in tasks.items():  # 逐任务
                out[(task, arm)] = float(v["BA_mean"])  # 记录
    return out  # 返回


def load_delays(paths=None):  # 从 CSV 或旧工作簿读全程时延
    if paths:  # 新版修正时延
        out = {}  # (task, route) -> 秒
        for p in paths:  # 逐文件
            with open(p, encoding="utf-8-sig") as f:  # 表
                for r in csv.DictReader(f):  # 逐行
                    out[(r["task"], r["route"])] = float(r["t_seconds"])  # 记录
        return out  # 返回
    wb = openpyxl.load_workbook(WB, read_only=True, data_only=True)  # 打开
    out = {}  # (task, route) -> 秒
    for sheet, task in (("跨被试", "T1"), ("被试内", "T2")):  # 两任务
        for row in wb[sheet].iter_rows(min_row=3, values_only=True):  # 数据行
            if not row[0] or not row[1] or row[6] is None:  # 空行
                continue
            g = str(row[0]).strip()[0]  # 组号
            idx = 0 if "传统" in str(row[1]) else 1  # 传统/深度
            out[(task, GROUPS[g][idx])] = float(row[6])  # 秒
    return out  # 返回


def itr_value(p, t):  # 单被试 ITR
    if p is None or np.isnan(p) or t is None:  # 缺失
        return None  # 空
    if p <= 0.5:  # 不高于机会
        return 0.0  # 零
    if p >= 1.0:  # 全对
        b = 1.0  # 1 bit
    else:  # 一般
        b = 1.0 + p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)  # Wolpaw
    return b * 60.0 / t  # bit/min


def main():  # 主程序
    ap = argparse.ArgumentParser()  # 参数
    ap.add_argument("--out", default=str(ROOT / "交接输出/2026-11-04_准确率补充统计_小助理任务书/输出"))  # 输出
    ap.add_argument("--routes", default=",".join(DEFAULT_ROUTES))  # 路线（含 PLIF 对照）
    ap.add_argument("--latency-csv", action="append", nargs="+", default=None,
                    help="修正后时延 CSV；可多次给出或一次给多个")  # 时延
    a = ap.parse_args()  # 解析
    routes = [x.strip() for x in a.routes.split(",") if x.strip()]  # 列表
    lat_paths = [p for group in (a.latency_csv or []) for p in group]  # 展平
    outdir = Path(a.out)  # 输出
    outdir.mkdir(parents=True, exist_ok=True)  # 建目录
    params = P.load_params()  # 冻结参数
    summary = load_summary()  # 主表
    delays = load_delays(lat_paths)  # 时延
    data = {}  # (task,route) -> 逐被试
    for task in ("T1", "T2"):  # 两任务
        for route in routes:  # 路线
            data[(task, route)] = subject_table(task, route, params)  # 计算
    main_routes = [r for r in routes if not r.endswith("-PLIF")]  # 主表不含离线 PLIF
    # 一致性核对
    checks, maxerr = [], 0.0  # 明细、最大误差
    for (task, route), tab in data.items():  # 逐项
        if (task, route) not in summary:  # SNN 无主表
            continue
        mean = float(np.mean([v["all_trial_BA"] for v in tab.values()]))  # 重算
        err = abs(mean - summary[(task, route)])  # 误差
        maxerr = max(maxerr, err)  # 最大
        checks.append({"task": task, "route": route, "recomputed_mean": mean, "summary_mean": summary[(task, route)],
                       "abs_error": err})  # 记录
    passed = maxerr <= 1e-9  # 通过
    with open(outdir / "一致性核对.json", "w", encoding="utf-8") as f:  # 写出
        json.dump({"pass": passed, "max_abs_error": maxerr, "expected_subjects": 29, "checks": checks}, f,
                  ensure_ascii=False, indent=1)  # 保存
    if not passed:  # 不一致
        raise SystemExit(f"一致性核对失败：最大绝对误差 {maxerr}")  # 停止
    # 配对检验
    pairs = []  # 对比
    for task in ("T1", "T2"):  # 逐任务
        for g, (trad, deep, snn) in GROUPS.items():  # 逐组
            for x, y in ((trad, deep), (trad, snn), (deep, snn)):  # 三对
                if x in routes and y in routes:  # 都在
                    pairs.append((task, g, x, y))  # 记录
    test_rows, tests = [], []  # 输出、待 Holm
    for task, g, x, y in pairs:  # 逐项
        ba_x = {s: v["all_trial_BA"] for s, v in data[(task, x)].items()}  # BA
        ba_y = {s: v["all_trial_BA"] for s, v in data[(task, y)].items()}  # BA
        subs = sorted(ba_x)  # 被试
        p = M.paired_test([ba_x[s] for s in subs], [ba_y[s] for s in subs], params)  # 配对
        d = np.array([ba_x[s] - ba_y[s] for s in subs])  # 差
        test_rows.append({"指标": "BA", "任务": task, "组": g, "前者": x, "后者": y,
                          "前者均值": np.mean([ba_x[s] for s in subs]), "后者均值": np.mean([ba_y[s] for s in subs]),
                          "配对差均值": p["mean_difference"], "CI下限": p["ci95_low"], "CI上限": p["ci95_high"],
                          "配对差中位数": float(np.median(d)), "p_raw": p["p_value"], "p_holm": None,
                          "秩二列r": rank_biserial([ba_x[s] for s in subs], [ba_y[s] for s in subs]),
                          "前者高": int((d > 0).sum()), "相等": int((d == 0).sum()), "前者低": int((d < 0).sum()),
                          "族大小": None})  # BA 行
        tests.append((task, "BA", len(test_rows) - 1))  # 待校正
    # ITR 配对
    itr_sub = {}  # (task,route) -> 逐被试
    for task in ("T1", "T2"):  # 逐任务
        for route in main_routes:  # 路线
            t = delays.get((task, route))  # 时延
            itr_sub[(task, route)] = {s: itr_value(v["all_trial_BA"], t) for s, v in data[(task, route)].items()}  # 计算
    for task, g, x, y in pairs:  # 逐项
        ix, iy = itr_sub[(task, x)], itr_sub[(task, y)]  # ITR
        if any(v is None for v in ix.values()) or any(v is None for v in iy.values()):  # 缺时延
            continue
        subs = sorted(ix)  # 被试
        p = M.paired_test([ix[s] for s in subs], [iy[s] for s in subs], params)  # 配对
        d = np.array([ix[s] - iy[s] for s in subs])  # 差
        test_rows.append({"指标": "ITR", "任务": task, "组": g, "前者": x, "后者": y,
                          "前者均值": np.mean([ix[s] for s in subs]), "后者均值": np.mean([iy[s] for s in subs]),
                          "配对差均值": p["mean_difference"], "CI下限": p["ci95_low"], "CI上限": p["ci95_high"],
                          "配对差中位数": float(np.median(d)), "p_raw": p["p_value"], "p_holm": None,
                          "秩二列r": rank_biserial([ix[s] for s in subs], [iy[s] for s in subs]),
                          "前者高": int((d > 0).sum()), "相等": int((d == 0).sum()), "前者低": int((d < 0).sum()),
                          "族大小": None})  # ITR 行
        tests.append((task, "ITR", len(test_rows) - 1))  # 待校正
    # 神经元对照（PLIF 不上板，单独成族，不并入 9 项主族）
    neuron_rows = []  # 对照输出
    plif = {"S3-A": "S3-A-PLIF", "S3-B": "S3-B-PLIF"}  # 两个对照
    for task in ("T1", "T2"):  # 逐任务
        for arm, other in plif.items():  # 逐对照
            if arm not in routes or other not in routes:  # 没给
                continue
            x = {s: v["all_trial_BA"] for s, v in data[(task, arm)].items()}  # 参考
            y = {s: v["all_trial_BA"] for s, v in data[(task, other)].items()}  # PLIF
            subs = sorted(x)  # 被试
            p = M.paired_test([x[s] for s in subs], [y[s] for s in subs], params)  # 配对
            d = np.array([x[s] - y[s] for s in subs])  # 差
            neuron_rows.append({"指标": "BA", "任务": task, "组": arm[3], "前者": arm, "后者": other,
                                "前者均值": np.mean([x[s] for s in subs]), "后者均值": np.mean([y[s] for s in subs]),
                                "配对差均值": p["mean_difference"], "CI下限": p["ci95_low"], "CI上限": p["ci95_high"],
                                "配对差中位数": float(np.median(d)), "p_raw": p["p_value"], "p_holm": None,
                                "秩二列r": rank_biserial([x[s] for s in subs], [y[s] for s in subs]),
                                "前者高": int((d > 0).sum()), "相等": int((d == 0).sum()), "前者低": int((d < 0).sum()),
                                "族大小": 2})  # 行
        ids = [i for i, r in enumerate(neuron_rows) if r["任务"] == task]  # 本任务 2 项
        if ids:  # 有
            adj, _ = M.holm([neuron_rows[i]["p_raw"] for i in ids])  # Holm 2
            for i, q in zip(ids, adj):  # 写回
                neuron_rows[i]["p_holm"] = q  # 校正
    for task, metric in sorted(set((t, m) for t, m, _ in tests)):  # 逐族
        ids = [i for t, m, i in tests if t == task and m == metric]  # 成员
        adj, rej = M.holm([test_rows[i]["p_raw"] for i in ids])  # Holm
        for i, q in zip(ids, adj):  # 写回
            test_rows[i]["p_holm"] = q  # 校正
            test_rows[i]["族大小"] = len(ids)  # 族大小
    cols = ["指标", "任务", "组", "前者", "后者", "前者均值", "后者均值", "配对差均值", "CI下限", "CI上限",
            "配对差中位数", "p_raw", "p_holm", "秩二列r", "前者高", "相等", "前者低", "族大小"]  # 列
    write_csv(outdir / "配对检验.csv", cols, [[r[c] for c in cols] for r in test_rows])  # 写出
    itr_only = [r for r in test_rows if r["指标"] == "ITR"]  # 只 ITR
    write_csv(outdir / "配对检验_ITR.csv", cols, [[r[c] for c in cols] for r in itr_only])  # ITR 专表
    if neuron_rows:  # 有对照
        write_csv(outdir / "神经元对照.csv", cols, [[r[c] for c in cols] for r in neuron_rows])  # 单独表
    # 敏感度、特异度
    sens_rows, conf_rows, dist_rows, long_rows, itr_rows = [], [], [], [], []  # 各表
    for task in ("T1", "T2"):  # 逐任务
        for route in main_routes:  # 路线
            tab = data[(task, route)]  # 被试
            subs = sorted(tab)  # 被试
            ma = [tab[s]["all_trial_recall_MA"] for s in subs]  # 敏感度
            bl = [tab[s]["all_trial_recall_BL"] for s in subs]  # 特异度
            bias = [m - b for m, b in zip(ma, bl)]  # 偏向
            mm, ml, mh, n = mean_ci(ma, params)  # 敏感度
            bm, bl2, bh, _ = mean_ci(bl, params)  # 特异度
            dm, dl, dh, _ = mean_ci(bias, params)  # 偏向
            sens_rows.append([task, route, n, mm, ml, mh, bm, bl2, bh, dm, dl, dh])  # 行
            ba = [tab[s]["all_trial_BA"] for s in subs]  # BA
            q1, q3 = np.quantile(ba, [0.25, 0.75])  # 四分位
            dist_rows.append([task, route, len(ba), float(np.median(ba)), q1, q3, min(ba), max(ba),
                              int(sum(x >= 0.70 for x in ba)), int(sum(x <= 0.50 for x in ba))])  # 分布
            # 混淆矩阵
            cnt = {"MA_MA": 0, "MA_BL": 0, "BL_BL": 0, "BL_MA": 0, "undet": 0, "undet_MA": 0, "undet_BL": 0}  # 计数
            for s in subs:  # 逐被试
                for r in read_trials(task, route):  # 重读原始行（与指标同源）
                    if r["subject"] != s:  # 只本人
                        continue
                    if not r["accepted"]:  # 未判定
                        cnt["undet"] += 1  # 总
                        cnt["undet_MA" if r["label"] == 1 else "undet_BL"] += 1  # 分类
                    elif r["label"] == 1 and r["score"] > 0:  # 真 MA 判 MA
                        cnt["MA_MA"] += 1  # 加
                    elif r["label"] == 1:  # 真 MA 判 BL
                        cnt["MA_BL"] += 1  # 加
                    elif r["score"] > 0:  # 真 BL 判 MA
                        cnt["BL_MA"] += 1  # 加
                    else:  # 真 BL 判 BL
                        cnt["BL_BL"] += 1  # 加
            conf_rows.append([task, route, len(read_trials(task, route)), cnt["MA_MA"], cnt["MA_BL"], cnt["BL_BL"], cnt["BL_MA"],
                              cnt["undet"], cnt["undet_MA"], cnt["undet_BL"]])  # 行
            for s in subs:  # 长表
                t = delays.get((task, route))  # 时延
                iv = itr_value(tab[s]["all_trial_BA"], t)  # ITR
                long_rows.append([route, task, s, tab[s]["all_trial_BA"], tab[s]["all_trial_recall_MA"],
                                  tab[s]["all_trial_recall_BL"], "" if iv is None else iv])  # 行
            if delays.get((task, route)) is not None:  # ITR 汇总
                vals = [itr_sub[(task, route)][s] for s in subs]  # 每被试
                im, il, ih, _ = mean_ci(vals, params)  # 均值 CI
                itr_rows.append([task, route, delays[(task, route)], len(vals), im, il, ih, float(np.median(vals))])  # 行
            else:  # SNN 等无时延
                itr_rows.append([task, route, "", len(subs), "", "", "", ""])  # 留空
    write_csv(outdir / "敏感度特异度.csv",
              ["任务", "路线", "n", "敏感度均值", "敏感度CI下限", "敏感度CI上限", "特异度均值", "特异度CI下限", "特异度CI上限",
               "偏向均值", "偏向CI下限", "偏向CI上限"], sens_rows)  # 敏感度
    write_csv(outdir / "混淆矩阵.csv",
              ["任务", "路线", "名义数", "真MA判MA", "真MA判BL", "真BL判BL", "真BL判MA", "未判定", "未判定_MA", "未判定_BL"], conf_rows)  # 混淆
    write_csv(outdir / "逐被试分布.csv",
              ["任务", "路线", "n", "中位数", "Q1", "Q3", "最小值", "最大值", "BA>=70%人数", "BA<=50%人数"], dist_rows)  # 分布
    write_csv(outdir / "逐被试长表.csv", ["路线", "任务", "被试", "BA", "敏感度", "特异度", "ITR"], long_rows)  # 长表
    write_csv(outdir / "ITR.csv", ["任务", "路线", "时延_s", "n", "ITR均值", "ITR_CI下限", "ITR_CI上限", "ITR中位数"], itr_rows)  # ITR
    print(f"完成：{len(routes)} 条路线，输出 {outdir}", flush=True)  # 提示


if __name__ == "__main__":  # 入口
    main()  # 运行