"""SNN-02 外层折与拟合单元的语义核验（6号 第一轮审核 R3）。提交前、续跑复用、汇总读取统一走这里；不符即抛出 RuntimeError。
外层折：应有文件集合（8 张逐试次表、6 份模型记录与权重）；逐试次身份/标签/接受/拒绝原因与数据池和协议一致；概率、分数、预测合法且一致；
五类计数在接受处为非负整数、拒绝处为空；C-DEC 为同折 A、B 概率的等权平均且计数相加；模型记录的身份、继承、候选、按内层成绩重算的选择、
C-FEAT 的继承设置与轮数、最终拟合的种子/训练数/批序列与协议一致；权重严格载入按协议重建的网络，模型哈希与记录一致。
拟合单元：复用前核对内层序号、候选、种子、训练数、批序列、检查点集合与成绩合法性。"""
import csv  # 读表
import hashlib  # 文件哈希
import json  # 读记录
import math  # 有限
import os  # 路径
import numpy as np  # 数组
import torch  # 权重
from mlpipe import evaluate as EV  # 接受条件、拒绝原因
from mlpipe.featuretable import take_rows  # 表
from dlpipe.evaluate import outer_rows, inner_splits, model_sha  # 划分与模型哈希
from dlpipe.train import batch_bounds  # 批序列
from . import config as C2  # 臂
from . import evaluate as E2  # 选择、轮数取整
from . import ops as OP  # 计数类别
from . import train as TR  # 建网

ROWF = ["subject", "original_session", "trial_ordinal", "label", "n_valid_eeg", "n_valid_nirs"]  # 身份、标签与有效通道数


def expected_files():
    return sorted([f"{a}_trials.csv" for a in C2.ARM_ORDER] + [f"{a}_model.json" for a in C2.TRAINED] + [f"{a}_weights.pt" for a in C2.TRAINED])  # 20 个


def canon(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True)  # 规范化


def fix_single(arm):
    return arm in ("S2B-I", "S2C-FEAT-I")  # fNIRSNet 的 BN：单样本尾批规则


def checkpoints(budget):
    ck, emax = int(budget["checkpoint_every"]), int(budget["max_epochs"])  # 预算
    return list(range(ck, emax + 1, ck))  # 检查点


def check_inner_entry(entry, ii, cand, seed, n_train, arm, budget):
    """复用（或刚完成）的内层拟合单元：身份与训练量与当前划分一致，检查点集合完整，成绩合法。"""
    want = [b - a for a, b in batch_bounds(n_train, 32, fix_single(arm))]  # 批序列
    if not (entry.get("inner") == ii and entry.get("candidate") == cand["index"] and entry.get("seed") == seed and entry.get("n_train") == n_train
            and entry.get("batch_sizes") == want):
        raise RuntimeError(f"{arm} 内层 {ii} 候选 {cand['index']} 的拟合单元身份或训练量与当前划分不符")  # 停止
    check_fit_record(arm, f"内层 {ii} 候选 {cand['index']}", dict(entry, epochs=int(budget["max_epochs"])), int(budget["max_epochs"]))  # 整数与裁剪统计
    sc = {int(k): v for k, v in entry.get("scores", {}).items()}  # 成绩
    if sorted(sc) != checkpoints(budget):
        raise RuntimeError(f"{arm} 内层 {ii} 候选 {cand['index']} 的检查点集合不完整")  # 停止
    for v in sc.values():
        if not (isinstance(v.get("BA"), float) and 0.0 <= v["BA"] <= 1.0 and isinstance(v.get("mult"), float) and math.isfinite(v["mult"]) and v["mult"] > 0):
            raise RuntimeError(f"{arm} 内层 {ii} 候选 {cand['index']} 的检查点成绩非法")  # 停止


def finite(x, lo=-math.inf, hi=math.inf):
    """严格类型的有限实数，且在 [lo, hi] 内（布尔值不算数值）。"""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and lo <= x <= hi  # 返回


def check_selection_summary(name, arm, rec, info, cands, budget):
    """选择摘要：B_star、chosen_inner_BA ∈ [0,1]，chosen_inner_mult 为正的有限值，shortlist 每项为（合法候选序号, 合法检查点, [0,1] 的 BA, 正的乘法）；
    然后与独立重算的完整摘要逐项比较（包括 shortlist 的全部成员与顺序，缺漏、多出都不行）。NaN/Inf 不能绕过比较。"""
    if not isinstance(rec, dict) or sorted(rec) != sorted(info):
        raise RuntimeError(f"{name} {arm} 的选择摘要字段缺失或多出")  # 停止
    if not (finite(rec["B_star"], 0, 1) and finite(rec["chosen_inner_BA"], 0, 1) and finite(rec["chosen_inner_mult"]) and rec["chosen_inner_mult"] > 0):
        raise RuntimeError(f"{name} {arm} 的选择摘要数值非有限或超出范围")  # 停止
    idx, eps = {c["index"] for c in cands}, set(checkpoints(budget))  # 合法候选、合法检查点
    sl = rec["shortlist"]  # 入围
    if not (isinstance(sl, list) and sl and all(isinstance(x, list) and len(x) == 4 and x[0] in idx and x[1] in eps and finite(x[2], 0, 1) and finite(x[3]) and x[3] > 0
                                                for x in sl)):
        raise RuntimeError(f"{name} {arm} 的入围清单格式或数值非法")  # 停止
    want = json.loads(json.dumps(info))  # 重算结果（元组转列表，与记录同一表示）
    if canon(rec) != canon(want):
        raise RuntimeError(f"{name} {arm} 的选择摘要与独立重算不符（B*、选中成绩、入围清单）")  # 停止


def check_fit_record(name, arm, ff, epochs):
    """拟合记录：整数字段严格为整数；梯度裁剪步数 = 轮数 × 每轮批数，裁剪步数 ≤ 总步数，裁剪前最大范数为非负有限值。"""
    for k in ("seed", "epochs", "n_train"):
        if not (isinstance(ff.get(k), int) and not isinstance(ff.get(k), bool)):
            raise RuntimeError(f"{name} {arm} 拟合记录的 {k} 不是整数")  # 停止
    gc = ff.get("grad_clip", {})  # 裁剪统计
    steps = epochs * len(ff.get("batch_sizes", []))  # 应有总步数
    if not (gc.get("steps") == steps and isinstance(gc.get("clipped_steps"), int) and 0 <= gc["clipped_steps"] <= steps
            and finite(gc.get("max_grad_norm_before_clip"), 0) and gc.get("max_norm") == 1.0):
        raise RuntimeError(f"{name} {arm} 拟合记录的梯度裁剪统计与批数不符或非法")  # 停止


def read_rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))  # 读取


def verify_fold(d, task, outer, pool, params, dlp, budget, inherit, identity_sha=None):
    """核对一个外层折目录（见模块说明）。identity_sha 不为 None 时还核对完成清单。"""
    name = f"{task}_s{int(outer):02d}"  # 名称
    have = sorted(set(os.listdir(d)) - {"MANIFEST.json"})  # 实有
    if have != expected_files():
        raise RuntimeError(f"{name} 文件集合不符：缺 {sorted(set(expected_files()) - set(have))}，多 {sorted(set(have) - set(expected_files()))}")  # 停止
    if identity_sha is not None:
        m = json.load(open(os.path.join(d, "MANIFEST.json"), encoding="utf-8"))  # 清单
        if m.get("fold") != name or m.get("run_identity_sha256") != identity_sha or sorted(m.get("files", {})) != expected_files():
            raise RuntimeError(f"{name} 完成清单的折名、运行身份或文件列表不符")  # 停止
        for f, h in m["files"].items():
            with open(os.path.join(d, f), "rb") as fh:
                if hashlib.sha256(fh.read()).hexdigest() != h:
                    raise RuntimeError(f"{name} 文件哈希不符：{f}")  # 停止
    dev_rows, test_rows = outer_rows(pool, task, outer, params)  # 协议规定的行
    ttab, dtab = take_rows(pool.t, test_rows), take_rows(pool.t, dev_rows)  # 测试表、开发表
    ident = [tuple(int(ttab[k][i]) for k in ROWF) for i in range(len(test_rows))]  # 应有身份
    probs, rows_by = {}, {}  # 概率、逐试次
    for arm in C2.ARM_ORDER:
        rr = read_rows(os.path.join(d, f"{arm}_trials.csv"))  # 逐试次
        try:
            got = [tuple(int(x[k]) for k in ROWF) for x in rr]  # 实有身份
        except (KeyError, ValueError):
            raise RuntimeError(f"{name} {arm} 的逐试次表缺字段或身份字段非法")  # 停止
        if got != ident:
            raise RuntimeError(f"{name} {arm} 的逐试次身份、标签或有效通道数与数据池不符（缺行、多行、错序或被改）")  # 停止
        if any(x["task"] != task or x["arm"] != arm or int(x["outer_fold"]) != int(outer) for x in rr):
            raise RuntimeError(f"{name} {arm} 的任务、臂或外层折不符")  # 停止
        need = C2.NEED[arm]  # 接受条件
        if [x["reject_reason"] for x in rr] != [str(r) for r in EV.reject_reasons(ttab, need, params)]:
            raise RuntimeError(f"{name} {arm} 的拒绝原因与协议不符")  # 停止
        acc = EV.accept_mask(ttab, need, params)  # 协议接受
        ps = []  # 概率
        for x, a in zip(rr, acc):
            if int(x["accepted"]) != int(a):
                raise RuntimeError(f"{name} {arm} 的接受标记与协议不符")  # 停止
            if a:
                try:
                    p, s_, pr = float(x["p_MA"]), float(x["score"]), int(x["prediction"])  # 概率、分数、预测
                    ops = [int(x["ops_" + k]) for k in OP.KEYS]  # 计数
                except ValueError:
                    raise RuntimeError(f"{name} {arm} 有接受试次的概率、预测或计数不是数值")  # 停止
                if not (math.isfinite(p) and 0.0 <= p <= 1.0 and abs(s_ - (p - 0.5)) <= 1e-12 and pr == int(s_ > 0) and all(v >= 0 for v in ops)):
                    raise RuntimeError(f"{name} {arm} 有接受试次的概率、分数、预测或计数非法")  # 停止
                ps.append(p)  # 记录
            else:
                if any(x[k] != "" for k in ["score", "p_MA", "prediction"] + ["ops_" + k for k in OP.KEYS]):
                    raise RuntimeError(f"{name} {arm} 有拒绝试次带分数或计数")  # 停止
                ps.append(None)  # 记录
        probs[arm], rows_by[arm] = ps, rr  # 保存
    for arm, (a, b) in C2.DEC.items():  # C-DEC：等权平均与计数相加
        for x, p, pa, pb, ra, rb in zip(rows_by[arm], probs[arm], probs[a], probs[b], rows_by[a], rows_by[b]):
            if p is None:
                continue  # 拒绝
            if pa is None or pb is None or float(x["p_MA_A"]) != pa or float(x["p_MA_B"]) != pb or p != 0.5 * (pa + pb):
                raise RuntimeError(f"{name} {arm} 与同折 {a}、{b} 的概率不一致")  # 停止
            comb = OP.dec_combine()  # 组合
            if any(int(x["ops_" + k]) != int(ra["ops_" + k]) + int(rb["ops_" + k]) + comb[k] - (2 if k == "cmp" else 0) for k in OP.KEYS):
                raise RuntimeError(f"{name} {arm} 的计数不等于两路之和 + 组合")  # 停止
    models = {}  # 模型记录
    for arm in C2.TRAINED:
        mrec = json.load(open(os.path.join(d, f"{arm}_model.json"), encoding="utf-8"))  # 记录
        if mrec.get("task") != task or mrec.get("arm") != arm or int(mrec.get("outer_fold", -1)) != int(outer) or int(mrec.get("n_test", -1)) != len(test_rows):
            raise RuntimeError(f"{name} {arm} 的模型记录身份不符")  # 停止
        if canon(mrec.get("inherit")) != canon(inherit) or canon(mrec.get("budget")) != canon(budget):
            raise RuntimeError(f"{name} {arm} 的继承来源或预算与本次运行不符")  # 停止
        ch, ep = mrec["chosen_candidate"], int(mrec["chosen_epochs"])  # 选择
        if arm in ("S2C-FEAT-I", "S2C-FEAT-II"):  # 只继承同折 A、B 的设置
            a, b = ("S2A-I", "S2B-I") if arm == "S2C-FEAT-I" else ("S2A-II", "S2B-II")  # 来源
            want = C2.feat_setting(arm, models[a]["chosen_candidate"], models[b]["chosen_candidate"])  # 应有设置
            we = E2.round_up(max(int(models[a]["chosen_epochs"]), int(models[b]["chosen_epochs"])), int(budget["checkpoint_every"]))  # 应有轮数
            if canon(ch) != canon(want) or ep != we or mrec.get("inner") != []:
                raise RuntimeError(f"{name} {arm} 的继承设置、轮数或内层记录不符")  # 停止
        else:  # 按内层成绩重算选择
            cands = C2.candidates(arm)  # 候选
            splits = inner_splits(pool, task, outer, None, params)  # 内层划分
            if len(mrec["inner"]) != len(cands) * len(splits):
                raise RuntimeError(f"{name} {arm} 的内层拟合数不符")  # 停止
            table = {c["index"]: {} for c in cands}  # 成绩表
            seen = set()  # 已见
            for e in mrec["inner"]:
                ii, ci = e.get("inner"), e.get("candidate")  # 身份
                if (ii, ci) in seen or ci not in table or ii not in [s[0] for s in splits]:
                    raise RuntimeError(f"{name} {arm} 的内层记录重复或身份非法")  # 停止
                seen.add((ii, ci))  # 记录
                tr = [s for s in splits if s[0] == ii][0][1]  # 内层训练行
                n_tr = int(EV.accept_mask(take_rows(pool.t, tr), C2.NEED[arm], params).sum())  # 应有训练数
                check_inner_entry(e, ii, cands[ci], C2.fit_seed(arm, task, outer, ci, ii), n_tr, arm, budget)  # 单元核验
                for k, v in e["scores"].items():
                    table[ci].setdefault(int(k), []).append(v)  # 累积
            c2, e2, info = E2.select(cands, table, len(splits))  # 独立重算选择
            check_selection_summary(name, arm, mrec.get("selection"), info, cands, budget)  # 摘要先查合法性，再与重算逐项比较
            if canon(c2) != canon(ch) or e2 != ep:
                raise RuntimeError(f"{name} {arm} 的选择与按内层成绩重算的结果不符")  # 停止
        n_dev = int(EV.accept_mask(dtab, C2.NEED[arm], params).sum())  # 最终训练数
        ff = mrec["final_fit"]  # 最终拟合
        check_fit_record(name, arm, ff, ep)  # 整数类型与裁剪统计范围
        if not (ff.get("seed") == C2.fit_seed(arm, task, outer, ch["index"], 0) and ff.get("epochs") == ep and ff.get("n_train") == n_dev
                and ff.get("batch_sizes") == [b - a for a, b in batch_bounds(n_dev, 32, fix_single(arm))]):
            raise RuntimeError(f"{name} {arm} 的最终拟合种子、轮数、训练数或批序列不符")  # 停止
        if any(x["model_sha"] != mrec["model_sha256"][:16] or int(x["chosen_candidate"]) != int(ch["index"]) or int(x["chosen_epochs"]) != ep
               or int(x["final_seed"]) != ff["seed"] for x in rows_by[arm]):
            raise RuntimeError(f"{name} {arm} 的逐试次记录与模型记录不对应")  # 停止
        sd = torch.load(os.path.join(d, f"{arm}_weights.pt"), weights_only=True)  # 权重
        model = TR.build(arm, ch, inherit, dlp); model.load_state_dict(sd, strict=True)  # 按协议重建并严格载入
        if model_sha(model) != mrec["model_sha256"]:
            raise RuntimeError(f"{name} {arm} 的权重与模型记录的哈希不符")  # 停止
        models[arm] = mrec  # 保存
    return models  # 返回
