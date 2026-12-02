"""SNN-02 一个臂在一个外层折上的完整流程（补充方案 v0.3.1 第 4.3、5 节）：内层"候选 × 检查点"评估 → 最高内层 BA 的 1 个百分点内入围、
取纯乘法次数最小者 → 全部开发数据重训到选定轮数 → 测试只运行一次 → 逐试次记录与五类计数。C-FEAT 只继承同折 A、B 的设置、固定轮数、不做内层选择；
C-DEC 不训练，取同折 A、B 最终模型两路心算概率的平均。划分沿用第二阶段（dlpipe.evaluate.outer_rows / inner_splits）。"""
import hashlib  # 身份
import json  # 序列化
import math  # 向上取整
import time  # 计时
import numpy as np  # 数组
from mlpipe import evaluate as EV  # 接受条件、全体试次 BA、拒绝原因
from mlpipe.featuretable import take_rows  # 表
from dlpipe.evaluate import outer_rows, inner_splits, model_sha  # 与第二阶段相同的划分与模型哈希
from snnpipe import units as UN  # 按单次拟合的持久化提交与复用
from snnpipe import runtime as RT  # 暂停安全点
from . import SNN2_CODE_VERSION, PLAN_SHA256  # 版本
from . import config as C2  # 臂定义
from . import control as CT  # 带重试的暂停确认
from . import inputs as IN  # 输入
from . import train as TR  # 训练
from . import ops as OP  # 计数
from . import verify as VF  # 拟合单元核验

BA_TOL = 0.01  # 入围容差（1 个百分点）
EPS = 1e-9  # 数值容差


def ba_units(vtab, score, acc, how):
    """全体试次 BA（被拒绝的按判错计）；T1 内层先对每名验证被试算再平均，其余整体算。"""
    keys = sorted(set(int(s) for s in vtab["subject"])) if how == "subject" else [None]  # 平均方式
    bas = []  # 结果
    for k in keys:
        m = np.ones(len(score), dtype=bool) if k is None else (vtab["subject"] == k)  # 行
        bas.append(EV.all_trial_ba(vtab["label"][m], score[m], acc[m]))  # 全体试次口径
    return float(np.mean(bas))  # 返回


def make_eval_fn(pool, arm, setting, inherit, dlp, params, rows, data, how):
    """检查点评估：在验证行的被接受试次上推理，返回 {"BA", "mult"}（mult 为被接受试次的平均纯乘法次数，选择的运算代理）。"""
    vtab = take_rows(pool.t, rows)  # 验证表
    acc = EV.accept_mask(vtab, C2.NEED[arm], params)  # 被接受
    ia = np.flatnonzero(acc)  # 行号
    sub = data.subset(ia)  # 只推理被接受的试次

    def fn(model):
        score = np.full(len(rows), np.nan)  # 被拒绝的没有分数
        mult = float("nan")  # 没有被接受的试次时无法计算
        if len(ia):
            p, layers = TR.infer(model, arm, sub)  # 推理
            score[ia] = p - 0.5  # 分数
            mult = float(np.mean(OP.arm_ops(arm, setting, inherit, dlp, params, layers)["mult"]))  # 平均纯乘法
        return {"BA": ba_units(vtab, score, acc, how), "mult": mult}  # 返回
    return fn  # 返回


def select(cands, table, n_groups):
    """table[候选序号][轮数] = [每个内层组的 {"BA","mult"}]。B* = 最高内层平均 BA；入围 BA ≥ B* − 0.01 − 1e−9；取平均纯乘法最小（相对容差 1e−9）；
    再依次取 λ 更大、轮数更少、候选序号更小。乘法次数非有限的组合拒绝选择（报告无法计算）。"""
    items = []  # (候选, 轮数, 平均 BA, 平均乘法)
    for c in cands:
        for ep, lst in sorted(table[c["index"]].items()):
            if len(lst) != n_groups:
                raise RuntimeError(f"候选 {c['index']} 第 {ep} 轮的内层成绩不完整")  # 不静默跳过
            items.append((c, int(ep), float(np.mean([v["BA"] for v in lst])), float(np.mean([v["mult"] for v in lst]))))  # 内层组等权
    if not all(math.isfinite(it[2]) and math.isfinite(it[3]) for it in items):
        raise RuntimeError("内层 BA 或运算代理非有限，无法选择")  # 停止
    best = max(it[2] for it in items)  # B*
    short = [it for it in items if it[2] >= best - BA_TOL - EPS]  # 入围
    mmin = min(it[3] for it in short)  # 最小乘法
    tied = [it for it in short if abs(it[3] - mmin) <= EPS * max(1.0, abs(mmin))]  # 相等
    tied.sort(key=lambda it: (-it[0]["lambda"], it[1], it[0]["index"]))  # λ 大、轮数少、序号小
    c, ep, ba, m = tied[0]  # 选中
    return c, ep, {"B_star": best, "shortlist": [(it[0]["index"], it[1], it[2], it[3]) for it in short], "chosen_inner_BA": ba, "chosen_inner_mult": m}  # 返回


def round_up(e, ck):
    return int(math.ceil(e / ck) * ck)  # 向上取到最近的检查点


def run_fold(pool, arm, task, outer, dlp, params, budget, inherit, chosen_ab=None, unit_dir=None, run_identity=None):
    """返回（逐试次记录, 模型记录, 测试概率, 测试接受掩码, 权重）。chosen_ab：C-FEAT 需要 ((A 选中候选, A 轮数), (B 选中候选, B 轮数))。"""
    ck, emax = int(budget["checkpoint_every"]), int(budget["max_epochs"])  # 预算
    dev_rows, test_rows = outer_rows(pool, task, outer, params)  # 外层
    t0 = time.perf_counter(); inner_log, info = [], None  # 记录
    if arm in ("S2C-FEAT-I", "S2C-FEAT-II"):  # 只继承设置，轮数 E_C = max(e_A, e_B) 向上取到检查点，不做内层选择、不早停
        (ca, ea), (cb, eb) = chosen_ab  # 同折 A、B 的选择
        chosen, epochs = C2.feat_setting(arm, ca, cb), round_up(max(ea, eb), ck)  # 设置与轮数
    else:
        cands = C2.candidates(arm)  # 候选
        splits = inner_splits(pool, task, outer, None, params)  # 内层划分（与第二阶段相同）
        table = {c["index"]: {} for c in cands}  # 成绩表
        for ii, tr_rows, va_rows, how in splits:  # 逐内层组
            d = IN.prepare(pool, arm, tr_rows, [va_rows], params)  # 标准化只用内层训练部分（与候选无关，组内共用）
            for c in cands:
                seed = C2.fit_seed(arm, task, outer, c["index"], ii)  # 种子
                ukey = f"inner_g{ii}_c{c['index']}"  # 拟合单元
                ident = {"run": run_identity, "arm": arm, "task": task, "outer": int(outer), "inner": int(ii), "candidate": c, "seed": seed,
                         "max_epochs": emax, "checkpoint_every": ck, "inherit": inherit}  # 身份
                got = UN.load(unit_dir, ukey, ident) if unit_dir else None  # 已提交
                if got is None:
                    CT.wait_if_paused("worker")  # 安全点
                    efn = make_eval_fn(pool, arm, c, inherit, dlp, params, va_rows, d["evals"][0], how)  # 评估
                    _, rec, sc = TR.fit(arm, c, inherit, dlp, d["train"], d["ytr"], seed, emax, efn, ck)  # 训练与检查点评估
                    entry = {"inner": ii, "candidate": c["index"], "seed": seed, "scores": {int(k): v for k, v in sc.items()}, "n_train": rec["n_train"],
                             "batch_sizes": rec["batch_sizes"], "seconds": rec["seconds"], "paused_seconds": rec["paused_seconds"], "grad_clip": rec["grad_clip"]}  # 明细
                    if unit_dir:
                        UN.save(unit_dir, ukey, ident, {"entry": entry}); got = UN.load(unit_dir, ukey, ident)  # 提交并读回
                entry = got[0]["entry"] if got is not None else entry  # 复用与不复用走同一份数据
                VF.check_inner_entry(entry, ii, c, seed, d["n_train"], arm, budget)  # 按当前划分与候选独立核验（复用不能绕过）
                for ep, v in entry["scores"].items():
                    table[c["index"]].setdefault(int(ep), []).append(v)  # 累积
                inner_log.append(entry)  # 明细
        chosen, epochs, info = select(cands, table, len(splits))  # 选择
    t1 = time.perf_counter()  # 内层结束
    d = IN.prepare(pool, arm, dev_rows, [test_rows], params)  # 最终训练（标准化用全部开发数据中该臂被接受的试次）
    seed = C2.fit_seed(arm, task, outer, chosen["index"], 0)  # 最终种子
    fident = {"run": run_identity, "arm": arm, "task": task, "outer": int(outer), "final": True, "candidate": chosen, "seed": seed, "epochs": int(epochs), "inherit": inherit}  # 身份
    got = UN.load(unit_dir, "final", fident) if unit_dir else None  # 已提交
    if got is None:
        CT.wait_if_paused("worker")  # 安全点
        model, rec, _ = TR.fit(arm, chosen, inherit, dlp, d["train"], d["ytr"], seed, epochs)  # 重训到选定轮数
        if unit_dir:
            UN.save(unit_dir, "final", fident, {"rec": rec}, model.state_dict()); got = UN.load(unit_dir, "final", fident)  # 提交并读回
    if got is not None:
        rec = got[0]["rec"]; model = TR.build(arm, chosen, inherit, dlp); model.load_state_dict(got[1], strict=True)  # 严格载入
    if not (rec.get("seed") == seed and rec.get("epochs") == int(epochs) and rec.get("n_train") == d["n_train"]):
        raise RuntimeError(f"{arm} 最终拟合单元的种子、轮数或训练数与当前划分不符")  # 复用不能绕过
    t2 = time.perf_counter()  # 最终训练结束
    ttab = take_rows(pool.t, test_rows)  # 测试表
    acc = EV.accept_mask(ttab, C2.NEED[arm], params)  # 测试接受
    ia = np.flatnonzero(acc)  # 被接受
    p = np.full(len(test_rows), 0.5)  # 被拒绝的占位（不参与分数）
    ops = None  # 逐试次计数
    if len(ia):
        p_acc, layers = TR.infer(model, arm, d["evals"][0].subset(ia))  # 测试只运行一次
        p[ia] = p_acc  # 填入
        ops = OP.arm_ops(arm, chosen, inherit, dlp, params, layers)  # 五类计数
        rates = [{"layer": i, "steps_x_neurons": int(L["shape"][0] * L["shape"][1]), "mean_rate": float(np.mean(L["counts"]) / (L["shape"][0] * L["shape"][1]))}
                 for i, L in enumerate(layers)]  # 测试侧发放率（描述）
    t3 = time.perf_counter()  # 推理结束
    sha = model_sha(model)  # 模型身份
    cfg_sha = hashlib.sha256(json.dumps({"arm": arm, "cand": chosen, "epochs": epochs, "inherit": inherit, "dl_params": dlp["_sha256"],
                                         "plan": PLAN_SHA256, "code": SNN2_CODE_VERSION}, sort_keys=True).encode()).hexdigest()  # 配置身份
    rows = trial_rows(ttab, task, arm, outer, acc, p, params, {"chosen_candidate": chosen["index"], "chosen_epochs": epochs, "final_seed": seed,
                                                                "config_sha": cfg_sha[:16], "model_sha": sha[:16]}, ia, ops)  # 逐试次
    mrec = {"task": task, "arm": arm, "outer_fold": int(outer), "device": "cpu", "chosen_candidate": chosen, "chosen_epochs": int(epochs),
            "selection": info, "inherit": inherit, "inner": inner_log, "standardization": d["std"], "train_counts": d["counts"], "final_fit": rec,
            "n_parameters": int(sum(v.numel() for v in model.parameters())), "model_sha256": sha, "config_sha256": cfg_sha,
            "test_ops_mean": None if ops is None else {k: float(np.mean(v)) for k, v in ops.items()}, "test_rates": rates if len(ia) else None,
            "n_accepted_test": int(len(ia)), "n_test": int(len(test_rows)), "budget": dict(budget),
            "seconds_inner_selection": t1 - t0, "seconds_final_fit": t2 - t1, "seconds_predict": t3 - t2}  # 模型记录
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}  # 权重
    return rows, mrec, p, acc, weights  # 返回


def trial_rows(ttab, task, arm, outer, acc, p, params, extra, ia=None, ops=None, p_parts=None):
    """逐试次记录：score = 心算概率 − 0.5（被拒绝的留空），prediction = score > 0；被接受的试次附五类计数。"""
    reasons = EV.reject_reasons(ttab, C2.NEED[arm], params)  # 拒绝原因
    pos = {} if ia is None else {int(i): k for k, i in enumerate(ia)}  # 行 → 计数下标
    rows = []  # 结果
    for i in range(len(ttab["label"])):
        a = bool(acc[i])  # 是否接受
        r = {"task": task, "arm": arm, "outer_fold": int(outer), "subject": int(ttab["subject"][i]), "original_session": int(ttab["original_session"][i]),
             "trial_ordinal": int(ttab["trial_ordinal"][i]), "label": int(ttab["label"][i]), "accepted": int(a),
             "prediction": int(p[i] - 0.5 > 0) if a else "", "score": float(p[i] - 0.5) if a else "", "p_MA": float(p[i]) if a else "",
             "reject_reason": reasons[i], "n_valid_eeg": int(ttab["n_valid_eeg"][i]), "n_valid_nirs": int(ttab["n_valid_nirs"][i])}  # 基本字段
        if p_parts is not None:
            r.update({"p_MA_A": float(p_parts[0][i]) if a else "", "p_MA_B": float(p_parts[1][i]) if a else ""})  # C-DEC 两路
        k = pos.get(i)  # 计数下标
        for key in OP.KEYS:
            r["ops_" + key] = int(np.asarray(ops[key])[k] if np.ndim(ops[key]) else ops[key]) if (ops is not None and k is not None) else ""  # 五类计数
        r.update(extra)  # 身份
        rows.append(r)  # 加入
    return rows  # 返回


def dec_fold(pool, arm, task, outer, params, pA, pB, rowsA, rowsB):
    """C-DEC：p_C = (p_A + p_B)/2，按 C 的接受条件出结果；计数 = 两路之和 + 组合运算（取自两路的逐试次记录；C 接受的试次两路都已接受）。"""
    _, test_rows = outer_rows(pool, task, outer, params)  # 测试行
    ttab = take_rows(pool.t, test_rows)  # 测试表
    acc = EV.accept_mask(ttab, "both", params)  # C 的接受条件
    p = 0.5 * (pA + pB)  # 平均概率（不拟合权重）
    ia = np.flatnonzero(acc)  # 被接受
    for i in ia:
        if rowsA[i]["accepted"] != 1 or rowsB[i]["accepted"] != 1:
            raise RuntimeError("C 接受的试次在 A 或 B 中未被接受，接受条件不一致")  # 停止
    ops = None if not len(ia) else {k: np.array([rowsA[i]["ops_" + k] + rowsB[i]["ops_" + k] for i in ia], dtype=np.int64) + OP.dec_combine()[k] - (2 if k == "cmp" else 0)
                                    for k in OP.KEYS}  # 两路之和 + 组合；两路各自的判决不执行
    return trial_rows(ttab, task, arm, outer, acc, p, params, {"chosen_candidate": "", "chosen_epochs": "", "final_seed": ""}, ia, ops, (pA, pB))  # 返回
