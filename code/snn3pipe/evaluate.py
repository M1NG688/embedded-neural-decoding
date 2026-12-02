"""SNN-03 一个臂在一个外层折上的训练、内层选择与测试。"""  # 模块说明
import hashlib  # 身份
import json  # 序列化
import math  # 向上取整
import time  # 计时
import numpy as np  # 数组
from mlpipe import evaluate as EV  # 接受条件与 BA
from mlpipe.featuretable import take_rows  # 表
from dlpipe.evaluate import outer_rows, inner_splits, model_sha  # 划分
from snnpipe import units as UN  # 拟合单元
from . import config as C3  # 臂
from . import inputs as IN  # 输入
from . import ops as OP  # 计数
from . import train as TR  # 训练

BA_TOL = 0.01  # 1 个百分点
EPS = 1e-9  # 数值容差


def ba_units(vtab, score, acc, how):  # 被试级 BA
    keys = sorted(set(int(s) for s in vtab["subject"])) if how == "subject" else [None]  # 验证单位
    vals = []  # 结果
    for k in keys:  # 逐单位
        m = np.ones(len(score), dtype=bool) if k is None else (vtab["subject"] == k)  # 行
        vals.append(EV.all_trial_ba(vtab["label"][m], score[m], acc[m]))  # 全体试次 BA
    return float(np.mean(vals))  # 平均


def select(cands, table, n_groups):  # 候选选择
    items = []  # (候选, 轮数, BA, 乘法)
    for c in cands:  # 逐候选
        for ep, lst in sorted(table[c["index"]].items()):  # 逐检查点
            if len(lst) != n_groups:  # 不完整
                raise RuntimeError(f"候选 {c['index']} 第 {ep} 轮不完整")  # 停止
            items.append((c, int(ep), float(np.mean([v["BA"] for v in lst])), float(np.mean([v["mult"] for v in lst]))))  # 记录
    best = max(it[2] for it in items)  # 最高 BA
    short = [it for it in items if it[2] >= best - BA_TOL - EPS]  # 1pp 内
    mmin = min(it[3] for it in short)  # 最少乘法
    tied = [it for it in short if abs(it[3] - mmin) <= EPS * max(1.0, abs(mmin))]  # 并列
    tied.sort(key=lambda it: (it[1], it[0]["index"]))  # 轮数少、序号小
    c, ep, ba, mult = tied[0]  # 选中
    return c, ep, {"B_star": best, "chosen_inner_BA": ba, "chosen_inner_mult": mult}  # 返回


def make_eval_fn(pool, arm, setting, params, rows, data, how):  # 检查点评估
    vtab = take_rows(pool.t, rows)  # 验证表
    acc = EV.accept_mask(vtab, C3.NEED[arm], params)  # 接受
    ia = np.flatnonzero(acc)  # 行
    sub = data.subset(ia)  # 子集

    def fn(model):  # 评估函数
        score = np.full(len(rows), np.nan)  # 分数
        mult = float("nan")  # 乘法
        if len(ia):  # 有接受
            p, layers = TR.infer(model, sub)  # 推理
            score[ia] = p - 0.5  # 分数
            mult = float(np.mean(OP.arm_ops3(arm, setting, params, layers)["mult"]))  # 乘法
        return {"BA": ba_units(vtab, score, acc, how), "mult": mult}  # 返回
    return fn  # 返回


def trial_rows(ttab, task, arm, outer, acc, p, params, extra, ia=None, ops=None):  # 逐试次
    reasons = EV.reject_reasons(ttab, C3.NEED[arm], params)  # 拒绝原因
    pos = {} if ia is None else {int(i): k for k, i in enumerate(ia)}  # 行到计数
    rows = []  # 结果
    for i in range(len(ttab["label"])):  # 逐试次
        a = bool(acc[i])  # 接受
        r = {"task": task, "arm": arm, "outer_fold": int(outer), "subject": int(ttab["subject"][i]),  # 身份
             "original_session": int(ttab["original_session"][i]), "trial_ordinal": int(ttab["trial_ordinal"][i]),  # 段与序号
             "label": int(ttab["label"][i]), "accepted": int(a),  # 标签与接受
             "prediction": int(p[i] - 0.5 > 0) if a else "", "score": float(p[i] - 0.5) if a else "",  # 判决与分数
             "p_MA": float(p[i]) if a else "", "reject_reason": reasons[i],  # 概率与原因
             "n_valid_eeg": int(ttab["n_valid_eeg"][i]), "n_valid_nirs": int(ttab["n_valid_nirs"][i])}  # 有效通道
        k = pos.get(i)  # 计数下标
        for key in OP.KEYS:  # 五类
            r["ops_" + key] = int(np.asarray(ops[key])[k] if np.ndim(ops[key]) else ops[key]) if (ops is not None and k is not None) else ""  # 计数
        r.update(extra)  # 身份字段
        rows.append(r)  # 加入
    return rows  # 返回


def _unit(unit_dir, key, ident):  # 读拟合单元
    if unit_dir is None:  # 不缓存
        return None  # 空
    return UN.load(unit_dir, key, ident)  # 读取


def _save(unit_dir, key, ident, record, state=None):  # 写拟合单元
    if unit_dir is not None:  # 需要缓存
        UN.save(unit_dir, key, ident, record, state)  # 提交


def run_fold(pool, arm, task, outer, params, budget, unit_dir=None):  # 一个训练臂
    """内层选择 → 全部开发数据重训 → 测试一次。"""  # 函数说明
    ck, emax = int(budget["checkpoint_every"]), int(budget["max_epochs"])  # 预算
    dev_rows, test_rows = outer_rows(pool, task, outer, params)  # 外层
    splits = inner_splits(pool, task, outer, None, params)  # 内层
    cands = C3.candidates(arm)  # 候选
    table = {c["index"]: {} for c in cands}  # 成绩表
    inner = []  # 明细
    for ii, tr_rows, va_rows, how in splits:  # 逐内层组
        d = IN.prepare(pool, arm, tr_rows, [va_rows], params)  # 输入
        for c in cands:  # 逐候选
            seed = C3.fit_seed(arm, task, outer, c["index"], ii)  # 种子
            key = f"inner_g{ii}_c{c['index']}"  # 单元
            ident = {"arm": arm, "task": task, "outer": int(outer), "inner": int(ii), "candidate": c, "seed": seed, "epochs": emax, "ck": ck}  # 身份
            got = _unit(unit_dir, key, ident)  # 复用
            if got is None:  # 未算
                efn = make_eval_fn(pool, arm, c, params, va_rows, d["evals"][0], how)  # 评估
                _, rec, scores = TR.fit(arm, c, d["train"], d["ytr"], seed, emax, efn, ck)  # 训练
                entry = {"candidate": c["index"], "seed": seed, "n_train": rec["n_train"], "scores": {int(k): v for k, v in scores.items()},
                         "seconds": rec["seconds"], "warm_seconds": rec["warm_seconds"], "calib_alpha": rec["calib_alpha"], "calib_rate": rec["calib_rate"]}  # 记录
                _save(unit_dir, key, ident, {"entry": entry})  # 提交
            else:  # 复用
                entry = got[0]["entry"]  # 取记录
            inner.append(entry)  # 明细
            for ep, v in entry["scores"].items():  # 累积
                table[c["index"]].setdefault(int(ep), []).append(v)  # 加入
    chosen, epochs, info = select(cands, table, len(splits))  # 选择
    d = IN.prepare(pool, arm, dev_rows, [test_rows], params)  # 最终输入
    seed = C3.fit_seed(arm, task, outer, chosen["index"], 0)  # 最终种子
    ident = {"arm": arm, "task": task, "outer": int(outer), "final": True, "candidate": chosen, "seed": seed, "epochs": int(epochs)}  # 身份
    got = _unit(unit_dir, "final", ident)  # 复用
    if got is None:  # 未算
        model, rec, _ = TR.fit(arm, chosen, d["train"], d["ytr"], seed, epochs)  # 重训
        _save(unit_dir, "final", ident, {"rec": rec}, model.state_dict())  # 提交
    else:  # 复用
        rec = got[0]["rec"]  # 记录
        model = TR.build(arm, chosen)  # 建网
        model.load_state_dict(got[1], strict=True)  # 载入
    ttab = take_rows(pool.t, test_rows)  # 测试表
    acc = EV.accept_mask(ttab, C3.NEED[arm], params)  # 接受
    ia = np.flatnonzero(acc)  # 接受行
    p = np.full(len(test_rows), 0.5)  # 占位
    ops = None  # 计数
    rate = 0.0  # 发放率
    if len(ia):  # 有接受
        p_acc, layers = TR.infer(model, d["evals"][0].subset(ia))  # 推理
        p[ia] = p_acc  # 填入
        ops = OP.arm_ops3(arm, chosen, params, layers)  # 计数
        rate = float(model.layer_rates()[0])  # 层发放率
    rows = trial_rows(ttab, task, arm, outer, acc, p, params,
                      {"chosen_candidate": chosen["index"], "chosen_epochs": int(epochs), "final_seed": seed,
                       "model_sha": model_sha(model)[:16], "test_rate": rate}, ia, ops)  # 逐试次
    mrec = {"task": task, "arm": arm, "outer_fold": int(outer), "chosen_candidate": chosen, "chosen_epochs": int(epochs),
            "selection": info, "inner": inner, "standardization": d["std"], "train_counts": d["counts"], "final_fit": rec,
            "n_parameters": int(sum(v.numel() for v in model.parameters())), "model_sha256": model_sha(model),
            "test_ops_mean": None if ops is None else {k: float(np.mean(v)) for k, v in ops.items()},
            "test_rate": rate, "n_accepted_test": int(len(ia)), "n_test": int(len(test_rows))}  # 记录
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}  # 权重
    return rows, mrec, p, acc, weights  # 返回


def run_plif(pool, task, outer, base_mrec, params, budget, unit_dir=None):  # PLIF 最终重训
    """用主臂选定的候选与轮数，同种子、mode='plif' 只做最终重训。"""  # 函数说明
    arm = "S3-A-PLIF" if base_mrec["arm"] == "S3-A" else "S3-B-PLIF"  # PLIF 臂
    setting = dict(base_mrec["chosen_candidate"], warm=0)  # 不预热
    epochs = int(base_mrec["chosen_epochs"])  # 同轮数
    seed = int(base_mrec["final_fit"]["seed"])  # 同种子
    dev_rows, test_rows = outer_rows(pool, task, outer, params)  # 外层
    d = IN.prepare(pool, arm, dev_rows, [test_rows], params)  # 输入
    ident = {"arm": arm, "task": task, "outer": int(outer), "final": True, "candidate": setting, "seed": seed, "epochs": epochs}  # 身份
    got = _unit(unit_dir, "final", ident)  # 复用
    if got is None:  # 未算
        model, rec, _ = TR.fit(arm, setting, d["train"], d["ytr"], seed, epochs)  # 重训
        _save(unit_dir, "final", ident, {"rec": rec}, model.state_dict())  # 提交
    else:  # 复用
        rec = got[0]["rec"]  # 记录
        model = TR.build(arm, setting)  # 建网
        model.load_state_dict(got[1], strict=True)  # 载入
    ttab = take_rows(pool.t, test_rows)  # 测试表
    acc = EV.accept_mask(ttab, C3.NEED[arm], params)  # 接受
    ia = np.flatnonzero(acc)  # 接受行
    p = np.full(len(test_rows), 0.5)  # 占位
    ops = None  # 计数
    rate = 0.0  # 发放率
    if len(ia):  # 有接受
        p_acc, layers = TR.infer(model, d["evals"][0].subset(ia))  # 推理
        p[ia] = p_acc  # 填入
        ops = OP.arm_ops3(arm, setting, params, layers)  # 计数
        rate = float(model.layer_rates()[0])  # 层发放率
    rows = trial_rows(ttab, task, arm, outer, acc, p, params,
                      {"source_arm": base_mrec["arm"], "chosen_candidate": setting["index"], "chosen_epochs": epochs,
                       "final_seed": seed, "model_sha": model_sha(model)[:16], "test_rate": rate}, ia, ops)  # 逐试次
    mrec = {"task": task, "arm": arm, "outer_fold": int(outer), "source_arm": base_mrec["arm"],
            "chosen_candidate": setting, "chosen_epochs": epochs, "final_fit": rec, "standardization": d["std"],
            "train_counts": d["counts"], "n_parameters": int(sum(v.numel() for v in model.parameters())),
            "model_sha256": model_sha(model), "test_ops_mean": None if ops is None else {k: float(np.mean(v)) for k, v in ops.items()},
            "test_rate": rate, "n_accepted_test": int(len(ia)), "n_test": int(len(test_rows))}  # 记录
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}  # 权重
    return rows, mrec, p, acc, weights  # 返回


def dec_fold(pool, arm, task, outer, params, pA, pB, rowsA, rowsB):  # C-DEC
    """p=(pA+pB)/2；C 接受条件；计数两路相加。"""  # 函数说明
    _, test_rows = outer_rows(pool, task, outer, params)  # 测试行
    ttab = take_rows(pool.t, test_rows)  # 表
    acc = EV.accept_mask(ttab, C3.NEED[arm], params)  # 接受
    p = 0.5 * (pA + pB)  # 平均
    ia = np.flatnonzero(acc)  # 接受
    ops = None if not len(ia) else {k: np.array([rowsA[i]["ops_" + k] + rowsB[i]["ops_" + k] for i in ia], dtype=np.int64)
                                     + OP.dec_combine()[k] - (2 if k == "cmp" else 0) for k in OP.KEYS}  # 两路之和
    return trial_rows(ttab, task, arm, outer, acc, p, params, {"chosen_candidate": "", "chosen_epochs": "", "final_seed": ""}, ia, ops)  # 返回