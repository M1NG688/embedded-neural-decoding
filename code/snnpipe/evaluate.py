"""S 路线一个结构在一个外层折上的完整流程（SNN-01 v1.2 第 4、5 节）：内层“候选 × 检查点”评估 → 准确率优先、其次运算代理成本的选择 →
全部开发数据重训到选定轮数 → 测试只运行一次 → 逐试次记录。划分沿用第二阶段（dlpipe.evaluate.outer_rows / inner_splits）。"""
import hashlib  # 身份哈希
import json  # 序列化
import time  # 计时
import numpy as np  # 数组
import torch  # 张量
from mlpipe import evaluate as EV  # 接受条件、全体试次 BA、拒绝原因
from mlpipe.featuretable import take_rows  # 表
from dlpipe.evaluate import outer_rows, inner_splits, model_sha  # 与第二阶段相同的划分与模型哈希
from . import SNN_CODE_VERSION  # 版本
from . import config as SC  # 结构定义
from . import data as SD  # 输入准备
from . import train as ST  # 训练
from . import nets  # 网络（复用已提交的最终拟合时按协议重建）
from . import units as UN  # 按单次拟合的持久化提交与复用（平台适配）
from . import runtime as RT  # 本项目的暂停安全点（平台适配）

BA_TOL = 0.01  # 入围容差（用户确认 1 个百分点）
EPS = 1e-9  # 数值容差


def _n_inputs(arrays):
    """各分支的输入数。"""
    return {br: int(a.shape[2]) for br, a in arrays.items()}  # 返回


def make_eval_fn(pool, struct, rows, arrays, enc_counts, params, how):
    """检查点评估：在验证行的被接受试次上推理，返回 (全体试次 BA, 平均运算代理成本 c, 成本明细均值)。BA 中被拒绝的试次按判错计；
    T1 先对每名验证被试算 BA 再平均，T2 整体算。成本只在被接受试次上按试次平均（同一结构所有候选用同一接受集合）。"""
    vtab = take_rows(pool.t, rows)  # 验证表
    acc = EV.accept_mask(vtab, SC.NEED[struct], params)  # 被接受
    ia = np.flatnonzero(acc)  # 被接受的行号（在 rows 内）
    sub_arrays = {br: a[ia] for br, a in arrays.items()}  # 只推理被接受的试次
    keys = sorted(set(int(s) for s in vtab["subject"])) if how == "subject" else [None]  # 平均方式

    def fn(model):  # 推理模式评估
        p_acc, hs = ST.infer(model, sub_arrays)  # 概率与隐藏脉冲
        score = np.full(len(rows), np.nan); score[ia] = p_acc - 0.5  # 被拒绝的没有分数
        bas = []  # 每单位 BA
        for k in keys:  # 逐被试或整体
            m = np.ones(len(rows), dtype=bool) if k is None else (vtab["subject"] == k)  # 行
            bas.append(EV.all_trial_ba(vtab["label"][m], score[m], acc[m]))  # 全体试次口径
        ops = ST.op_counts(model, sub_arrays, hs)  # 运算代理
        return {"BA": float(np.mean(bas)), "c": float(ops["c"].mean()) if len(ia) else 0.0}  # 返回
    return fn  # 返回


def select(cands, table, n_groups):
    """table[cand_index][ep] = [每个内层组的 {"BA","c"}]。返回 (选中候选, 轮数, 入围信息)。
    规则：B* = 最高内层平均 BA；入围 BA ≥ B* − 0.01 − 1e−9；取平均成本 c 最小（相对容差 1e−9）；再依次取 λ 更大、θ 更大、轮数更少、序号更小。"""
    items = []  # (候选, 轮数, 平均BA, 平均c)
    for c in cands:  # 逐候选
        for ep, lst in sorted(table[c["index"]].items()):  # 逐检查点
            if len(lst) != n_groups:  # 每个内层组都须有成绩
                continue  # 跳过不完整的
            items.append((c, int(ep), float(np.mean([v["BA"] for v in lst])), float(np.mean([v["c"] for v in lst]))))  # 内层组等权平均
    best = max(it[2] for it in items)  # B*
    short = [it for it in items if it[2] >= best - BA_TOL - EPS]  # 入围
    cmin = min(it[3] for it in short)  # 最小成本
    tied = [it for it in short if abs(it[3] - cmin) <= EPS * max(1.0, abs(it[3]), abs(cmin))]  # 成本相等

    def lam(c):  # λ（S-C 无单一 λ，用两路之和；S-C 只有一个候选，不影响）
        return c.get("lambda", c.get("eeg", {}).get("lambda", 0.0) + c.get("nirs", {}).get("lambda", 0.0))
    def th(c):  # θ
        return c.get("theta", 0.0)
    tied.sort(key=lambda it: (-lam(it[0]), -th(it[0]), it[1], it[0]["index"]))  # λ 大、θ 大、轮数少、序号小
    c, ep, ba, cost = tied[0]  # 选中
    info = {"B_star": best, "shortlist": [(it[0]["index"], it[1], it[2], it[3]) for it in short], "chosen_inner_BA": ba, "chosen_inner_c": cost}  # 记录
    return c, ep, info  # 返回


def run_fold(pool, struct, task, outer, snn, dlp, params, budget, inherited=None, unit_dir=None, run_identity=None):
    """一个结构在一个外层折上的完整流程。budget: {"max_epochs","checkpoint_every"}（真实训练前登记的预算）。
    S-C 需要 inherited = (S-A 选中候选, S-B 选中候选)。返回（逐试次记录, 模型记录, 测试概率, 测试接受掩码, 权重）。
    平台适配：unit_dir 不为空时，每次拟合完成即持久化提交（units.save），续跑时复用已提交的拟合（units.load，身份或哈希不符即停止）；
    每次拟合开始前是本项目暂停的安全点。复用不改变任何数值：拟合结果由种子与数据完全确定。"""
    ST.check_params(snn)  # v1.3 训练修订与代码一致
    tcfg = dict(dlp["training"]); tcfg["max_epochs"], tcfg["checkpoint_every"] = int(budget["max_epochs"]), int(budget["checkpoint_every"])  # 训练设置
    cands = SC.candidates(snn, struct, inherited)  # 候选
    dev_rows, test_rows = outer_rows(pool, task, outer, params)  # 外层
    t0 = time.perf_counter()  # 计时
    inner_log, info = [], None  # 记录
    if struct in SC.CONTROLS:  # 对照：固定设置、固定轮数、不做内层
        chosen, epochs = cands[0], int(tcfg["max_epochs"]) // 2  # 固定训练 E_max/2 轮
    else:  # 内层选择
        ck = int(tcfg["checkpoint_every"])  # 检查点间隔
        splits = inner_splits(pool, task, outer, None, params)  # 内层划分（与第二阶段相同）
        table = {c["index"]: {} for c in cands}  # 成绩表
        for ii, tr_rows, va_rows, how in splits:  # 逐内层组
            cache = {}  # 同一内层组内，编码只依赖分支设置中的 θ（及训练部分的标准化），按 θ 组合缓存
            for c in cands:  # 逐候选
                st = SC.branch_settings(struct, c)  # 分支设置
                seed = SC.fit_seed(struct, task, outer, c["index"], ii)  # 种子
                ukey = f"inner_g{ii}_c{c['index']}"  # 拟合单元名
                ident = {"run": run_identity, "struct": struct, "task": task, "outer": int(outer), "inner": int(ii), "candidate": c, "seed": seed,
                         "max_epochs": int(tcfg["max_epochs"]), "checkpoint_every": ck}  # 拟合单元身份
                got = UN.load(unit_dir, ukey, ident) if unit_dir else None  # 已提交的拟合
                if got is not None:  # 复用（身份与哈希已核对）
                    entry = got[0]["entry"]; sc = {int(k): v for k, v in entry["scores"].items()}  # 读回
                else:  # 训练
                    RT.wait_if_paused("worker")  # 安全点：开始一次拟合前
                    key = tuple(sorted((br, s["theta"]) for br, s in st.items()))  # 编码缓存键
                    if key not in cache:  # 未编码
                        cache[key] = SD.prepare(pool, struct, tr_rows, [va_rows], st, params)  # 编码（标准化只用内层训练部分）
                    d = cache[key]  # 输入
                    efn = make_eval_fn(pool, struct, va_rows, d["evals"][0], d["enc_eval"][0], params, "subject" if how == "subject" else "all")  # 评估函数
                    _, rec, sc = ST.fit(struct, st, _n_inputs(d["train"]), d["train"], d["ytr"], seed, int(tcfg["max_epochs"]), tcfg, efn, ck)  # 训练与检查点评估
                    entry = {"inner": ii, "candidate": c["index"], "seed": seed, "scores": {int(k): v for k, v in sc.items()}, "n_train": rec["n_train"],
                             "batch_sizes": rec["batch_sizes"], "seconds": rec["seconds"], "paused_seconds": rec["paused_seconds"], "taus": rec["taus"], "grad_clip": rec["grad_clip"]}  # 明细
                    if unit_dir:  # 持久化提交
                        UN.save(unit_dir, ukey, ident, {"entry": entry})  # 提交
                        entry = UN.load(unit_dir, ukey, ident)[0]["entry"]  # 读回提交后的内容，复用与不复用走同一份数据
                        sc = {int(k): v for k, v in entry["scores"].items()}  # 成绩
                for ep, v in sc.items():  # 累积
                    table[c["index"]].setdefault(ep, []).append(v)  # 加入
                inner_log.append(entry)  # 明细
        chosen, epochs, info = select(cands, table, len(splits))  # 选择
    t1 = time.perf_counter()  # 内层结束
    settings = SC.branch_settings(struct, chosen)  # 选中设置
    d = SD.prepare(pool, struct, dev_rows, [test_rows], settings, params)  # 最终训练与测试输入（标准化只用全部开发数据）
    seed = SC.fit_seed(struct, task, outer, chosen["index"], 0)  # 最终训练种子
    fident = {"run": run_identity, "struct": struct, "task": task, "outer": int(outer), "final": True, "candidate": chosen, "seed": seed, "epochs": int(epochs)}  # 最终拟合身份
    got = UN.load(unit_dir, "final", fident) if unit_dir else None  # 已提交的最终拟合
    if got is not None:  # 复用：按协议重建网络并严格载入权重
        rec = got[0]["rec"]  # 训练记录
        model = nets.build(struct, settings, _n_inputs(d["train"])); model.load_state_dict(got[1], strict=True)  # 载入
    else:
        RT.wait_if_paused("worker")  # 安全点：开始最终拟合前
        model, rec, _ = ST.fit(struct, settings, _n_inputs(d["train"]), d["train"], d["ytr"], seed, epochs, tcfg)  # 重训到选定轮数
        if unit_dir:  # 持久化提交，并读回提交后的内容（复用与不复用走同一份数据）
            UN.save(unit_dir, "final", fident, {"rec": rec}, model.state_dict())  # 提交
            got = UN.load(unit_dir, "final", fident); rec = got[0]["rec"]  # 读回
            model = nets.build(struct, settings, _n_inputs(d["train"])); model.load_state_dict(got[1], strict=True)  # 载入
    t2 = time.perf_counter()  # 最终训练结束
    ttab = take_rows(pool.t, test_rows)  # 测试表
    acc = EV.accept_mask(ttab, SC.NEED[struct], params)  # 测试接受
    ia = np.flatnonzero(acc)  # 被接受
    test_arrays = d["evals"][0]  # 测试脉冲（全部行）
    p = np.full(len(test_rows), 0.5)  # 概率（被拒绝的不参与，占位 0.5）
    ops_rows = {}  # 逐试次运算
    if len(ia):  # 有被接受的试次
        sub = {br: a[ia] for br, a in test_arrays.items()}  # 被接受的试次
        p_acc, hs = ST.infer(model, sub)  # 测试只运行一次
        p[ia] = p_acc  # 填入
        ops = ST.op_counts(model, sub, hs)  # 运算代理
        enc = {br: (d["enc_eval"][0][br][0][ia], d["enc_eval"][0][br][1][ia]) for br in test_arrays}  # 编码器运算
        ops_rows = {"ia": ia, "AC": ops["AC"], "U": ops["U"], "c": ops["c"], "enc_cmp": sum(v[0] for v in enc.values()), "enc_add": sum(v[1] for v in enc.values()),
                    "detail": ops["detail"], "logical": ops["logical"]}  # 记录
    t3 = time.perf_counter()  # 推理结束
    sha = model_sha(model)  # 模型身份
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}  # 权重
    cfg_sha = hashlib.sha256(json.dumps({"struct": struct, "cand": chosen, "epochs": epochs, "snn_params": snn["_sha256"], "dl_params": dlp["_sha256"],
                                         "code": SNN_CODE_VERSION}, sort_keys=True).encode()).hexdigest()  # 配置身份
    rows = trial_rows(ttab, task, struct, outer, acc, p, params, {"chosen_candidate": chosen["index"], "chosen_epochs": epochs, "final_seed": seed,
                                                                   "config_sha": cfg_sha[:16], "model_sha": sha[:16]}, ops_rows)  # 逐试次
    op_mean = {"n_accepted_test": 0, "zero_spike_trial_fraction": "NA"}  # 没有接受试次时记 NA（不当作零成本观测）
    if ops_rows:  # 有
        op_mean = {"n_accepted_test": int(len(ops_rows["ia"])), "AC": float(ops_rows["AC"].mean()), "U": int(ops_rows["U"]), "c": float(ops_rows["c"].mean()),
                   "encoder_compares": float(ops_rows["enc_cmp"].mean()), "encoder_add_sub": float(ops_rows["enc_add"].mean()),
                   "logical_readout": dict(ops_rows["logical"]),
                   "branches": {br: {k: (float(np.mean(v)) if isinstance(v, np.ndarray) else v) for k, v in dd.items()} for br, dd in ops_rows["detail"].items()},
                   "zero_spike_fraction_denominator": "accepted test trials of this structure",
                   "note": "逻辑计数按冻结的逐步、事件驱动算法（推理模式），不是桌面实现的实际指令数，也不是能量"}  # 均值（零脉冲标记的均值 = 接受试次中的比例）
    mrec = {"task": task, "config_id": struct, "outer_fold": int(outer), "device": "cpu", "chosen_candidate": chosen, "chosen_epochs": epochs,
            "selection": info, "inherited": None if inherited is None else [inherited[0]["index"], inherited[1]["index"]], "inner": inner_log,
            "standardization": d["std"], "encoder_train_diagnostics": d["diag"], "train_counts": d["counts"], "final_fit": rec,
            "n_parameters": int(sum(v.numel() for v in model.parameters())), "model_sha256": sha, "config_sha256": cfg_sha,
            "test_operation_means": op_mean, "learned_tau": model.taus(), "budget": dict(budget),
            "seconds_inner_selection": t1 - t0, "seconds_final_fit": t2 - t1, "seconds_predict": t3 - t2, "n_test": int(len(test_rows)),
            "paused_seconds_inner_selection": float(sum(r["paused_seconds"] for r in inner_log)), "paused_seconds_final_fit": float(rec["paused_seconds"])}  # 模型记录
    return rows, mrec, p, acc, weights  # 返回


def trial_rows(ttab, task, struct, outer, acc, p, params, extra, ops_rows=None, p_parts=None):
    """逐试次记录（字段同第二阶段，另加运算代理）。score = 心算概率 − 0.5（被拒绝的留空），prediction = score>0。"""
    reasons = EV.reject_reasons(ttab, SC.NEED[struct], params)  # 拒绝原因
    pos = {} if not ops_rows else {int(i): k for k, i in enumerate(ops_rows["ia"])}  # 行号 → 运算数组下标
    rows = []  # 结果
    for i in range(len(ttab["label"])):  # 逐次测试试次
        a = bool(acc[i])  # 是否接受
        r = {"task": task, "config_id": struct, "outer_fold": int(outer), "subject": int(ttab["subject"][i]),
             "original_session": int(ttab["original_session"][i]), "target_session": int(ttab["target_session"][i]),
             "trial_ordinal": int(ttab["trial_ordinal"][i]), "pair_id": int(ttab["pair_id"][i]),
             "position_in_pair": int(ttab["position_in_pair"][i]), "label": int(ttab["label"][i]), "accepted": int(a),
             "prediction": int(p[i] - 0.5 > 0) if a else "", "score": float(p[i] - 0.5) if a else "",
             "p_MA": float(p[i]) if a else "", "reject_reason": reasons[i],
             "n_valid_eeg": int(ttab["n_valid_eeg"][i]), "n_valid_nirs": int(ttab["n_valid_nirs"][i]), "n_valid_eog": int(ttab["n_valid_eog"][i])}  # 基本字段
        if p_parts is not None:  # C-DEC：两路概率
            r.update({"p_MA_A": float(p_parts[0][i]) if a else "", "p_MA_B": float(p_parts[1][i]) if a else ""})  # 加入
        if ops_rows is not None and p_parts is None:  # 训练过的结构：逐试次运算代理（被拒绝的留空）
            k = pos.get(i)  # 下标
            r.update({"ops_AC": int(ops_rows["AC"][k]) if k is not None else "", "ops_U": int(ops_rows["U"]) if k is not None else "",
                      "ops_c": int(ops_rows["c"][k]) if k is not None else "", "enc_compares": int(ops_rows["enc_cmp"][k]) if k is not None else "",
                      "enc_add_sub": int(ops_rows["enc_add"][k]) if k is not None else ""})  # 加入
        r.update(extra)  # 选择结果与身份
        rows.append(r)  # 加入
    return rows  # 返回


def dec_rows(pool, task, outer, pA, pB, params):
    """S-C-DEC：同一外层折 S-A 与 S-B 最终模型的心算概率平均；按 C 的接受条件（两路都满足）出结果。"""
    _, test_rows = outer_rows(pool, task, outer, params)  # 测试行
    ttab = take_rows(pool.t, test_rows)  # 测试表
    acc = EV.accept_mask(ttab, "both", params)  # C 的接受条件
    p = 0.5 * (pA + pB)  # 平均概率
    return trial_rows(ttab, task, "S-C-DEC", outer, acc, p, params, {"chosen_candidate": "", "chosen_epochs": "", "final_seed": ""}, None, (pA, pB))  # 返回
