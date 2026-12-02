"""第一条路线的评估（DL-01 v1.1 第 2、5、6 节）：内层“候选 × 检查点”选择、最终重训、测试只运行一次、C-DEC 组合。
划分、接受条件、全体试验口径与第一阶段相同（复用 mlpipe）。"""
import hashlib  # 身份哈希
import json  # 序列化
import time  # 计时
import numpy as np  # 数值计算
import torch  # 张量
from mlpipe import evaluate as EV  # 第一阶段：接受条件、训练可用数检查、全体试验 BA、拒绝原因
from mlpipe.featuretable import concat_tables, take_rows  # 表操作
from . import DL_CODE_VERSION  # 版本
from . import config as CF  # 结构、候选、种子
from . import train as TR  # 训练
from . import nets  # 网络
from .standardize import RowStandardizer  # 标准化

STANDARDIZE = {"nirs": "nirs_valid72", "eeg_ref": "eeg_valid_dl", "nirs_ref": "nirs_valid72"}  # 需要训练侧标准化的输入及其有效性（eeg、eog 只做本试验的基线校正）


class Pool:
    """全部被试的数据：第一阶段特征表（拼接）+ 网络输入（拼接）。按行号取子集。"""

    def __init__(self, subjects_data):
        subs = sorted(subjects_data)  # 被试
        self.t = concat_tables([subjects_data[s][0] for s in subs])  # 拼接特征表
        self.x = {k: np.concatenate([subjects_data[s][1][k] for s in subs]) for k in subjects_data[subs[0]][1]}  # 拼接输入
        self.subjects = subs  # 被试列表

    def rows(self, subjects=None, sessions=None):
        """按被试和原始段号选行。"""
        m = np.ones(len(self.t["label"]), dtype=bool)  # 全部
        if subjects is not None:  # 限定被试
            m &= np.isin(self.t["subject"], list(subjects))  # 筛选
        if sessions is not None:  # 限定段
            m &= np.isin(self.t["original_session"], list(sessions))  # 筛选
        return np.flatnonzero(m)  # 行号


def prepare(pool, struct, train_rows, eval_rows_list, params, device):
    """为一次拟合准备输入：标准化只用训练部分中该结构接受的试验拟合；训练只用被接受的训练试验。
    返回（训练张量元组, 训练标签张量, [每组评估行的张量元组], 标准化记录, 训练计数）。"""
    need = CF.need(struct)  # 接受条件
    ttab = take_rows(pool.t, train_rows)  # 训练部分的表
    acc = EV.accept_mask(ttab, need, params)  # 被接受的训练试验
    counts = EV._check_train_counts(ttab["label"], acc, params)  # 每类可用数门槛（不足则失败）
    tr = train_rows[acc]  # 实际训练行
    std_rec = {}  # 标准化记录
    arrays = {}  # 每种输入的（全部行）标准化结果按需计算
    for key in CF.INPUT_KEYS_BY_SUFFIX[CF.suffix(struct)]:  # 逐种输入
        if key in STANDARDIZE:  # 需要训练侧标准化
            vkey = STANDARDIZE[key]  # 有效性字段
            st = RowStandardizer().fit(pool.x[key][tr], pool.x[vkey][tr])  # 只用被接受的训练试验拟合
            std_rec[key] = st.record()  # 记录
            arrays[key] = (st, vkey)  # 留待变换
        else:  # 只做本试验的基线校正，已在输入中完成
            arrays[key] = None  # 直接用

    def tensors(rows):  # 取若干行的输入张量
        out = []  # 结果
        for key in CF.INPUT_KEYS_BY_SUFFIX[CF.suffix(struct)]:  # 逐种输入
            if arrays[key] is None:  # 不需标准化
                a = pool.x[key][rows]  # 取值
            else:  # 标准化
                st, vkey = arrays[key]  # 标准化器
                a = st.transform(pool.x[key][rows], pool.x[vkey][rows])  # 变换（无效与 inactive 置 0）
            if not np.isfinite(a).all():  # 输入必须有限
                raise RuntimeError("网络输入出现非有限值，已停止")  # 停止
            out.append(torch.tensor(a[:, None, :, :], dtype=torch.float32, device=device))  # (批, 1, 行, 时间)
        return tuple(out)  # 返回

    ytr = torch.tensor(pool.t["label"][tr], dtype=torch.long, device=device)  # 训练标签
    return tensors(tr), ytr, [tensors(r) for r in eval_rows_list], std_rec, counts  # 返回


def make_eval_fn(pool, struct, rows, Xeval, params, groups):
    """检查点评估函数：在验证行上算全体试验平衡准确率（被拒绝的试验按判错），先在每个验证被试上算，再平均。"""
    vtab = take_rows(pool.t, rows)  # 验证表
    acc = EV.accept_mask(vtab, CF.need(struct), params)  # 验证试验是否被接受
    subs = vtab["subject"]  # 每行的被试
    keys = sorted(set(int(s) for s in subs)) if groups == "subject" else [None]  # 按被试平均（T1）或整体（T2 单人）

    def fn(model):  # 推理模式评估
        p = TR.predict_proba(model, Xeval)  # 心算类概率
        score = np.where(acc, p - 0.5, np.nan)  # 被拒绝的试验没有分数
        bas = []  # 每个被试的 BA
        for k in keys:  # 逐被试
            m = np.ones(len(rows), dtype=bool) if k is None else (subs == k)  # 该被试的行
            bas.append(EV.all_trial_ba(vtab["label"][m], score[m], acc[m]))  # 全体试验口径
        return float(np.mean(bas))  # 平均
    return fn  # 返回


def inner_splits(pool, task, outer, dlp, params):
    """内层划分：T1 为训练被试按编号顺序分成 4 组轮流验证；T2 为第 2、4 段互换。返回 [(内层序号, 训练行, 验证行, 平均方式)]。"""
    if task == "T1":  # 跨被试
        train = sorted(s for s in pool.subjects if s != outer)  # 训练被试
        if len(train) % 4:  # 必须能分成 4 组
            raise RuntimeError("训练被试数不能均分成 4 组")  # 停止
        groups = np.split(np.array(train), 4)  # 与第一阶段相同的分组
        return [(gi + 1, pool.rows([s for s in train if s not in g]), pool.rows(list(g)), "subject") for gi, g in enumerate(groups)]  # 4 个内层组
    d1, d2 = params["splits"]["T2_outer"]["development_original_sessions"]  # 2、4
    return [(1, pool.rows([outer], [d1]), pool.rows([outer], [d2]), "all"), (2, pool.rows([outer], [d2]), pool.rows([outer], [d1]), "all")]  # 两个方向


def outer_rows(pool, task, outer, params):
    """外层：开发行与测试行。"""
    if task == "T1":  # 留出被试
        return pool.rows([s for s in pool.subjects if s != outer]), pool.rows([outer])  # 返回
    sp = params["splits"]["T2_outer"]  # 段划分
    return pool.rows([outer], sp["development_original_sessions"]), pool.rows([outer], [sp["test_original_session"]])  # 返回


def select(cands, scores, n_params, tol):
    """“候选 × 检查点”选择：平均成绩最高者；差距 ≤ tol 视为同分，依次取参数更少、Kf 更短、轮数更少、失活率更小。"""
    items = [(cands[i], ep, sc) for i in range(len(cands)) for ep, sc in scores[i].items()]  # 全部组合
    best = max(sc for _, _, sc in items)  # 最高分
    tied = [(c, ep, sc) for c, ep, sc in items if best - sc <= tol]  # 同分
    tied.sort(key=lambda z: (n_params[z[0]["index"]], z[0]["Kf"] or 0, z[1], z[0]["dropout"]))  # 同分规则
    c, ep, sc = tied[0]  # 选中
    return c, int(ep), float(sc)  # 返回


def model_sha(model):
    """模型权重与 BN 缓冲的哈希。"""
    h = hashlib.sha256()  # 新建
    for k, v in sorted(model.state_dict().items()):  # 按名称排序
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())  # 计入
    return h.hexdigest()  # 返回


def run_fold(pool, struct, task, outer, dlp, a1, params, device, kf_from_b=None, save_model=None):
    """一个结构在一个外层折上的完整流程。返回（逐试验记录, 模型记录, 测试概率, 测试接受掩码）。
    R1-C-FEAT 需要 kf_from_b（同一外层折 R1-B 选出的 Kf，A1 第 1 节）。"""
    tcfg, cfg = dlp["training"], CF.net_cfg(dlp, a1)  # 训练与网络设置
    cands = CF.candidates(dlp, a1, struct, kf_from_b)  # 候选
    dev_rows, test_rows = outer_rows(pool, task, outer, params)  # 外层
    t0 = time.perf_counter()  # 计时
    inner = []  # 内层明细
    if CF.is_control(struct):  # 对照：固定设置，不搜索
        chosen, epochs, best = cands[0], int(cands[0]["epochs"]), None  # 固定
    else:  # 内层选择
        ck = int(tcfg["checkpoint_every"])  # 检查点间隔
        n_params = {c["index"]: nets.deployed_params(nets.build(struct, c, cfg)) for c in cands}  # 每个候选的参数量（用于同分规则）
        sums = {c["index"]: dict() for c in cands}  # 每个候选：检查点 → 各内层成绩
        splits = inner_splits(pool, task, outer, dlp, params)  # 内层划分
        for ii, tr_rows, va_rows, how in splits:  # 逐个内层
            Xtr, ytr, (Xva,), _, _ = prepare(pool, struct, tr_rows, [va_rows], params, device)  # 内层训练与验证输入
            efn = make_eval_fn(pool, struct, va_rows, Xva, params, "subject" if how == "subject" else "all")  # 评估函数
            for c in cands:  # 逐个候选
                seed = CF.fit_seed(struct, task, outer, c["index"], ii)  # 种子
                _, rec, sc = TR.fit(struct, c, cfg, Xtr, ytr, seed, int(tcfg["max_epochs"]), tcfg, device, efn, ck)  # 训练并在检查点评估
                for ep, v in sc.items():  # 累积
                    sums[c["index"]].setdefault(ep, []).append(v)  # 加入
                inner.append({"inner": ii, "candidate": c["index"], "seed": seed, "scores": sc, "n_train": rec["n_train"],
                              "batch_sizes": rec["batch_sizes"], "updates_per_epoch_min": rec["updates_per_epoch_min"],
                              "updates_total": rec["updates_total"], "seconds": rec["seconds"], "paused_seconds": rec["paused_seconds"]})  # 明细
        scores = [{ep: float(np.mean(v)) for ep, v in sums[c["index"]].items() if len(v) == len(splits)} for c in cands]  # 各候选各检查点的内层平均
        chosen, epochs, best = select(cands, scores, n_params, dlp["candidates"]["tie_tolerance"])  # 选择
    t1 = time.perf_counter()  # 内层结束
    Xtr, ytr, (Xte,), std_rec, counts = prepare(pool, struct, dev_rows, [test_rows], params, device)  # 最终训练与测试输入
    seed = CF.fit_seed(struct, task, outer, chosen["index"], 0)  # 最终训练种子
    model, rec, _ = TR.fit(struct, chosen, cfg, Xtr, ytr, seed, epochs, tcfg, device)  # 用全部开发数据重训到选定轮数
    t2 = time.perf_counter()  # 最终训练结束
    p = TR.predict_proba(model, Xte)  # 每个已提交模型只有一份固定的测试结果
    t3 = time.perf_counter()  # 推理结束
    ttab = take_rows(pool.t, test_rows)  # 测试表
    acc = EV.accept_mask(ttab, CF.need(struct), params)  # 测试试验是否被接受
    sha = model_sha(model)  # 模型身份
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}  # 权重与 BN 缓冲（由调用方保存）
    cfg_sha = hashlib.sha256(json.dumps({"struct": struct, "cand": chosen, "epochs": epochs, "dl_params": dlp["_sha256"], "a1": a1["_sha256"],
                                         "code": DL_CODE_VERSION}, sort_keys=True).encode()).hexdigest()  # 配置身份
    rows = trial_rows(ttab, task, struct, outer, acc, p, params, {"chosen_candidate": chosen["index"], "chosen_epochs": epochs,
                                                                     "final_seed": seed, "config_sha": cfg_sha[:16], "model_sha": sha[:16]})  # 逐试验
    mrec = {"task": task, "config_id": struct, "outer_fold": int(outer), "device": device.type, "chosen_candidate": chosen, "chosen_epochs": epochs,
            "best_inner_score": best, "kf_from_R1-B": kf_from_b, "inner": inner, "standardization": std_rec, "train_counts": counts, "final_fit": rec,
            "deployed_parameters": nets.deployed_params(model), "model_sha256": sha, "config_sha256": cfg_sha,
            "seconds_inner_selection": t1 - t0, "seconds_final_fit": t2 - t1, "seconds_predict": t3 - t2, "n_test": int(len(test_rows))}  # 模型记录
    mrec["paused_seconds_inner_selection"] = float(sum(r["paused_seconds"] for r in inner))  # 内层训练中本进程等待暂停的秒数
    mrec["paused_seconds_final_fit"] = float(rec["paused_seconds"])  # 最终训练中等待暂停的秒数
    if struct.startswith("R3"):  # 路线 3：部署合并核对
        mc = nets.merge_check(model, struct)  # 合并前后误差
        mrec["deploy_merge_check"] = mc  # 记录
        if not (mc["pass"] and mc["outputs_finite"]):  # S1-2：不通过则该折不得作为有效结果
            raise TR.ModelFailure(f"{struct} 外层 {task}_s{int(outer):02d} 部署合并核对不通过：{mc}")  # 停止（失败证据写入 FAILED.json）
    if not np.isfinite(p[acc]).all():  # 被接受试验的分数须有限（predict_proba 已检查，此处再保险）
        raise TR.ModelFailure(f"{struct} 外层 {task}_s{int(outer):02d} 测试分数非有限")  # 停止
    return rows, mrec, p, acc, weights  # 返回


def trial_rows(ttab, task, struct, outer, acc, p, params, extra, p_parts=None):
    """逐试验记录（与第一阶段字段对应）。score = 心算概率 − 0.5（被拒绝的留空），prediction = score>0。"""
    reasons = EV.reject_reasons(ttab, CF.need(struct), params)  # 拒绝原因
    rows = []  # 结果
    for i in range(len(ttab["label"])):  # 逐次测试试验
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
        r.update(extra)  # 选择结果与身份
        rows.append(r)  # 加入
    return rows  # 返回


def dec_rows(pool, task, outer, route, pA, pB, params):
    """C-DEC：同一外层折中本路线 A 与 B 最终模型的心算概率取平均；按 C 的接受条件（两路都满足）出结果。"""
    _, test_rows = outer_rows(pool, task, outer, params)  # 测试行
    ttab = take_rows(pool.t, test_rows)  # 测试表
    acc = EV.accept_mask(ttab, "both", params)  # C 的接受条件
    p = 0.5 * (pA + pB)  # 平均概率
    return trial_rows(ttab, task, route + "-C-DEC", outer, acc, p, params, {"chosen_candidate": "", "chosen_epochs": "", "final_seed": ""}, (pA, pB))  # 返回
