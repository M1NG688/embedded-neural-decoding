"""划分、内层选参、重训、外层测试。所有需要拟合的东西都只用当前训练部分。"""
import hashlib  # 配置与模型的身份哈希
import json  # 把配置和模型参数序列化后求哈希
import math  # 向上取整
import time  # 计时
import numpy as np  # 数值计算
from . import CODE_VERSION  # 代码版本号
from .models import Head, ModelFailure  # 分类头与失败类型
from .featuretable import concat_tables, take_rows  # 表的拼接与取行


def accept_mask(table, need, params):
    """每次试验是否满足该结构的通道数量门槛。"""
    q = params["quality"]  # 质量规则
    eeg_ok = table["n_valid_eeg"] >= q["minimum_valid_brain_channels"]  # 有效头皮电极不少于 24
    nirs_ok = table["n_valid_nirs"] >= q["minimum_valid_nirs_physical_channels"]  # 有效物理通道不少于 29
    eog_ok = table["n_valid_eog"] >= 2  # 两个眼电通道都有效
    if need in ("d13", "d2"):  # D 路线：还需要有效生成通道不少于 29（DGEN-01 第 8 节）
        gen_ok = table["n_valid_gen"] >= q["minimum_valid_nirs_physical_channels"]  # 有效生成通道数
        return eeg_ok & gen_ok if need == "d13" else eeg_ok & gen_ok & nirs_ok  # D1、D3 要脑电和生成；D2 另要真实 fNIRS
    return {"eeg": eeg_ok, "nirs": nirs_ok, "both": eeg_ok & nirs_ok, "eog": eog_ok}[need]  # 按结构的要求取


def reject_reasons(table, need, params):
    """给出每次试验被拒绝的原因；被接受的为空字符串。"""
    q = params["quality"]  # 质量规则
    out = []  # 逐试验的原因
    for i in range(len(table["label"])):  # 逐次试验
        r = []  # 该试验的原因
        if need in ("eeg", "both", "d13", "d2") and table["n_valid_eeg"][i] < q["minimum_valid_brain_channels"]:  # 脑电通道不足
            r.append("有效头皮电极不足")  # 记录
        if need in ("nirs", "both", "d2") and table["n_valid_nirs"][i] < q["minimum_valid_nirs_physical_channels"]:  # fNIRS 通道不足
            r.append("有效fNIRS物理通道不足")  # 记录
        if need in ("d13", "d2") and table["n_valid_gen"][i] < q["minimum_valid_nirs_physical_channels"]:  # 生成通道不足
            r.append("有效生成通道不足")  # 记录
        if need == "eog" and table["n_valid_eog"][i] < 2:  # 眼电通道不足
            r.append("眼电通道无效")  # 记录
        out.append("；".join(r))  # 合并成一个字符串
    return np.asarray(out, dtype=object)  # 返回原因数组


def _features(table, struct, branch=None):
    """取出某个结构（或其中一个分支）的特征矩阵。特征层融合时脑电在前、fNIRS 在后拼接。"""
    keys = [k for b, k in struct["branches"] if branch is None or b == branch]  # 要取的特征字段
    return np.concatenate([table[k] for k in keys], axis=1)  # 横向拼接


def _check_train_counts(y_nominal, acc, params):
    """训练可用数检查：每类不少于 max(8, ceil(0.8×该类名义数))，否则按失败处理。"""
    counts = {}  # 记录名义数与可用数
    for k in (0, 1):  # 两个类别
        nominal = int((y_nominal == k).sum())  # 该类名义数
        usable = int(((y_nominal == k) & acc).sum())  # 该类可用数
        need = max(8, math.ceil(0.8 * nominal))  # 门槛
        counts[k] = {"nominal": nominal, "usable": usable, "required": need}  # 记录
        if usable < need:  # 不够
            raise ModelFailure(f"训练可用试验不足：类别{k} 可用{usable}，需要{need}")  # 停下报告
    return counts  # 返回计数


def config_sha(struct, params):
    """结构配置的身份哈希：结构定义 + 冻结参数哈希 + 代码版本。"""
    blob = json.dumps({"struct": struct, "params_sha256": params["_sha256"], "code_version": CODE_VERSION},
                      sort_keys=True, ensure_ascii=False)  # 固定顺序序列化
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()  # 返回哈希


class Fitted:
    """一个已经拟合好的结构：一个头（单输入或特征层融合），或两个头（决策层融合）。"""

    def __init__(self, struct, params, C=None):
        self.struct, self.params, self.C = struct, params, C  # 结构、参数、SVM 的 C

    def fit(self, train):
        acc = accept_mask(train, self.struct["need"], self.params)  # 哪些训练试验可用
        self.train_counts_ = _check_train_counts(train["label"], acc, self.params)  # 数量检查
        tr = take_rows(train, np.flatnonzero(acc))  # 只用可用的训练试验
        y = tr["label"]  # 训练标签
        if self.struct["fusion"] == "DEC":  # 决策层融合：两个同家族的头
            self.heads_ = {b: Head(self.struct["family"], self.params, self.C).fit(_features(tr, self.struct, b), y)
                           for b, _ in self.struct["branches"]}  # 每个分支各自填补、标准化、拟合
            floor = self.params["fusion"]["DEC_min_norm"]  # 权重范数下限
            for b, h in self.heads_.items():  # 拟合结束立即检查每个头，不等测试数据
                if not (np.isfinite(h.norm_) and h.norm_ > floor):  # 范数非有限或过小
                    raise ModelFailure(f"决策层融合的{b}头权重范数为 {h.norm_}，不大于下限 {floor}")  # 停下报告
        else:  # 单输入或特征层融合：一个头
            self.heads_ = {"single": Head(self.struct["family"], self.params, self.C).fit(_features(tr, self.struct), y)}  # 拼接后拟合
        return self  # 返回自身

    def predict(self, table):
        """对一张表给出分数。被拒绝的试验分数为缺失，不虚构预测。"""
        n = len(table["label"])  # 试验数
        acc = accept_mask(table, self.struct["need"], self.params)  # 哪些试验可以给出输出
        score = np.full(n, np.nan)  # 最终分数
        dist = {b: np.full(n, np.nan) for b in ("eeg", "nirs", "gen")}  # 各分支的距离（只有决策层融合才有）
        idx = np.flatnonzero(acc)  # 可用试验的行号
        if idx.size:  # 有可用试验
            sub = take_rows(table, idx)  # 取出可用试验
            if self.struct["fusion"] == "DEC":  # 决策层融合：按结构里两个分支的顺序
                b1, b2 = [b for b, _ in self.struct["branches"]]  # ABC 为脑电、fNIRS；D2 为真实 fNIRS、生成；D3 为脑电、生成
                dist[b1][idx] = self.heads_[b1].distance(_features(sub, self.struct, b1))  # 第一个头的有符号距离
                dist[b2][idx] = self.heads_[b2].distance(_features(sub, self.struct, b2))  # 第二个头的有符号距离
                score[idx] = 0.5 * (dist[b1][idx] + dist[b2][idx])  # 等权平均
            else:  # 一个头
                score[idx] = self.heads_["single"].decision(_features(sub, self.struct))  # 原始决策值
            if not np.isfinite(score[idx]).all():  # 融合或决策后再查一次
                raise ModelFailure("测试分数出现非有限值")  # 停下报告
        return {"score": score, "accepted": acc, "distance_eeg": dist["eeg"], "distance_nirs": dist["nirs"], "distance_gen": dist["gen"]}  # 返回结果

    def export(self):
        return {name: h.export() for name, h in self.heads_.items()}  # 导出各头的参数


def all_trial_ba(y, score, accepted):
    """全体试验口径的平衡准确率：被拒绝的试验按判错计入，分母是名义试验数。"""
    pred = np.where(accepted, (np.nan_to_num(score, nan=-1.0) > 0).astype(int), -1)  # 被拒绝的记 −1，不算对任何一类
    recalls = [((pred == k) & (y == k)).sum() / max(int((y == k).sum()), 1) for k in (0, 1)]  # 每类：判对数 / 名义数
    return float(np.mean(recalls))  # 两类平均（内层验证的每个验证单位两类都齐全）


def _pick_c(scores, candidates, tol):
    """选验证分数最高的 C；差距在容差内视为同分，取更小的 C。"""
    best = max(scores)  # 最高分
    for c, s in sorted(zip(candidates, scores)):  # 从小到大看 C
        if best - s <= tol:  # 与最高分同分
            return c  # 取最小的那个
    raise RuntimeError("选 C 失败")  # 理论上到不了这里


def select_c_t1(struct, train, params):
    """跨被试任务的内层验证：训练被试按编号排序，顺序分成 4 组，轮流验证。"""
    subs = np.unique(train["subject"])  # 训练被试，已按编号排序
    if len(subs) % 4 != 0:  # 必须能均分成 4 组
        raise RuntimeError("训练被试数不能均分成 4 组")  # 停止
    groups = np.split(subs, 4)  # 顺序分 4 组
    cands = params["models"]["SVM"]["C_candidates"]  # 候选 C
    table, means = [], []  # 明细与每个 C 的平均分
    for c in cands:  # 逐个候选
        fold_means = []  # 每一折的平均
        for gi, g in enumerate(groups):  # 逐折
            tr = take_rows(train, np.flatnonzero(~np.isin(train["subject"], g)))  # 其余三组训练
            fit = Fitted(struct, params, c).fit(tr)  # 拟合
            per_sub = []  # 该折每名验证被试的分数
            for s in g:  # 逐名验证被试
                va = take_rows(train, np.flatnonzero(train["subject"] == s))  # 该被试的全部名义试验
                p = fit.predict(va)  # 预测
                ba = all_trial_ba(va["label"], p["score"], p["accepted"])  # 全体试验口径
                per_sub.append(ba)  # 记录
                table.append({"C": c, "fold": gi + 1, "validation_subject": int(s), "all_trial_BA": ba})  # 留档
            fold_means.append(float(np.mean(per_sub)))  # 先在折内对被试平均
        means.append(float(np.mean(fold_means)))  # 再对 4 折平均
    chosen = _pick_c(means, cands, params["splits"]["tie_tolerance"])  # 选 C
    return chosen, {"candidates": cands, "mean_scores": means, "detail": table}  # 返回选择和明细


def select_c_t2(struct, dev, params):
    """被试内任务的内层验证：两个开发段互为训练和验证各一次，取平均。"""
    sess = params["splits"]["T2_outer"]["development_original_sessions"]  # 两个开发段的原始段号
    cands = params["models"]["SVM"]["C_candidates"]  # 候选 C
    table, means = [], []  # 明细与平均分
    for c in cands:  # 逐个候选
        vals = []  # 两个方向的分数
        for tr_s, va_s in ((sess[0], sess[1]), (sess[1], sess[0])):  # 一训一验，再交换
            tr = take_rows(dev, np.flatnonzero(dev["original_session"] == tr_s))  # 训练段
            va = take_rows(dev, np.flatnonzero(dev["original_session"] == va_s))  # 验证段
            fit = Fitted(struct, params, c).fit(tr)  # 拟合
            p = fit.predict(va)  # 预测
            ba = all_trial_ba(va["label"], p["score"], p["accepted"])  # 全体试验口径
            vals.append(ba)  # 记录
            table.append({"C": c, "train_session": tr_s, "validation_session": va_s, "all_trial_BA": ba})  # 留档
        means.append(float(np.mean(vals)))  # 两个方向平均
    chosen = _pick_c(means, cands, params["splits"]["tie_tolerance"])  # 选 C
    return chosen, {"candidates": cands, "mean_scores": means, "detail": table}  # 返回


def _idx(mask_row):
    """把一行布尔标记转成“序号以空格分隔”的字符串（从 0 计数）。"""
    return " ".join(str(j) for j in np.flatnonzero(mask_row))  # 例如 "3 17"


def _evaluate_fold(struct, params, train, test, selector, task, fold_id):
    """一个外层折：需要时先内层选 C，再用全部开发数据重训，最后在测试部分上只跑一次。"""
    ctx = f"任务{task} 结构{struct['id']} 外层折{fold_id}"  # 失败时附带的上下文
    try:
        t0 = time.perf_counter()  # 计时起点
        chosen, inner = (None, None)  # LDA 不需要选参
        if struct["family"] == "SVM":  # 线性 SVM 才做内层验证
            chosen, inner = selector(struct, train, params)  # 选 C
        t1 = time.perf_counter()  # 内层结束
        fit = Fitted(struct, params, chosen).fit(train)  # 用全部开发数据重训所有训练侧对象
        t2 = time.perf_counter()  # 最终拟合结束
        pred = fit.predict(test)  # 测试只应用已固定的参数
        t3 = time.perf_counter()  # 推理结束
    except ModelFailure as exc:  # 训练不足、不收敛、范数过小等
        raise ModelFailure(f"{ctx}：{exc}") from exc  # 加上任务、结构、折的信息后继续向上报告
    heads = fit.export()  # 各头的参数
    m_sha = hashlib.sha256(json.dumps(heads, sort_keys=True).encode("utf-8")).hexdigest()  # 模型身份哈希
    c_sha = config_sha(struct, params)  # 配置身份哈希
    reasons = reject_reasons(test, struct["need"], params)  # 拒绝原因
    rows = []  # 逐试验记录
    for i in range(len(test["label"])):  # 逐次测试试验
        acc = bool(pred["accepted"][i])  # 是否给出了输出
        rows.append({
            "task": task, "config_id": struct["id"], "outer_fold": fold_id,  # 任务、结构、折
            "subject": int(test["subject"][i]), "original_session": int(test["original_session"][i]),  # 身份
            "target_session": int(test["target_session"][i]), "trial_ordinal": int(test["trial_ordinal"][i]),  # 段与序号
            "pair_id": int(test["pair_id"][i]), "position_in_pair": int(test["position_in_pair"][i]),  # 对与对内位置
            "label": int(test["label"][i]),  # 真实标签
            "accepted": int(acc),  # 是否被接受
            "prediction": int(pred["score"][i] > 0) if acc else "",  # 预测；被拒绝的留空
            "score": float(pred["score"][i]) if acc else "",  # 分数；被拒绝的留空
            "distance_eeg": float(pred["distance_eeg"][i]) if np.isfinite(pred["distance_eeg"][i]) else "",  # 脑电分支距离
            "distance_nirs": float(pred["distance_nirs"][i]) if np.isfinite(pred["distance_nirs"][i]) else "",  # fNIRS 分支距离
            **({"distance_gen": float(pred["distance_gen"][i]) if np.isfinite(pred["distance_gen"][i]) else "",
                "n_valid_gen": int(test["n_valid_gen"][i])} if "n_valid_gen" in test else {}),  # D 路线：生成分支距离与有效生成通道数
            "reject_reason": reasons[i],  # 拒绝原因
            "n_valid_eeg": int(test["n_valid_eeg"][i]), "n_valid_nirs": int(test["n_valid_nirs"][i]),  # 有效通道数
            "n_valid_eog": int(test["n_valid_eog"][i]), "n_degenerate": int(test["n_degenerate"][i]),  # 眼电与退化总数
            "invalid_eeg_channels": _idx(~test["eeg_valid"][i]),  # 无效头皮电极序号（按 feature_layout 的 brain_eeg 顺序）
            "invalid_eog_channels": _idx(~test["eog_valid"][i]),  # 无效眼电序号（0=VEOG，1=HEOG）
            "invalid_nirs_channels": _idx(~test["nirs_valid"][i]),  # 无效物理通道序号（按 nirs_physical 顺序）
            "degenerate_E1_channels": _idx(test["deg_E1"][i]),  # E1 触及功率下限的头皮电极
            "degenerate_E2_channels": _idx(test["deg_E2"][i]),  # E2 触及方差下限的头皮电极
            "degenerate_EOG_E1_channels": _idx(test["deg_EOG_E1"][i]),  # 眼电 E1 触及下限
            "degenerate_EOG_E2_channels": _idx(test["deg_EOG_E2"][i]),  # 眼电 E2 触及下限
            "degenerate_N2_hb_channels": _idx(test["deg_N2"][i]),  # N2 方差触及下限的血红蛋白通道（按 hb 顺序）
            "chosen_C": chosen if chosen is not None else "",  # 选定的 C
            "config_sha": c_sha[:16], "model_sha": m_sha[:16],  # 配置与模型身份（前 16 位）
        })  # 加入记录
    n_num = int(sum(len(h["weights"]) + 1 + 3 * len(h["fill"]) for h in heads.values()))  # 导出的数值总数
    model = {"task": task, "config_id": struct["id"], "outer_fold": fold_id, "chosen_C": chosen, "inner": inner,
             "train_counts": fit.train_counts_, "heads": heads, "config_sha256": c_sha, "model_sha256": m_sha,
             "n_linear_weights": int(sum(len(h["weights"]) for h in heads.values())),  # 线性权重个数
             "exported_float64_bytes": 8 * n_num,  # 导出数值数组的字节数（不等于板上内存或文件体积）
             "seconds_inner_selection": t1 - t0, "seconds_final_fit": t2 - t1,  # 内层选参耗时、最终拟合耗时（分开记录）
             "seconds_fit_including_inner": t2 - t0, "seconds_predict": t3 - t2, "n_test": len(test["label"])}  # 合计与推理耗时
    return rows, model  # 返回逐试验记录和模型记录


def run_t1(struct, tables, params):
    """跨被试：每名被试轮流留出，其余被试的全部目标段用于开发。tables 是 {被试: 特征表}。"""
    subs = sorted(tables)  # 全部被试
    rows, models = [], []  # 结果累积
    for s in subs:  # 逐名留出
        train = concat_tables([tables[k] for k in subs if k != s])  # 其余被试
        r, m = _evaluate_fold(struct, params, train, tables[s], select_c_t1, "T1", int(s))  # 评估这一折
        rows += r  # 累积逐试验记录
        models.append(m)  # 累积模型记录
    return rows, models  # 返回


def run_t2(struct, tables, params):
    """被试内：每人前两个目标段开发，第三个目标段测试。"""
    sp = params["splits"]["T2_outer"]  # 冻结的段划分
    rows, models = [], []  # 结果累积
    for s in sorted(tables):  # 逐名被试
        t = tables[s]  # 该被试的特征表
        dev = take_rows(t, np.flatnonzero(np.isin(t["original_session"], sp["development_original_sessions"])))  # 开发段
        test = take_rows(t, np.flatnonzero(t["original_session"] == sp["test_original_session"]))  # 测试段
        r, m = _evaluate_fold(struct, params, dev, test, select_c_t2, "T2", int(s))  # 评估
        rows += r  # 累积
        models.append(m)  # 累积
    return rows, models  # 返回
