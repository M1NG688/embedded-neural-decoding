"""D 路线的训练隔离与评估（DGEN-01 v1.2 第 6、7、8、10 节）：生成器库、跨被试与被试内的 D 评估、类别内打乱配对对照、D 的检验族。"""
from pathlib import Path  # 从代码位置定位冻结输入
import json  # 参数文件
import math  # 向上取整
import numpy as np  # 数值计算
from . import nirs as nirsmod  # 与 B 共用的特征代码
from . import evaluate as EV  # 与 ABC 共用的拟合、预测和记录
from . import metrics as MT  # 与 ABC 共用的统计
from .featuretable import concat_tables, take_rows  # 表操作
from .dgen_data import generator_inputs  # 生成器输入
from . import dgen_model as GM  # 生成器
from .params import file_sha256  # 哈希

DGEN_PARAM_PATH = str(Path(__file__).resolve().parents[2].joinpath('交接输出', '2026-10-14_DGEN-01_v1.2_修订复核', 'DGEN-01_固定参数_v1.2.json'))  # 冻结的 D 参数
FROZEN_DGEN_SHA256 = "d624ce3076efb51e62b619e61331b065709d7cffe0fca2be1d0c899fff193d5f"  # 登记的哈希
_RAW = 1.0 + 0.001 * np.arange(160)[:, None] * np.ones((1, 72))  # 计算曲线特征时用的占位光强：严格递增，不会触发平线规则
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]  # 6 个无序组对，序号即双组排除生成器的变体序号减 10


def load_dgen_params(path=DGEN_PARAM_PATH, require_frozen=True):
    """读取冻结的 D 参数并核对哈希。"""
    sha = file_sha256(path)  # 哈希
    if require_frozen and sha != FROZEN_DGEN_SHA256:  # 不一致
        raise RuntimeError("D 参数文件哈希与冻结登记不一致，已停止：" + sha)  # 停止
    with open(path, encoding="utf-8") as f:  # 读取
        d = json.load(f)  # 解析
    d["_sha256"] = sha  # 记下
    return d  # 返回


def curve_features(G, gen_valid, params, template):
    """在一条（72×100）曲线上计算 N1/N2/N3：调用与真实 fNIRS 完全相同的 nirs_trial，参考窗均值为 0。gen_valid: 36。"""
    filt = np.zeros((160, 72))  # 一段占位的浓度序列
    filt[60:160] = G.T  # 任务窗 [60,160) 放曲线；参考窗 [10,40) 为 0
    pre = {"raw": _RAW, "filt": filt, "invalid_from": np.full(36, 160), "fs": 10.0}  # 构造与真实数据相同格式的输入
    nt = nirsmod.nirs_trial(pre, 6000.0, params, template)  # 6000 毫秒 → 任务开始样本 60
    vh = np.concatenate([gen_valid, gen_valid])  # HbO、HbR 共用物理通道的有效性
    out = {}  # 结果
    for k in ("N1", "N2", "N3"):  # 三组特征
        a = nt[k].copy()  # 复制
        a[~vh] = np.nan  # 无效通道的特征记缺失
        out["GEN_" + k] = a.reshape(-1)  # 通道优先展平，与真实 fNIRS 特征的列顺序相同
    return out  # 返回


class DData:
    """一名被试 D 所需的全部输入：心算段和运动想象段的提取结果、生成器输入、生成通道有效性、坐标。"""

    def __init__(self, dma, dmi, W, montage):
        self.ma, self.mi = dma, dmi  # 两类段的 D 提取结果
        self.xy = np.asarray(montage["nirs_xy"], dtype=np.float64)  # 36 个物理通道的二维坐标
        self.Xma, self.gv_ma = generator_inputs(dma["ENV"], dma["eeg_valid"], W)  # 心算段的输入与生成通道有效性
        self.Xmi, self.gv_mi = generator_inputs(dmi["ENV"], dmi["eeg_valid"], W)  # 运动想象段的输入与有效性

    def part(self, which):
        """取心算段或运动想象段：(提取结果, 输入, 生成通道有效性)。"""
        return (self.ma, self.Xma, self.gv_ma) if which == "MA" else (self.mi, self.Xmi, self.gv_mi)  # 返回


def _rows_of(dd, which, sessions=None):
    """某被试某类段的试验行号；可限定原始段号。"""
    src = dd.part(which)[0]  # 来源
    m = np.ones(len(src["subject"]), dtype=bool) if sessions is None else np.isin(src["original_session"], sessions)  # 筛选
    return np.flatnonzero(m)  # 行号


def _perm_map(src, rows, rng, subject, which):
    """类别内整次试验置换：在同一（段、类别）内部打乱目标试验。返回每个源试验对应的目标行号和置换记录。"""
    tmap = rows.copy()  # 默认不置换
    log = []  # 每组一条
    keys = sorted({(int(src["original_session"][r]), int(src["label"][r])) for r in rows})  # 固定顺序的（段、类别）组
    for sess, lab in keys:  # 逐组
        pos = np.flatnonzero((src["original_session"][rows] == sess) & (src["label"][rows] == lab))  # 组内试验在 rows 中的位置
        grp = rows[pos]  # 组内试验行号
        tgt = grp[rng.permutation(len(grp))]  # 组内整次试验置换
        tmap[pos] = tgt  # 写入映射
        log.append({"subject": int(subject), "which": which, "original_session": sess, "label": lab,
                    "source_trials": [[int(src["original_session"][r]), int(src["trial_ordinal"][r]), int(src["label"][r])] for r in grp],
                    "target_trials": [[int(src["original_session"][r]), int(src["trial_ordinal"][r]), int(src["label"][r])] for r in tgt],
                    "permutable_trials": int(len(grp)) if len(grp) > 1 else 0, "fixed_points": int((grp == tgt).sum())})  # 置换编号与计数
    return tmap, log  # 返回


def _samples(dd, which, rows, tmap=None, ids_only=False):
    """为一名被试的若干试验组织训练样本。tmap 为置换后的目标行号（None 表示不置换）。
    有效样本：源脑电对该通道有效（生成通道有效）且（置换后）目标有效。返回 (X, Y, xy, ids)。"""
    src, X, gv = dd.part(which)  # 来源、输入、生成通道有效性
    rows = np.asarray(rows)  # 试验行号
    tmap = rows if tmap is None else tmap  # 目标行号
    ok = gv[rows] & src["nirs_valid"][tmap]  # 质量标记随目标移动
    t_idx, c_idx = np.nonzero(ok)  # 有效的（试验，通道）
    ids = np.stack([src["subject"][rows][t_idx], src["original_session"][rows][t_idx], src["trial_ordinal"][rows][t_idx], c_idx], axis=1)  # 稳定编号
    if ids_only:  # 只要编号
        return ids  # 返回
    Xs = X[rows][t_idx, c_idx]  # 输入 样本×6×20
    yt = src["YT"][tmap]  # （置换后的）目标 试验×72×100
    Ys = np.stack([yt[t_idx, c_idx], yt[t_idx, c_idx + 36]], axis=1)  # 目标 样本×2×100（HbO、HbR）
    return Xs, Ys, dd.xy[c_idx], ids  # 返回


def collect(ddict, plan, rng=None):
    """按训练清单 plan=[(被试, 'MA'或'MI', 行号数组)] 组织样本并按顺序合并。rng 不为空时做类内整次试验置换。
    返回 (样本四元组, 置换记录, 同一清单不置换时的有效编号)。"""
    parts, logs, formal_ids = [], [], []  # 样本、置换记录、正式编号
    for s, which, rows in plan:  # 按固定顺序
        rows = np.asarray(rows)  # 行号
        tmap = None  # 默认不置换
        if rng is not None:  # 打乱链
            tmap, lg = _perm_map(ddict[s].part(which)[0], rows, rng, s, which)  # 置换
            logs += lg  # 记录
            formal_ids.append(_samples(ddict[s], which, rows, None, ids_only=True))  # 同一清单不置换时的有效编号
        parts.append(_samples(ddict[s], which, rows, tmap))  # 样本
    cat = tuple(np.concatenate([p[k] for p in parts]) for k in range(4))  # 合并
    return cat, logs, (np.concatenate(formal_ids) if formal_ids else None)  # 返回


def _plan_sessions(ddict, plan):
    """训练清单覆盖的（被试，原始段号）集合，供隔离核对。"""
    out = set()  # 集合
    for s, w, rows in plan:  # 逐项
        src = ddict[s].part(w)[0]  # 来源
        out |= {(int(s), int(x)) for x in np.unique(src["original_session"][np.asarray(rows)])}  # 加入
    return sorted(out)  # 排序后返回


def _set_compare(formal_ids, shuf_ids, epochs, cfg):
    """正式与打乱两边的有效样本编号集合比较，以及两边的更新次数（第 6 节 R4-F 的记录要求）。"""
    f = set(map(tuple, formal_ids.tolist()))  # 正式编号集合
    s = set(map(tuple, shuf_ids.tolist()))  # 打乱编号集合
    b = cfg["batch_size_channel_trials"]  # 批大小
    return {"n_valid_formal": len(f), "n_valid_shuffled": len(s), "identical_sets": f == s,
            "only_formal": sorted(f - s), "only_shuffled": sorted(s - f),
            "updates_formal": epochs * math.ceil(len(f) / b), "updates_shuffled": epochs * math.ceil(len(s) / b)}  # 返回


class GeneratorBank:
    """按需训练并缓存生成器。chain 为 'formal'（正式）或 'shuf'（类别内打乱配对对照）。on_trained(模型, 常数, 记录) 用于保存。"""

    def __init__(self, ddict, cfg, chain="formal", on_trained=None):
        self.dd, self.cfg, self.chain, self.on_trained = ddict, cfg, chain, on_trained  # 数据、训练设置、链、回调
        self.models = {}  # 缓存：编号 → (模型, 常数, 记录)

    @staticmethod
    def seeds(outer, variant):
        """模型训练种子（两条链相同）与置换种子（只用于打乱链），DGEN-01 第 6 节。"""
        return 20261014 + 1000 * outer + 10 * variant, 77000000 + 1000 * outer + 10 * variant  # 返回

    def gid(self, *parts):
        """生成器编号：链/任务/被试/变体。"""
        return "/".join([self.chain] + [str(p) for p in parts])  # 例如 formal/T1/s01/final

    def _done(self, key, model, consts, rec):
        """缓存并回调保存。"""
        self.models[key] = (model, consts, rec)  # 缓存
        if self.on_trained is not None:  # 需要保存
            self.on_trained(model, consts, rec)  # 回调
        return self.models[key]  # 返回

    def t1(self, outer, train_subs, variant, key):
        """跨被试生成器：train_subs 的运动想象段预训练、心算段微调。"""
        if key in self.models:  # 已训练
            return self.models[key]  # 直接返回
        ms, ps = self.seeds(outer, variant)  # 种子
        rng = np.random.default_rng(ps) if self.chain == "shuf" else None  # 置换用的独立随机流（先预训练清单、后微调清单）
        pplan = [(s, "MI", _rows_of(self.dd[s], "MI")) for s in train_subs]  # 预训练清单
        fplan = [(s, "MA", _rows_of(self.dd[s], "MA")) for s in train_subs]  # 微调清单
        pre, lp, fp = collect(self.dd, pplan, rng)  # 预训练样本
        ft, lf, ff = collect(self.dd, fplan, rng)  # 微调样本
        model, consts, rec = GM.train_from_scratch(pre, ft, self.cfg, ms)  # 训练
        rec.update({"id": key, "chain": self.chain, "task": "T1", "outer": int(outer), "variant": int(variant),
                    "train_subjects": [int(s) for s in train_subs], "train_sessions": _plan_sessions(self.dd, pplan + fplan),
                    "model_seed": ms, "permutation_seed": ps if rng is not None else None,
                    "permutation_log": lp + lf if rng is not None else None, "constants": GM.constants_record(consts)})  # 记录
        if rng is not None:  # 打乱链：与同一清单的正式有效集合比较
            rec["vs_formal"] = {"pretrain": _set_compare(fp, pre[3], self.cfg["pretrain"]["epochs"], self.cfg),
                                "finetune": _set_compare(ff, ft[3], self.cfg["finetune"]["epochs"], self.cfg)}  # 记录
        return self._done(key, model, consts, rec)  # 缓存并保存

    def t2(self, outer, base, variant, key, own_plan):
        """被试内续训：从本链的基础生成器复制权重和常数，用本人数据续训。"""
        if key in self.models:  # 已训练
            return self.models[key]  # 直接返回
        ms, ps = self.seeds(outer, variant)  # 种子
        rng = np.random.default_rng(ps) if self.chain == "shuf" else None  # 打乱链的本人数据同样置换
        data, lg, fi = collect(self.dd, own_plan, rng)  # 续训样本
        bm, bc, brec = base  # 基础生成器
        model, consts, rec = GM.finetune_copy(bm, bc, data, self.cfg, ms, brec["id"])  # 续训
        rec.update({"id": key, "chain": self.chain, "task": "T2", "outer": int(outer), "variant": int(variant),
                    "train_sessions": _plan_sessions(self.dd, own_plan), "base_train_sessions": brec["train_sessions"],
                    "model_seed": ms, "permutation_seed": ps if rng is not None else None,
                    "permutation_log": lg if rng is not None else None, "constants": GM.constants_record(consts)})  # 记录
        if rng is not None:  # 打乱链
            rec["vs_formal"] = {"own_finetune": _set_compare(fi, data[3], self.cfg["t2_own_finetune"]["epochs"], self.cfg)}  # 记录
        return self._done(key, model, consts, rec)  # 缓存并保存


def generate_curves(dd, gen, rows):
    """用某个生成器为一名被试的若干心算试验生成曲线。返回 G: 试验×72×100（先 HbO 后 HbR，µmol/L）和生成通道有效性。"""
    model, consts, _ = gen  # 生成器
    X = dd.Xma[rows]  # 试验 × 36 × 6 × 20
    nt = len(rows)  # 试验数
    out = GM.generate(model, consts, X.reshape(nt * 36, 6, 20), np.tile(dd.xy, (nt, 1)))  # 生成 (试验×36)×2×100
    out = out.reshape(nt, 36, 2, 100)  # 变形
    return np.concatenate([out[:, :, 0], out[:, :, 1]], axis=1), dd.gv_ma[rows]  # 曲线与有效性


def generated_features(G, gv, params, template):
    """逐试验在生成曲线上计算 GEN_N1/2/3，并给出有效生成通道数。"""
    feats = [curve_features(G[i], gv[i], params, template) for i in range(len(G))]  # 逐试验
    res = {k: np.stack([f[k] for f in feats]) for k in ("GEN_N1", "GEN_N2", "GEN_N3")}  # 合并
    res["n_valid_gen"] = gv.sum(axis=1)  # 有效生成通道数
    return res  # 返回


def _check_alignment(abc_table, dd):
    """确认 ABC 特征表与 D 提取结果逐行对应（同一被试、段、试验、标签）。"""
    for k in ("subject", "original_session", "trial_ordinal", "label"):  # 逐个身份字段
        if not np.array_equal(np.asarray(abc_table[k]), np.asarray(dd.ma[k])):  # 不一致
            raise RuntimeError("ABC 特征表与 D 提取结果的行不对应：" + k)  # 停止


class DRunner:
    """组织 D 路线的评估。tables: {被试: ABC 特征表}；ddict: {被试: DData}。按外层折逐个处理，折结束后清掉该折的特征缓存。"""

    def __init__(self, tables, ddict, params, cfg, template, chain="formal", on_trained=None):
        self.tables, self.dd, self.params, self.cfg, self.template = tables, ddict, params, cfg, template  # 保存
        self.chain = chain  # 链
        self.bank = GeneratorBank(ddict, cfg, chain, on_trained)  # 生成器库
        self.cache = {}  # 生成特征缓存：（生成器编号，被试，段）→ 特征
        for s in tables:  # 核对行对应
            _check_alignment(tables[s], ddict[s])  # 断言

    def gen_table(self, gen, s, sessions=None):
        """某生成器为被试 s 生成后的 D 特征表（ABC 特征 + GEN_N1/2/3 + 有效生成通道数），可限定原始段号。"""
        rows = _rows_of(self.dd[s], "MA", sessions)  # 行号
        key = (gen[2]["id"], s, tuple(sessions) if sessions else None)  # 缓存键
        if key not in self.cache:  # 未计算
            G, gv = generate_curves(self.dd[s], gen, rows)  # 生成
            self.cache[key] = generated_features(G, gv, self.params, self.template)  # 特征
        t = dict(take_rows(self.tables[s], rows))  # ABC 特征（行顺序一致）
        t.update(self.cache[key])  # 加入生成特征
        return t  # 返回

    def _drop(self, prefix):
        """清掉某个前缀的生成器对应的特征缓存。"""
        for k in [k for k in self.cache if k[0].startswith(prefix)]:  # 逐个
            del self.cache[k]  # 删除

    # ---------- 跨被试 T1 ----------
    def t1_split(self, s):
        """外层留出 s：训练被试（排序）与固定的 4 组，与 ABC 的 select_c_t1 分法相同。"""
        train = sorted(k for k in self.tables if k != s)  # 训练被试
        if len(train) % 4:  # 必须能分成 4 组
            raise RuntimeError("训练被试数不能均分成 4 组")  # 停止
        return train, [[int(x) for x in g] for g in np.split(np.array(train), 4)]  # 顺序分 4 组

    def t1_final(self, s):
        """外层留出 s 的最终生成器（全部训练被试）。"""
        train, _ = self.t1_split(s)  # 训练被试
        return self.bank.t1(s, train, 0, self.bank.gid("T1", "s%02d" % s, "final"))  # 训练或取缓存

    def t1_excl(self, s, gi):
        """单组排除生成器：排除第 gi 组。"""
        train, groups = self.t1_split(s)  # 分组
        return self.bank.t1(s, [k for k in train if k not in groups[gi]], 1 + gi, self.bank.gid("T1", "s%02d" % s, "excl%d" % gi))  # 训练或取缓存

    def t1_pair(self, s, gi, hi):
        """双组排除生成器：同时排除第 gi、hi 组（只在线性 SVM 的内层验证中需要）。"""
        train, groups = self.t1_split(s)  # 分组
        a, b = sorted((gi, hi))  # 无序组对
        keep = [k for k in train if k not in groups[a] and k not in groups[b]]  # 14 人
        return self.bank.t1(s, keep, 10 + PAIRS.index((a, b)), self.bank.gid("T1", "s%02d" % s, "pair%d%d" % (a, b)))  # 训练或取缓存

    def t1_inner_tables(self, s, gi):
        """跨被试内层验证组 gi 时的表：训练组 h 的特征来自同时排除 gi、h 的生成器；验证组的特征来自排除 gi 的生成器。"""
        train, groups = self.t1_split(s)  # 分组
        gidx = {k: g for g, grp in enumerate(groups) for k in grp}  # 被试 → 组
        itr = concat_tables([self.gen_table(self.t1_pair(s, gi, gidx[k]), k) for k in train if gidx[k] != gi])  # 内层训练表
        va = {k: self.gen_table(self.t1_excl(s, gi), k) for k in groups[gi]}  # 每名验证被试的表
        return itr, va  # 返回

    def t1_fold(self, struct, s):
        """D 结构在外层折 s 的评估：训练特征来自单组排除生成器，测试特征来自最终生成器；内层严格排除。"""
        train, groups = self.t1_split(s)  # 分组
        gidx = {k: gi for gi, g in enumerate(groups) for k in g}  # 被试 → 组
        final = self.t1_final(s)  # 最终生成器
        src = {k: self.t1_excl(s, gidx[k]) for k in train}  # 每名训练被试的特征由哪个生成器生成
        tr = concat_tables([self.gen_table(src[k], k) for k in train])  # 训练表
        te = self.gen_table(final, s)  # 测试表

        def selector(st, _train, params):  # 内层选 C（线性 SVM）
            cands = params["models"]["SVM"]["C_candidates"]  # 候选
            means, detail = [], []  # 结果
            for c in cands:  # 逐个 C
                fm = []  # 每折平均
                for gi, g in enumerate(groups):  # 验证组 g
                    itr, vas = self.t1_inner_tables(s, gi)  # 内层训练表与验证表
                    fit = EV.Fitted(st, params, c).fit(itr)  # 拟合
                    ps = []  # 每名验证被试
                    for k in g:  # 逐名验证被试
                        va = vas[k]  # 验证表
                        p = fit.predict(va)  # 预测
                        ba = EV.all_trial_ba(va["label"], p["score"], p["accepted"])  # 全体试验口径
                        ps.append(ba); detail.append({"C": c, "fold": gi + 1, "validation_subject": int(k), "all_trial_BA": ba})  # 记录
                    fm.append(float(np.mean(ps)))  # 折内平均
                means.append(float(np.mean(fm)))  # 4 折平均
            return EV._pick_c(means, cands, params["splits"]["tie_tolerance"]), {"candidates": cands, "mean_scores": means, "detail": detail}  # 选 C

        r, m = EV._evaluate_fold(struct, self.params, tr, te, selector, "T1", int(s))  # 复用 ABC 的拟合、测试与记录
        for row in r:  # 逐试验补充 D 的字段
            row.update({"generator_id": final[2]["id"], "generator_chain": self.chain})  # 生成器编号与类型
        m["generators"] = {"train_features": {str(k): src[k][2]["id"] for k in train}, "test_features": final[2]["id"]}  # 特征来源（与实际使用的一致）
        return r, m  # 返回

    def run_t1(self, structs, fidelity_cb=None, progress=None, outer=None):
        """全部外层折。每折评估全部结构（生成器按需训练并缓存），可选地计算生成效果，然后清该折的特征缓存。返回 {结构编号: (逐试验, 模型)}。"""
        out = {st["id"]: ([], []) for st in structs}  # 结果
        for s in (sorted(self.tables) if outer is None else sorted(outer)):  # 逐名留出（outer 指定时只跑这些外层折，用于分组并行；数据仍是全部被试）
            for st in structs:  # 逐个结构
                r, m = self.t1_fold(st, s)  # 评估
                out[st["id"]][0].extend(r); out[st["id"]][1].append(m)  # 累积
            if fidelity_cb is not None:  # 生成效果（只用最终生成器、只在外层测试数据上）
                fidelity_cb("T1", s, self)  # 回调
            self._drop(self.bank.gid("T1", "s%02d" % s) + "/")  # 清掉该折的特征缓存
            if progress:  # 进度
                progress("T1", s)  # 回调
        return out  # 返回

    # ---------- 被试内 T2 ----------
    def t2_plan(self, s, name):
        """本人续训变体的序号与续训清单：MIonly、HO2、HO4、final（DGEN-01 7.2）。"""
        mi = (s, "MI", _rows_of(self.dd[s], "MI"))  # 本人运动想象段
        ma = lambda sess: (s, "MA", _rows_of(self.dd[s], "MA", [sess]))  # 本人某个心算段
        return {"MIonly": (20, [mi]), "HO2": (21, [mi, ma(4)]), "HO4": (22, [mi, ma(2)]), "final": (23, [mi, ma(2), ma(4)])}[name]  # 取

    def t2_variant(self, s, name):
        """被试 s 的本人续训变体。基础生成器是本链的 T1 最终生成器。"""
        v, plan = self.t2_plan(s, name)  # 序号与清单
        return self.bank.t2(s, self.t1_final(s), v, self.bank.gid("T2", "s%02d" % s, name), plan)  # 训练或取缓存

    def t2_inner_tables(self, s, tr_s, va_s):
        """被试内内层“tr_s 训、va_s 验”时的表：训练段特征来自仅运动想象变体；验证段特征来自留出该段的变体。"""
        itr = self.gen_table(self.t2_variant(s, "MIonly"), s, [tr_s])  # 内层训练表
        va = self.gen_table(self.t2_variant(s, "HO%d" % va_s), s, [va_s])  # 验证表
        return itr, va  # 返回

    def t2_fold(self, struct, s):
        """D 结构在被试 s 上的被试内评估：开发段特征来自留出该段的变体，测试段来自最终变体；内层训练段来自仅运动想象变体。"""
        sp = self.params["splits"]["T2_outer"]  # 冻结的段划分
        d1, d2 = sp["development_original_sessions"]  # 2、4
        ho = {d1: self.t2_variant(s, "HO%d" % d1), d2: self.t2_variant(s, "HO%d" % d2)}  # 留出各开发段的变体
        final = self.t2_variant(s, "final")  # 最终变体
        dev = concat_tables([self.gen_table(ho[d1], s, [d1]), self.gen_table(ho[d2], s, [d2])])  # 开发表
        te = self.gen_table(final, s, [sp["test_original_session"]])  # 测试表

        def selector(st, _dev, params):  # 内层选 C（线性 SVM）
            cands = params["models"]["SVM"]["C_candidates"]  # 候选
            means, detail = [], []  # 结果
            for c in cands:  # 逐个 C
                vals = []  # 两个方向
                for tr_s, va_s in ((d1, d2), (d2, d1)):  # 一训一验，再交换
                    itr, va = self.t2_inner_tables(s, tr_s, va_s)  # 内层训练表与验证表
                    p = EV.Fitted(st, params, c).fit(itr).predict(va)  # 拟合并预测
                    ba = EV.all_trial_ba(va["label"], p["score"], p["accepted"])  # 全体试验口径
                    vals.append(ba); detail.append({"C": c, "train_session": tr_s, "validation_session": va_s, "all_trial_BA": ba})  # 记录
                means.append(float(np.mean(vals)))  # 平均
            return EV._pick_c(means, cands, params["splits"]["tie_tolerance"]), {"candidates": cands, "mean_scores": means, "detail": detail}  # 选 C

        r, m = EV._evaluate_fold(struct, self.params, dev, te, selector, "T2", int(s))  # 复用 ABC 的拟合、测试与记录
        for row in r:  # 逐试验补充 D 的字段
            row.update({"generator_id": final[2]["id"], "generator_chain": self.chain})  # 生成器编号与类型
        m["generators"] = {"session%d" % d1: ho[d1][2]["id"], "session%d" % d2: ho[d2][2]["id"], "test": final[2]["id"]}  # 特征来源
        return r, m  # 返回

    def run_t2(self, structs, fidelity_cb=None, progress=None, outer=None):
        """全部被试的被试内评估。返回 {结构编号: (逐试验, 模型)}。"""
        out = {st["id"]: ([], []) for st in structs}  # 结果
        for s in (sorted(self.tables) if outer is None else sorted(outer)):  # 逐名被试（outer 指定时只跑这些被试）
            for st in structs:  # 逐个结构
                r, m = self.t2_fold(st, s)  # 评估
                out[st["id"]][0].extend(r); out[st["id"]][1].append(m)  # 累积
            if fidelity_cb is not None:  # 生成效果
                fidelity_cb("T2", s, self)  # 回调
            self._drop(self.bank.gid("T2", "s%02d" % s) + "/")  # 清掉该被试的特征缓存
            if progress:  # 进度
                progress("T2", s)  # 回调
        return out  # 返回

    def records(self):
        """全部已训练生成器的记录（不含权重本身）。"""
        return [rec for _, _, rec in self.bank.models.values()]  # 列表


D2_VS_C = ("D2-N1-FEAT-LDA", "C-E1-N1-FEAT-LDA")  # D2 与 C 的固定探索性比较：两组各自的参照结构（事先固定，不按测试成绩挑选）


def d2_vs_c(subject_rows, ref_rows, params, expected_subjects):
    """DGEN-01 10.4 要求报告的 D2 与 C 的比较：D2-N1-FEAT-LDA 减 C-E1-N1-FEAT-LDA，T1、T2 各一项，按同一被试配对，
    给出差值、重抽样区间和符号秩检验的原始 p 值。标为探索性，不做 Holm，不并入 D 的 6 项检验族。"""
    a, b = D2_VS_C  # 两个结构
    rows = list(subject_rows) + list(ref_rows)  # 合并
    expected = sorted(int(s) for s in expected_subjects)  # 应有的被试
    out = []  # 结果
    for task in ("T1", "T2"):  # 两个任务
        x = {int(m["subject"]): float(m["all_trial_BA"]) for m in rows if m["task"] == task and m["config_id"] == a}  # D2
        y = {int(m["subject"]): float(m["all_trial_BA"]) for m in rows if m["task"] == task and m["config_id"] == b}  # C
        item = {"task": task, "comparison": "D2-N1-FEAT-LDA_minus_C-E1-N1-FEAT-LDA", "status_of_inference": "exploratory",
                "in_D_family_of_6": False, "holm": "not_applied", "d_structure": a, "reference_structure": b}  # 身份
        if not x or not y:  # 一方缺失
            item["status"] = "missing"  # 记录
        elif sorted(x) != sorted(y):  # 被试不一致
            raise RuntimeError(f"{task} D2 与 C 的比较：两个结构的被试集合不一致，不能配对")  # 停止
        else:  # 配对
            subs = sorted(x)  # 被试
            item.update(MT.paired_test([x[k] for k in subs], [y[k] for k in subs], params))  # 差值、区间、原始 p
            item.update({"subjects": subs, "status": "computed", "complete_subject_set": subs == expected})  # 记录
        out.append(item)  # 加入
    return {"definition": "探索性比较（DGEN-01 10.4）：D2-N1-FEAT-LDA − C-E1-N1-FEAT-LDA，按被试配对；不做多重比较校正，不进入 D 的 6 项检验族",
            "expected_subjects": expected, "tests": out}  # 返回


def d_family(subject_rows, ref_rows, dparams, params, expected_subjects):
    """D 的预设检验族（DGEN-01 10.4）：每个任务 3 项按被试配对的比较，两个任务共 6 项，自成一族做 Holm 校正。
    subject_rows：D 的被试级指标；ref_rows：A-E1-LDA 与 B-N1-LDA 的被试级指标（来自 ABC 正式结果，或合成模式下当场计算）。
    只有 6 项齐全、被试集合都等于 expected_subjects 时才给出校正结论。"""
    d1, d2, d3 = dparams["statistics"]["D_reference_structures"]  # D1-N1-LDA、D2-N1-FEAT-LDA、D3-E1-N1-FEAT-LDA
    pairs = [("D3ref_minus_A-E1-LDA", d3, "A-E1-LDA"), ("D2ref_minus_B-N1-LDA", d2, "B-N1-LDA"), ("D1ref_minus_B-N1-LDA", d1, "B-N1-LDA")]  # 固定的 3 项
    expected = sorted(int(s) for s in expected_subjects)  # 应有的被试
    rows = list(subject_rows) + list(ref_rows)  # 合并

    def per_subject(task, cid):  # {被试: 全体试验平衡准确率}
        return {int(m["subject"]): float(m["all_trial_BA"]) for m in rows if m["task"] == task and m["config_id"] == cid}  # 字典

    tests, complete = [], True  # 结果、是否完整
    for task in ("T1", "T2"):  # 两个任务
        for name, a, b in pairs:  # 3 项
            x, y = per_subject(task, a), per_subject(task, b)  # 两方
            item = {"task": task, "comparison": name, "d_structure": a, "reference_structure": b}  # 身份
            if not x or not y:  # 一方缺失
                item["status"] = "missing"; complete = False  # 记录
            elif sorted(x) != sorted(y):  # 被试不一致
                raise RuntimeError(f"{task} {name}：两个结构的被试集合不一致，不能配对")  # 停止
            else:  # 配对
                subs = sorted(x)  # 被试
                item.update(MT.paired_test([x[k] for k in subs], [y[k] for k in subs], params))  # 配对比较
                item.update({"subjects": subs, "status": "computed"})  # 记录
                if subs != expected:  # 被试不完整
                    complete = False  # 不能作为正式结论
            tests.append(item)  # 加入
    if complete:  # 6 项齐全
        adj, rej = MT.holm([t["p_value"] for t in tests])  # Holm
        for t, a, r in zip(tests, adj, rej):  # 写回
            t.update({"p_holm_family_of_6": a, "reject_at_0.05": r})  # 记录
    return {"family_status": "complete_family_of_6" if complete else "incomplete_raw_only_pending_merge",
            "family_definition": "T1/T2 × (D3ref−A-E1-LDA, D2ref−B-N1-LDA, D1ref−B-N1-LDA), Holm over 6；与 ABC 的 4 项族各自控制本族错误率",
            "expected_subjects": expected, "tests": tests}  # 返回
