"""生成信号效果的验证（DGEN-01 v1.2 第 9 节）：只在外层测试数据上、只用最终生成器计算，不用于任何选择。
三种方法（网络、平均曲线、岭回归）用同一个共同有效集合和同一套汇总方式。缺失记 NA，不记 0，每一级保存有效计数。"""
import numpy as np  # 数值计算
from . import nirs as nirsmod  # 与特征相同的斜率代码
from . import metrics as MT  # 被试级汇总（均值、重抽样区间）
from .dgen_eval import _samples  # 与生成器训练相同的样本组织

MIN_VAR = 1e-12  # 方差与分母的下限
METHODS = ("network", "mean_curve", "ridge")  # 三种方法


def pearson(a, b):
    """100 点上的 Pearson 相关；任一序列总体方差不大于 1e−12 时返回 NaN。"""
    va, vb = a.var(), b.var()  # 总体方差
    if not (va > MIN_VAR and vb > MIN_VAR):  # 方差过小（或非有限）
        return np.nan  # 缺失
    return float(((a - a.mean()) * (b - b.mean())).mean() / np.sqrt(va * vb))  # 相关


def feature_r(a, b, min_n=5):
    """试验之间的 Pearson 相关；有效试验少于 min_n 或任一方为常数时返回 (NaN, 原因)。"""
    if len(a) < min_n:  # 试验太少
        return np.nan, "有效试验少于%d次" % min_n  # 缺失
    if np.ptp(a) == 0 or np.ptp(b) == 0:  # 一方为常数
        return np.nan, "一方为常数"  # 缺失
    return float(np.corrcoef(a, b)[0, 1]), ""  # 相关


def n1_of(C):
    """N1 的均值与斜率（与特征代码相同的算式）。C: 试验×72×100 → 试验×72×2。"""
    mean = C.mean(axis=2)  # 任务窗均值
    slope = np.stack([nirsmod._slope(C[i].T, 10.0) for i in range(len(C))])  # 斜率（每秒），与 nirs_trial 共用同一函数
    return np.stack([mean, slope], axis=2)  # 合并


def mean_curve(parts):
    """平均曲线对比方法：parts=[(YT 试验×72×100, nirs_valid 试验×36)]，只含训练清单里的心算段。
    返回 72×100 的曲线（未缩放、未裁剪，µmol/L）和每个血红蛋白通道的有效试验数。"""
    s, n = np.zeros((72, 100)), np.zeros(72)  # 累加和、计数
    for YT, nv in parts:  # 逐份
        vh = np.concatenate([nv, nv], axis=1)  # 试验×72 的有效性
        s += np.where(vh[:, :, None], YT, 0.0).sum(axis=0)  # 只加有效的
        n += vh.sum(axis=0)  # 计数
    return np.where(n[:, None] > 0, s / np.maximum(n, 1)[:, None], np.nan), n.astype(int)  # 没有有效试验的通道记 NaN


class RidgeComparator:
    """岭回归对比方法：36 个通道共用一个模型；输入为与网络相同的标准化并裁剪后的 120 个包络值 + 2 个坐标 + 不受惩罚的截距；
    输出为 200 个缩放并裁剪后的目标值；正则系数固定 100，只惩罚权重；常数与对应的最终生成器相同。"""

    def __init__(self, consts, lam):
        self.c, self.lam = consts, float(lam)  # 常数、正则系数

    def _design(self, X, xy):
        """设计矩阵：标准化并裁剪的输入（与 dgen_model.prepare 相同的算式，float64）+ 坐标 + 截距。"""
        xs = np.clip((X - self.c["in_mean"][None, :, None]) / self.c["in_std"][None, :, None], -5, 5).reshape(len(X), -1)  # 120 个值
        return np.concatenate([xs, xy, np.ones((len(X), 1))], axis=1)  # 123 列

    def fit(self, sample_iter):
        """sample_iter 逐份给出 (X, Y, xy)，按份累加正规方程，一次求解。"""
        A, B, n = np.zeros((123, 123)), np.zeros((123, 200)), 0  # 正规方程、样本数
        for X, Y, xy in sample_iter:  # 逐份
            D = self._design(X, xy)  # 设计矩阵
            T = np.clip(Y / self.c["y_std"][None, :, None], -5, 5).reshape(len(Y), -1)  # 缩放并裁剪的目标
            A += D.T @ D; B += D.T @ T; n += len(X)  # 累加
        P = self.lam * np.eye(123)  # 惩罚
        P[-1, -1] = 0.0  # 截距不惩罚
        self.beta = np.linalg.solve(A + P, B)  # 求解
        self.n_samples = n  # 训练样本数
        return self  # 返回自身

    def predict(self, X, xy):
        """预测并乘回目标标准差：样本×2×100，µmol/L。"""
        return (self._design(X, xy) @ self.beta).reshape(len(X), 2, 100) * self.c["y_std"][None, :, None]  # 返回


def ridge_samples(ddict, plan):
    """按训练清单逐份给出岭回归的训练样本（与生成器的有效样本规则相同，不置换）。"""
    for s, which, rows in plan:  # 逐份
        X, Y, xy, _ = _samples(ddict[s], which, rows)  # 样本
        yield X, Y, xy  # 给出


def channel_rows(task, subject, curves, T, common, labels, mc, phys_names):
    """一名测试被试的逐（通道、色团、方法）指标。curves: {方法: 试验×72×100}；T: 真实目标；common: 试验×72 共同有效集合。"""
    rows = []  # 结果
    n1_real = n1_of(np.where(common[:, :, None], T, 0.0))  # 真实曲线的 N1（无效处先置 0，只取有效处）
    n1_m = {m: n1_of(C) for m, C in curves.items()}  # 各方法的 N1
    for h in range(72):  # 逐个血红蛋白通道
        V = np.flatnonzero(common[:, h])  # 共同有效的试验
        chrom, ch = ("HbO" if h < 36 else "HbR"), h % 36  # 色团与物理通道
        if len(V) >= 2:  # 至少 2 次
            Dn = float(T[V, h, :].std())  # 分母：该被试、通道、色团全部共同有效试验的真实样本合并后的总体标准差
            d_reason = "" if Dn > MIN_VAR else "分母不大于1e-12"  # 原因
        else:  # 太少
            Dn, d_reason = np.nan, "共同有效试验少于2次"  # 缺失
        d_ok = d_reason == ""  # 分母是否可用
        n_cls = {"n_common_MA": int((labels[V] == 1).sum()), "n_common_BL": int((labels[V] == 0).sum())}  # 类别内相关所依据的两类共同有效试验数
        mc_ok = bool(np.isfinite(mc[h]).all())  # 平均曲线是否可用（训练清单里该通道至少有一次有效试验）
        for m, C in curves.items():  # 逐个方法
            if not mc_ok and m == "mean_curve":  # 平均曲线不可用时，该方法的全部指标缺失
                row = {"task": task, "subject": int(subject), "physical_channel": ch, "channel_name": phys_names[ch], "chromophore": chrom,
                       "method": m, "n_common_trials": int(len(V)), **n_cls, "nrmse_denominator": Dn}  # 身份与计数
                for name in ("r", "nrmse", "r_res"):  # 三个波形指标
                    row.update({name + "_median": np.nan, name + "_n_valid_trials": 0, name + "_na_reason": "平均曲线不可用"})  # 缺失
                for fname in ("N1_mean", "N1_slope"):  # 两个特征
                    row.update({"featr_" + fname: np.nan, "featr_" + fname + "_na_reason": "平均曲线不可用",
                                "featr_within_" + fname: np.nan, "featr_within_" + fname + "_na_reason": "平均曲线不可用"})  # 缺失
                rows.append(row)  # 加入
                continue  # 下一个方法
            r = [pearson(C[i, h], T[i, h]) for i in V]  # 相关
            e = [float(np.sqrt(((C[i, h] - T[i, h]) ** 2).mean()) / Dn) if d_ok else np.nan for i in V]  # 归一化误差
            rr = [pearson(C[i, h] - mc[h], T[i, h] - mc[h]) if mc_ok else np.nan for i in V]  # 去平均曲线后的相关（平均曲线不可用时缺失）
            row = {"task": task, "subject": int(subject), "physical_channel": ch, "channel_name": phys_names[ch], "chromophore": chrom,
                   "method": m, "n_common_trials": int(len(V)), **n_cls, "nrmse_denominator": Dn}  # 身份与计数
            for name, vals, why in (("r", r, "曲线方差不大于1e-12"), ("nrmse", e, d_reason),
                                    ("r_res", rr, "去平均后方差不大于1e-12" if mc_ok else "平均曲线不可用")):  # 三个波形指标
                v = np.asarray(vals, dtype=np.float64)  # 数组
                ok = np.isfinite(v)  # 可用的试验
                row[name + "_median"] = float(np.median(v[ok])) if ok.any() else np.nan  # 试验间中位数
                row[name + "_n_valid_trials"] = int(ok.sum())  # 有效计数
                row[name + "_na_reason"] = "" if ok.any() else ("无共同有效试验" if len(V) == 0 else why)  # 原因
            for fi, fname in enumerate(("N1_mean", "N1_slope")):  # 两个特征
                a, b = n1_m[m][V, h, fi], n1_real[V, h, fi]  # 生成值与真实值
                row["featr_" + fname], row["featr_" + fname + "_na_reason"] = feature_r(a, b)  # 试验间相关
                rc = []  # 类别内
                for lab in (1, 0):  # 心算、静息
                    sel = V[labels[V] == lab]  # 该类的共同有效试验
                    rc.append(feature_r(n1_m[m][sel, h, fi], n1_real[sel, h, fi]))  # 相关
                both = all(np.isfinite(x[0]) for x in rc)  # 两类都可用
                row["featr_within_" + fname] = float(np.mean([x[0] for x in rc])) if both else np.nan  # 两类平均
                row["featr_within_" + fname + "_na_reason"] = "" if both else "；".join("%s:%s" % (n, x[1]) for n, x in zip(("MA", "BL"), rc) if not np.isfinite(x[0]))  # 原因
            rows.append(row)  # 加入
    return rows  # 返回


def class_curves(task, subject, curves, T, common, labels):
    """一名测试被试按类别的平均曲线（网络与真实）与任务窗均值（头皮分布），只用共同有效集合。"""
    out_c, out_t = [], []  # 曲线、头皮分布
    for lab, cname in ((1, "MA"), (0, "BL")):  # 两类
        tr = labels == lab  # 该类试验
        for chrom, hs in (("HbO", range(36)), ("HbR", range(36, 72))):  # 两种色团
            for src, C in (("real", T), ("network", curves["network"])):  # 真实与网络
                m = common[tr][:, list(hs)]  # 有效性 试验×36
                vals = C[tr][:, list(hs)]  # 曲线 试验×36×100
                n = int(m.sum())  # 有效（试验，通道）数
                avg = (np.where(m[:, :, None], vals, 0.0).sum(axis=(0, 1)) / n) if n else np.full(100, np.nan)  # 平均曲线
                out_c.append({"task": task, "subject": int(subject), "class": cname, "chromophore": chrom, "source": src, "n_pairs": n,
                              **{"t%03d" % k: float(avg[k]) for k in range(100)}})  # 100 个时间点
                for j, h in enumerate(hs):  # 逐通道的任务窗均值
                    mm = m[:, j]  # 该通道有效的试验
                    out_t.append({"task": task, "subject": int(subject), "class": cname, "chromophore": chrom, "source": src,
                                  "physical_channel": h % 36, "n_trials": int(mm.sum()),
                                  "task_window_mean": float(vals[mm, j].mean()) if mm.any() else np.nan})  # 记录
    return out_c, out_t  # 返回


def aggregate(rows, params):
    """两级汇总。波形：试验中位数（已在逐行里）→ 通道中位数（每被试、色团、方法）→ 被试均值与重抽样区间。
    特征：通道中位数（每被试、色团、方法、特征）→ 被试均值与区间。返回（被试级表，总体表）。"""
    metrics = ["r_median", "nrmse_median", "r_res_median", "featr_N1_mean", "featr_N1_slope", "featr_within_N1_mean", "featr_within_N1_slope"]  # 汇总的量
    keys = sorted({(r["task"], r["subject"], r["chromophore"], r["method"]) for r in rows})  # 被试级分组
    subj = []  # 被试级
    for task, s, chrom, m in keys:  # 逐组
        grp = [r for r in rows if (r["task"], r["subject"], r["chromophore"], r["method"]) == (task, s, chrom, m)]  # 该组的通道
        row = {"task": task, "subject": s, "chromophore": chrom, "method": m}  # 身份
        for q in metrics:  # 逐个量
            v = np.array([g[q] for g in grp], dtype=np.float64)  # 各通道的值
            ok = np.isfinite(v)  # 可用通道
            row[q] = float(np.median(v[ok])) if ok.any() else np.nan  # 通道中位数
            row[q + "_n_channels"] = int(ok.sum())  # 有效通道数
        subj.append(row)  # 加入
    overall = []  # 总体
    for task, chrom, m in sorted({(r["task"], r["chromophore"], r["method"]) for r in subj}):  # 逐组
        grp = [r for r in subj if (r["task"], r["chromophore"], r["method"]) == (task, chrom, m)]  # 各被试
        for q in metrics:  # 逐个量
            sm = MT.summarize([g[q] for g in grp], params)  # 均值、区间、有效人数（缺失的被试不参与并计数）
            sm.update({"task": task, "chromophore": chrom, "method": m, "metric": q})  # 身份
            overall.append(sm)  # 加入
    return subj, overall  # 返回


def grand_curves(curve_rows):
    """把各被试的类别平均曲线再在被试之间平均（每名被试等权，只用有值的被试）。"""
    out = []  # 结果
    for key in sorted({(r["task"], r["class"], r["chromophore"], r["source"]) for r in curve_rows}):  # 逐组
        grp = [r for r in curve_rows if (r["task"], r["class"], r["chromophore"], r["source"]) == key]  # 各被试
        M = np.array([[g["t%03d" % k] for k in range(100)] for g in grp])  # 被试×100
        ok = np.isfinite(M).all(axis=1)  # 有值的被试
        avg = M[ok].mean(axis=0) if ok.any() else np.full(100, np.nan)  # 平均
        out.append({"task": key[0], "class": key[1], "chromophore": key[2], "source": key[3], "n_subjects": int(ok.sum()),
                    **{"t%03d" % k: float(avg[k]) for k in range(100)}})  # 记录
    return out  # 返回


def plot_figures(grand, topo_rows, xy, out_dir):
    """画两类图：按类别的总平均曲线（生成与真实），任务窗均值的头皮分布。matplotlib 不可用时跳过并返回原因。"""
    try:
        import matplotlib  # 画图库
        matplotlib.use("Agg")  # 不弹窗
        import matplotlib.pyplot as plt  # 画图
    except Exception as exc:  # 没装
        return "未画图：" + str(exc)  # 原因
    import os  # 路径
    t = np.arange(100) / 10.0  # 时间轴（秒）
    for task in sorted({g["task"] for g in grand}):  # 逐任务
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))  # HbO、HbR 两幅
        for ax, chrom in zip(axes, ("HbO", "HbR")):  # 逐色团
            for g in grand:  # 逐条曲线
                if g["task"] == task and g["chromophore"] == chrom:  # 匹配
                    ax.plot(t, [g["t%03d" % k] for k in range(100)], ("-" if g["source"] == "real" else "--"),
                            color=("C3" if g["class"] == "MA" else "C0"), label="%s %s" % (g["class"], g["source"]))  # 画线
            ax.set_title("%s %s" % (task, chrom)); ax.set_xlabel("s"); ax.set_ylabel("umol/L"); ax.legend(fontsize=7)  # 标注
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "class_average_curves_%s.png" % task), dpi=120); plt.close(fig)  # 保存
        fig, axes = plt.subplots(2, 4, figsize=(14, 6))  # 2 色团 × (MA、BL) × (真实、网络)
        for i, chrom in enumerate(("HbO", "HbR")):  # 逐色团
            for j, (cname, src) in enumerate([(c, s) for c in ("MA", "BL") for s in ("real", "network")]):  # 逐组合
                vals = np.full(36, np.nan)  # 每通道的值
                for c in range(36):  # 逐通道：被试之间平均
                    v = [r["task_window_mean"] for r in topo_rows if r["task"] == task and r["chromophore"] == chrom and r["class"] == cname
                         and r["source"] == src and r["physical_channel"] == c and np.isfinite(r["task_window_mean"])]  # 各被试
                    vals[c] = np.mean(v) if v else np.nan  # 平均
                ax = axes[i, j]  # 子图
                sc = ax.scatter(xy[:, 0], xy[:, 1], c=vals, cmap="RdBu_r", s=80)  # 按坐标着色
                fig.colorbar(sc, ax=ax); ax.set_title("%s %s %s" % (chrom, cname, src), fontsize=9); ax.set_xticks([]); ax.set_yticks([])  # 标注
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "task_window_topography_%s.png" % task), dpi=120); plt.close(fig)  # 保存
    return ""  # 成功
