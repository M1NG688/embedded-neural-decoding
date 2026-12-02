"""ABC 流水线的自检。全部用合成数据或手工构造的小数组，不在真实数据上训练任何模型。
加 --real-smoke 时另做一项真实数据的只读检查：只读取和提取特征，不拟合模型、不计算分类结果。
每一项检查输出一行：✓ 或 ✗，后面是结论和证据。有任何一项 ✗ 时以非零状态退出。"""
import argparse  # 命令行参数
import copy  # 深复制表，做“改动测试数据”的对比
import hashlib  # 比较权重是否逐位相同
import os  # 路径
import sys  # 退出码
import numpy as np  # 数值计算
from scipy import signal  # 滤波器核对

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 找到同目录的 mlpipe 包
from mlpipe import params as P, filters, eeg as E, nirs as N, featuretable as FT, structures as S, evaluate as EV  # 各模块
from mlpipe import metrics as M, synthetic as SY, data_io  # 指标、合成数据、读取
from mlpipe.models import Head, ModelFailure  # 分类头与失败类型

RESULTS = []  # 收集每一项检查的结果


def check(name, cond, evidence=""):
    """记录并打印一项检查。"""
    ok = bool(cond)  # 是否通过
    RESULTS.append(ok)  # 记入结果
    print(("  ✓ " if ok else "  ✗ ") + name + (("｜" + str(evidence)) if evidence != "" else ""), flush=True)  # 输出一行


def weights_digest(models):
    """把一组模型记录里的全部权重、偏置、填补值和选定的 C 做成一个哈希，用来判断是否逐位相同。"""
    h = hashlib.sha256()  # 新建哈希
    for m in models:  # 逐个外层折
        h.update(repr(m["chosen_C"]).encode())  # 选定的 C
        h.update(repr(m["inner"]["mean_scores"] if m["inner"] else None).encode())  # 内层评分
        for name in sorted(m["heads"]):  # 逐个头
            hd = m["heads"][name]  # 该头的参数
            for key in ("weights", "fill", "mean", "scale"):  # 四组数组
                h.update(np.asarray(hd[key], dtype=np.float64).tobytes())  # 逐位计入
            h.update(np.float64(hd["bias"]).tobytes())  # 偏置
    return h.hexdigest()  # 返回哈希


def mini_nirs_pre(filt, fs=10.0):
    """手工构造一个 fNIRS 预处理结果，绕过转换和滤波，用来单独检验特征公式。"""
    m = filt.shape[0]  # 样本数
    rng = np.random.default_rng(1)  # 固定种子
    return {"raw": rng.uniform(0.2, 0.4, size=(m, 72)), "filt": filt, "invalid_from": np.full(36, m), "fs": fs, "i0": np.ones(72)}  # 打包


def main():
    ap = argparse.ArgumentParser()  # 命令行
    ap.add_argument("--real-smoke", action="store_true", help="另做真实数据的只读检查（不训练）")  # 可选
    args = ap.parse_args()  # 解析
    params = P.load_params()  # 读取并核对冻结参数

    print("一、冻结参数与候选结构")  # ---------------------------------------------------------------
    check("参数文件哈希与冻结登记一致", params["_sha256"] == P.FROZEN_PARAM_SHA256, params["_sha256"][:16])
    e1 = params["eeg"]["E1"]  # E1 设置
    check("E1 每个频带为四阶高通串联四阶低通（F01 第 4 条）", e1["per_band_highpass_order"] == 4 and e1["per_band_lowpass_order"] == 4)
    structs, abc_sha = S.load_structures()  # 34 + 5（核对清单哈希、编号唯一、组合合法）
    grp = {g: sum(1 for s in structs if s["group"] == g) for g in ("A", "B", "C", "CONTROL")}  # 各组数量
    check("结构数量：A 4、B 6、C 24，另加 5 个对照", grp == {"A": 4, "B": 6, "C": 24, "CONTROL": 5}, grp)
    check("决策层融合的结构都有脑电和 fNIRS 两个分支", all(len(s["branches"]) == 2 for s in structs if s["fusion"] == "DEC"))
    by_id = {s["id"]: s for s in structs}  # 按编号查
    check("三个确认性参照结构都在清单里", all(c in by_id for c in params["statistics"]["confirmatory_references"]),
          params["statistics"]["confirmatory_references"])

    print("二、滤波器")  # -------------------------------------------------------------------------
    fs = 200.0  # 脑电采样率
    theta = filters.band_stages(fs, 4, 8, 4, 4)  # θ 频带
    g2, g6 = filters.stage_gain(theta, 2.0, fs), filters.stage_gain(theta, 6.0, fs)  # 2 Hz 和 6 Hz 的增益
    check("θ 频带在 2 Hz 的增益约 0.062（与员工6号的核算 0.06213 一致）", abs(g2 - 0.06213) < 2e-4, f"{g2:.5f}")
    check("θ 频带在 6 Hz（通带内）增益大于 0.9", g6 > 0.9, f"{g6:.3f}")
    check("每个频带共 4 个二阶节", sum(st.shape[0] for st in theta) == 4)
    base = filters.eeg_base_stages(fs, params["eeg"])  # 高通、陷波、低通
    check("基础滤波依次为：1 Hz 二阶高通、50 Hz 陷波、40 Hz 四阶低通", [st.shape[0] for st in base] == [1, 1, 2],
          f"50Hz增益 {filters.stage_gain(base, 50.0, fs):.2e}，10Hz增益 {filters.stage_gain(base, 10.0, fs):.3f}")
    const = np.full((2000, 3), 3.0)  # 恒定输入（直流偏置）
    out = filters.run_cascade(const, base)  # 稳态初始化后的输出
    check("恒定输入经稳态初始化后，输出从第一个样本起就接近 0（没有启动假信号）", np.max(np.abs(out)) < 1e-9, f"最大 {np.max(np.abs(out)):.1e}")
    rng = np.random.default_rng(0)  # 固定种子
    x = rng.normal(0, 5, size=(6000, 4))  # 随机脑电
    x2 = x.copy()  # 复制
    x2[4000:] += rng.normal(0, 50, size=(2000, 4))  # 只改动第 4000 个样本之后
    y1, y2 = filters.run_cascade(x, base + theta), filters.run_cascade(x2, base + theta)  # 两次滤波
    check("因果性（脑电）：改动某时刻之后的输入，之前的输出逐位不变", np.array_equal(y1[:4000], y2[:4000]) and not np.array_equal(y1[4000:], y2[4000:]))
    t2hz = np.arange(12000) / fs  # 60 秒时间轴
    x2hz = np.zeros((12000, 32)); x2hz[:, 0] = np.sin(2 * np.pi * 2.0 * t2hz)  # 第 0 个通道放一个幅度为 1 的 2 Hz 正弦
    amp_out = float(np.sqrt(2 * np.mean(E.preprocess_eeg(x2hz, fs, params)["bands"][0][4000:, 0] ** 2)))  # 实际流水线 θ 频带输出的幅度（取稳定后的 40 秒）
    exp4 = filters.stage_gain(base, 2.0, fs) * filters.stage_gain(filters.band_stages(fs, 4, 8, 4, 4), 2.0, fs)  # 按四阶设计应有的幅度
    exp2 = filters.stage_gain(base, 2.0, fs) * filters.stage_gain(filters.band_stages(fs, 4, 8, 2, 2), 2.0, fs)  # 若误用二阶会得到的幅度
    check("实际流水线里的 θ 频带对 2 Hz 输入的衰减与四阶设计一致（确认代码真正用的是冻结的阶数）", abs(amp_out / exp4 - 1) < 0.02,
          f"实测 {amp_out:.5f}，四阶设计 {exp4:.5f}，二阶会是 {exp2:.5f}")

    print("三、fNIRS：转换、单位、锁存、起点")  # ---------------------------------------------------
    m = 1200  # 120 秒
    i0 = np.full(72, 0.3)  # 参考光强
    od760 = 2.302585093 * 3.0 * 6.0 * 586.0 * 1e-6  # 手算：HbO 增加 1 微摩尔每升时 760 nm 的光密度变化
    od850 = 2.302585093 * 3.0 * 6.0 * 1058.0 * 1e-6  # 手算：同样条件下 850 nm 的光密度变化
    inten = np.tile(i0, (m, 1))  # 先全部等于参考光强
    inten[200:, 0] = 0.3 * np.exp(-od760)  # 第 20 秒起，通道 0 的 760 nm 按 HbO=1 变化
    inten[200:, 36] = 0.3 * np.exp(-od850)  # 通道 0 的 850 nm 同步变化
    pre = N.preprocess_nirs(inten, 10.0, params)  # 走正式的转换和低通
    check("单位与双波长映射：手算的光密度变化经代码解回 HbO=1、HbR=0 微摩尔每升",
          abs(pre["filt"][-1, 0] - 1.0) < 1e-6 and abs(pre["filt"][-1, 36]) < 1e-6,
          f"HbO {pre['filt'][-1, 0]:.8f}，HbR {pre['filt'][-1, 36]:.2e}")
    check("未受影响的通道保持为 0", np.max(np.abs(pre["filt"][10:, 1])) < 1e-12)
    check("前 10 个浓度位置为“未初始化”，第 11 个样本起才有值", np.isnan(pre["filt"][:10]).all() and np.isfinite(pre["filt"][10:]).all())
    inten_neg = inten.copy()  # 复制
    inten_neg[500, 5] = -0.002  # 通道 5 的 760 nm 在第 50 秒出现负值
    pre_neg = N.preprocess_nirs(inten_neg, 10.0, params)  # 重新处理
    check("负光强：该物理通道从出现负值的样本起锁存到本段结束", pre_neg["invalid_from"][5] == 500 and (pre_neg["invalid_from"][np.arange(36) != 5] == m).all())
    check("锁存后两种色团都记为缺失，不取绝对值恢复", np.isnan(pre_neg["filt"][500:, 5]).all() and np.isnan(pre_neg["filt"][500:, 41]).all())
    check("锁存前的数值与没有负值时逐位相同；其他通道全程逐位相同",
          np.array_equal(pre_neg["filt"][10:500, 5], pre["filt"][10:500, 5]) and np.array_equal(pre_neg["filt"][10:, 0], pre["filt"][10:, 0]))
    tmpl = N.hrf_template(10.0, params)  # N3 模板
    inten_nn = inten + rng.normal(0, 1e-4, size=inten.shape)  # 加微小噪声：完全恒定的光强会被平线规则判为无效，与这里要检验的锁存规则混在一起
    inten_nn[500, 5] = -0.002  # 同样在第 50 秒放一个负值
    pre_nn = N.preprocess_nirs(inten_nn, 10.0, params)  # 重新处理
    t_early = N.nirs_trial(pre_nn, 30000.0, params, tmpl)  # 任务窗 30–40 秒，在锁存之前结束
    t_late = N.nirs_trial(pre_nn, 45000.0, params, tmpl)  # 任务窗 45–55 秒，碰到锁存时刻
    check("完全恒定的光强会被平线规则判为无效（这是规则本身的行为，所以上面的检验要另加噪声）",
          not N.nirs_trial(pre_neg, 30000.0, params, tmpl)["valid"].any())
    check("锁存之前结束的试验该通道有效；任务窗碰到锁存时刻的试验该通道无效且特征缺失",
          bool(t_early["valid"][5]) and not bool(t_late["valid"][5]) and np.isnan(t_late["N1"][5]).all() and np.isnan(t_late["N1"][41]).all())
    inten_c = inten.copy()  # 复制
    inten_c[900:] += rng.normal(0, 1e-3, size=(300, 72))  # 只改动第 90 秒之后
    pre_c = N.preprocess_nirs(inten_c, 10.0, params)  # 重新处理
    check("因果性（fNIRS）：改动某时刻之后的光强，之前的浓度逐位不变", np.array_equal(pre_c["filt"][10:900], pre["filt"][10:900]))
    inten_f = inten + rng.normal(0, 1e-4, size=inten.shape)  # 加一点噪声，避免本来就是平线
    inten_f[450:550, 43] = 0.25  # 通道 7 的 850 nm 在 45–55 秒完全不变
    t_flat = N.nirs_trial(N.preprocess_nirs(inten_f, 10.0, params), 45000.0, params, tmpl)  # 任务窗正好是这一段
    check("平线规则：任一波长在任务窗内逐点相等，该物理通道在本次试验无效，其他通道不受影响",
          not bool(t_flat["valid"][7]) and int(t_flat["valid"].sum()) == 35)

    print("四、窗口与取样规则")  # -------------------------------------------------------------------
    check("取样规则 ceil(t×fs/1000−1e−9)：30000 毫秒@200Hz→6000；81280 毫秒@10Hz→813；81200 毫秒@10Hz→812",
          (E.onset_index(30000, 200), E.onset_index(81280, 10), E.onset_index(81200, 10)) == (6000, 813, 812))
    xe = rng.normal(0, 5, size=(12000, 32))  # 60 秒脑电
    pre_e = E.preprocess_eeg(xe, 200.0, params)  # 预处理
    tr0 = E.eeg_trial(pre_e, 30000.0, params)  # 任务开始在第 30 秒，n0=6000
    xa, xb = xe.copy(), xe.copy()  # 两份副本
    xa[8000, :] += 100.0  # 改动任务窗结束后的第一个样本（n0+2000）
    xb[7999, :] += 100.0  # 改动任务窗内最后一个样本（n0+1999）
    tra, trb = E.eeg_trial(E.preprocess_eeg(xa, 200.0, params), 30000.0, params), E.eeg_trial(E.preprocess_eeg(xb, 200.0, params), 30000.0, params)
    check("脑电任务窗为半开区间 [n0, n0+2000)：改动第 n0+2000 个样本不影响特征，改动第 n0+1999 个样本会影响",
          np.array_equal(tr0["E1"], tra["E1"]) and np.array_equal(tr0["E2"], tra["E2"]) and not np.array_equal(tr0["E2"], trb["E2"]))
    filt = np.zeros((600, 72))  # 手工构造的浓度
    filt[250:280, :] = 5.0  # 只在参考窗 [m0−50, m0−20) 内为 5（m0=300）
    filt[300:400, :] = 7.0  # 只在任务窗 [m0, m0+100) 内为 7
    tn = N.nirs_trial(mini_nirs_pre(filt), 30000.0, params, tmpl)  # m0=300
    check("fNIRS 参考窗 30 点、任务窗 100 点：参考窗均值 5、任务窗均值 7，校正后均值为 2、斜率为 0",
          np.allclose(tn["N1"][:, 0], 2.0) and np.allclose(tn["N1"][:, 1], 0.0) and np.allclose(tn["REF_N"][:, 0], 5.0))

    print("五、特征公式")  # -------------------------------------------------------------------------
    t = np.arange(12000) / 200.0  # 60 秒时间轴
    amp = np.where(t < 28.5, 4.0, 2.0)  # 10 Hz 节律的幅度在第 28.5 秒由 4 变成 2
    xs = rng.normal(0, 0.01, size=(12000, 32))  # 很小的背景噪声
    xs[:, 5] += amp * np.sin(2 * np.pi * 10.0 * t)  # 只有第 5 个通道带节律
    ts = E.eeg_trial(E.preprocess_eeg(xs, 200.0, params), 30000.0, params)  # 参考窗 25–28 秒，任务窗 30–40 秒
    check("E1：节律幅度减半时，α 频带的对数功率比约为 2×ln(0.5)=−1.386", abs(ts["E1"][5, 1] + 1.386) < 0.02, f"{ts['E1'][5, 1]:.4f}")
    check("E2 第一项：方差的对数比同样约为 −1.386", abs(ts["E2"][5, 0] + 1.386) < 0.02, f"{ts['E2'][5, 0]:.4f}")
    sig = np.sin(2 * np.pi * 10.0 * t)[:, None]  # 纯 10 Hz 正弦
    d1 = np.full_like(sig, np.nan); d1[1:] = (sig[1:] - sig[:-1]) * 200.0  # 一阶差分
    d2 = np.full_like(sig, np.nan); d2[2:] = (d1[2:] - d1[1:-1]) * 200.0  # 二阶差分
    _, mob, comp, _ = E._hjorth(sig, d1, d2, slice(2000, 6000), 1e-12, 4e-8, 1.6e-3)  # 在整数个周期上计算
    check("Hjorth：纯 10 Hz 正弦的移动性等于 2×fs×sin(π×10/fs)=62.574（单位 1/秒），复杂度等于 1",
          abs(mob[0] - 62.5738) < 1e-3 and abs(comp[0] - 1.0) < 1e-6, f"移动性 {mob[0]:.4f}，复杂度 {comp[0]:.6f}")
    tt = np.arange(100) / 10.0  # 任务窗时间轴
    filt = np.zeros((600, 72))  # 手工构造的浓度
    filt[300:400, 0] = 1.5 + 0.4 * tt  # 通道 0：直线，截距 1.5、斜率 0.4
    filt[300:400, 1] = np.sin(2 * np.pi * 0.2 * tt)  # 通道 1：两个完整周期的正弦
    filt[300:400, 2] = 2.5 * tmpl + 0.7  # 通道 2：2.5 倍模板加常数
    filt[250:280, 3] = 0.3 * np.arange(30) / 10.0  # 通道 3：参考窗内斜率 0.3 的直线
    tn = N.nirs_trial(mini_nirs_pre(filt), 30000.0, params, tmpl)  # 计算特征
    check("N1：直线 1.5+0.4t 的均值为 3.48、斜率为 0.4", abs(tn["N1"][0, 0] - 3.48) < 1e-9 and abs(tn["N1"][0, 1] - 0.4) < 1e-9)
    check("N2：整周期正弦的最大值约 1、方差 0.5、偏度 0、超额峰度 −1.5",
          abs(tn["N2"][1, 0] - 1.0) < 0.01 and abs(tn["N2"][1, 1] - 0.5) < 1e-9 and abs(tn["N2"][1, 2]) < 1e-9 and abs(tn["N2"][1, 3] + 1.5) < 1e-9)
    check("N2：全为常数的通道方差为 0，偏度和峰度记 0 并标记数值退化", tn["N2"][5, 2] == 0 and tn["N2"][5, 3] == 0 and bool(tn["degenerate"][5]))
    check("N3：2.5 倍模板加常数，模板系数为 2.5", abs(tn["N3"][2, 0] - 2.5) < 1e-9, f"{tn['N3'][2, 0]:.10f}")
    check("参考窗对照：参考窗内的斜率为 0.3，且没有减去自身均值", abs(tn["REF_N"][3, 1] - 0.3) < 1e-9 and abs(tn["REF_N"][3, 0] - 0.435) < 1e-9)
    check("N3 模板长度 100，取值有限", len(tmpl) == 100 and np.isfinite(tmpl).all(), f"末点 {tmpl[-1]:.4f}")

    print("六、分类头与融合")  # ---------------------------------------------------------------------
    Xtr = rng.normal(0, 1, size=(60, 8)); ytr = (rng.random(60) > 0.5).astype(int)  # 随机训练数据
    Xtr[ytr == 1, 0] += 1.5  # 第 0 个特征带类别差异
    Xtr[::7, 3] = np.nan  # 第 3 个特征有缺失
    Xtr[:, 6] = np.nan  # 第 6 个特征在训练里全缺失
    h = Head("LDA", params).fit(Xtr, ytr)  # 拟合
    check("填补用训练有效值的均值；训练里全缺失的特征填 0、尺度取 1 并计数",
          abs(h.fill_[3] - np.nanmean(Xtr[:, 3])) < 1e-12 and h.fill_[6] == 0 and h.scale_[6] == 1 and int(h.inactive_.sum()) == 1)
    Xte = rng.normal(0, 1, size=(10, 8)); Xte[2, 3] = np.nan  # 测试数据，含缺失
    f_manual = ((np.where(np.isfinite(Xte), Xte, h.fill_) - h.mean_) / h.scale_) @ h.w_ + h.b_  # 手算决策值
    check("决策值等于 w·z+b，与 sklearn 的 decision_function 一致",
          np.allclose(h.decision(Xte), f_manual) and np.allclose(h.decision(Xte), h.model_.decision_function(h.transform(Xte))))
    check("有符号距离等于决策值除以权重范数", np.allclose(h.distance(Xte), f_manual / np.linalg.norm(h.w_)))
    hs = Head("SVM", params, C=0.1).fit(Xtr, ytr)  # 线性 SVM
    check("线性 SVM 按冻结设置拟合并导出权重", hs.model_.get_params()["loss"] == "squared_hinge" and hs.model_.get_params()["dual"] is False and len(hs.w_) == 8)
    check("同分取更小的 C", EV._pick_c([0.7, 0.7, 0.6], [0.01, 0.1, 1], 1e-12) == 0.01 and EV._pick_c([0.6, 0.7, 0.7], [0.01, 0.1, 1], 1e-12) == 0.1)

    print("七、指标与统计")  # -----------------------------------------------------------------------
    y = np.array([1, 1, 0, 0]); sc = np.array([0.5, np.nan, -0.2, 0.3]); acc = np.array([1, 0, 1, 1]).astype(bool)  # 4 次试验，其中 1 次被拒绝
    mm = M.subject_metrics(y, sc, acc, np.array([1, 2, 1, 2]), params)  # 计算指标
    check("被拒绝的试验按判错计入：准确率 0.5、两类召回各 0.5、平衡准确率 0.5、宏 F1 0.5833",
          abs(mm["all_trial_accuracy"] - 0.5) < 1e-12 and abs(mm["all_trial_BA"] - 0.5) < 1e-12 and abs(mm["all_trial_macro_F1"] - (0.5 + 2 / 3) / 2) < 1e-12)
    check("某一类保留比例低于 80% 时，保留样本指标标为不可评", mm["retained_evaluable"] is False and "retained_BA" not in mm)
    ba_inner = EV.all_trial_ba(y, sc, acc)  # 内层验证选参用的同一口径
    check("内层验证用的平衡准确率同样把被拒绝的试验计入分母：上例为 0.5，而不是只算保留试验时的 0.75", abs(ba_inner - 0.5) < 1e-12, ba_inner)
    adj, _ = M.holm([0.01, 0.04, 0.03, 0.005])  # Holm 校正
    check("Holm 校正：[0.01,0.04,0.03,0.005] → [0.03,0.06,0.06,0.02]", np.allclose(adj, [0.03, 0.06, 0.06, 0.02]), adj)
    v = rng.normal(0.7, 0.1, size=29)  # 29 个假想的被试成绩
    check("重抽样区间在固定种子下可重复，且包含均值", M.bootstrap_ci(v, 10000, 20261014) == M.bootstrap_ci(v, 10000, 20261014)
          and M.bootstrap_ci(v, 10000, 20261014)[0] < v.mean() < M.bootstrap_ci(v, 10000, 20261014)[1])
    check("配对差值全为 0 时 p 记为 1", M.paired_test(v, v, params)["p_value"] == 1.0)

    print("八、合成数据端到端（9 名合成被试；不涉及真实数据）")  # -----------------------------------
    subs = list(range(1, 10))  # 9 名合成被试：留 1 人后剩 8 人，正好分成 4 组
    tabs = {s: FT.build_subject_table(SY.make_subject(s, params, seed=500 + s, eeg_effect=0.6, nirs_effect=0.8), params)[0] for s in subs}  # 两种信号都埋了效应
    t1 = tabs[1]  # 第 1 名被试的表
    check("每名被试 60 次试验，两类各 30；每对一类一次；对内位置为 1、2 交替",
          len(t1["label"]) == 60 and int(t1["label"].sum()) == 30 and all(t1["label"][i] != t1["label"][i + 1] for i in range(0, 60, 2))
          and list(t1["position_in_pair"][:4]) == [1, 2, 1, 2])
    check("特征维数：E1 90、E2 90、N1 144、N2 288、N3 144；对照 90、90、144、6、6",
          [t1[k].shape[1] for k in ("E1", "E2", "N1", "N2", "N3", "REF_E1", "REF_E2", "REF_N", "EOG_E1", "EOG_E2")] == [90, 90, 144, 288, 144, 90, 90, 144, 6, 6])
    check("E1 按“通道优先、θ/α/β”排列：只有埋了 10 Hz 节律的前 10 个电极的 α 特征明显为负",
          np.all(np.abs(t1["E1"][t1["label"] == 1][:, 1:30:3].mean(axis=0)) > 0.3) and np.all(np.abs(t1["E1"][t1["label"] == 1][:, 31::3].mean(axis=0)) < 0.2))
    res = {}  # 保存若干结构的结果
    for sid in ("A-E1-LDA", "B-N1-LDA", "C-E1-N1-FEAT-LDA", "C-E1-N1-DEC-SVM", "A-E2-SVM"):  # 覆盖单头、特征层、决策层、两种分类器
        for task, runner in (("T1", EV.run_t1), ("T2", EV.run_t2)):  # 两个任务
            res[(task, sid)] = runner(by_id[sid], tabs, params)  # 运行

    def mean_ba(rows):  # 各被试全体试验平衡准确率的均值
        out = []  # 每名被试一个值
        for s in sorted({r["subject"] for r in rows}):  # 逐名被试
            rs = [r for r in rows if r["subject"] == s]  # 该被试的行
            sc_ = np.array([r["score"] if r["score"] != "" else np.nan for r in rs], dtype=float)  # 分数
            out.append(EV.all_trial_ba(np.array([r["label"] for r in rs]), sc_, np.array([r["accepted"] for r in rs]).astype(bool)))  # 计算
        return float(np.mean(out))  # 取平均

    strong = {k: mean_ba(v[0]) for k, v in res.items()}  # 埋了强效应时的成绩
    check("埋了强效应时，各结构在两个任务上的平衡准确率都高于 0.85", min(strong.values()) > 0.85, {f"{k[0]} {k[1]}": round(v, 3) for k, v in strong.items()})
    check("记录条数：跨被试每个结构 9×60 条、9 个最终模型；被试内 9×20 条、9 个最终模型",
          len(res[("T1", "A-E1-LDA")][0]) == 540 and len(res[("T1", "A-E1-LDA")][1]) == 9 and len(res[("T2", "A-E1-LDA")][0]) == 180 and len(res[("T2", "A-E1-LDA")][1]) == 9)
    m0 = res[("T1", "C-E1-N1-DEC-SVM")][1][0]  # 留出第 1 名被试的那个模型
    det = m0["inner"]["detail"]  # 内层明细
    check("跨被试内层：留出 1 号后，8 名训练被试按编号顺序分 4 组，第 1 折验证的是 2、3 号",
          sorted({d["validation_subject"] for d in det if d["fold"] == 1}) == [2, 3] and len(det) == 3 * 8, f"每个 C 共 {len(det) // 3} 个验证被试分数")
    check("被试内内层：两个开发段互为训练和验证", sorted({(d["train_session"], d["validation_session"]) for d in res[("T2", "A-E2-SVM")][1][0]["inner"]["detail"]}) == [(2, 4), (4, 2)])
    check("被试内测试只用原第 6 段", {r["original_session"] for r in res[("T2", "A-E1-LDA")][0]} == {6})
    row = res[("T1", "C-E1-N1-DEC-SVM")][0][0]  # 一条决策层融合的记录
    check("决策层融合：最终分数等于两个分支距离的平均，并保存了两个距离", abs(row["score"] - 0.5 * (row["distance_eeg"] + row["distance_nirs"])) < 1e-12)
    check("决策层融合的两个头共用同一个 C", m0["heads"]["eeg"]["C"] == m0["heads"]["nirs"]["C"] == m0["chosen_C"], m0["chosen_C"])
    ctrl = {cid: mean_ba(EV.run_t1(by_id[cid], tabs, params)[0]) for cid in ("NIRS-REF-LDA", "EEG-REF-E1-LDA", "EOG-E1-LDA")}  # 三个对照
    check("对照有灵敏度：合成数据里上一次心算的血流反应会拖进下一次试验的参考窗，fNIRS 参考窗对照明显高于机会水平；"
          "脑电参考窗对照和眼电对照没有埋入任何残留，接近机会水平",
          ctrl["NIRS-REF-LDA"] > 0.58 and 0.40 <= ctrl["EEG-REF-E1-LDA"] <= 0.60 and 0.40 <= ctrl["EOG-E1-LDA"] <= 0.60,
          {k: round(v, 3) for k, v in ctrl.items()})
    tabs_null = {s: FT.build_subject_table(SY.make_subject(s, params, seed=900 + s, eeg_effect=0.0, nirs_effect=0.0), params)[0] for s in subs}  # 两类没有任何差别
    null = {sid: mean_ba(EV.run_t1(by_id[sid], tabs_null, params)[0]) for sid in ("A-E1-LDA", "B-N1-LDA", "C-E1-N1-FEAT-LDA")}  # 无效应时的成绩
    check("两类没有差别时，跨被试平衡准确率落在 0.40–0.60（接近机会水平）", all(0.40 <= v <= 0.60 for v in null.values()), {k: round(v, 3) for k, v in null.items()})

    print("九、训练与测试的隔离")  # -----------------------------------------------------------------
    sid = "C-E1-N1-DEC-SVM"  # 用最复杂的一个结构检验
    base_models = res[("T1", sid)][1]  # 原始运行的模型
    tabs2 = copy.deepcopy(tabs)  # 深复制
    tabs2[1]["E1"] = rng.normal(0, 3, size=tabs2[1]["E1"].shape)  # 把 1 号被试的脑电特征整个换掉
    tabs2[1]["N1"] = rng.normal(0, 3, size=tabs2[1]["N1"].shape)  # fNIRS 特征也换掉
    tabs2[1]["label"] = 1 - tabs2[1]["label"]  # 标签也翻转
    rows2, models2 = EV.run_t1(by_id[sid], tabs2, params)  # 重新运行
    check("把留出被试的数据和标签整个换掉：该折的权重、填补值、标准化常数、内层评分、选定的 C 逐位不变",
          weights_digest([base_models[0]]) == weights_digest([models2[0]]))
    check("而其他折（该被试进入了训练）确实发生变化，说明这项检查有效", weights_digest([base_models[1]]) != weights_digest([models2[1]]))
    tabs3 = copy.deepcopy(tabs)  # 深复制
    t3 = tabs3[2]; te_rows = t3["original_session"] == 6  # 2 号被试的测试段
    t3["E2"][te_rows] = rng.normal(0, 3, size=t3["E2"][te_rows].shape)  # 只换测试段的特征
    t3["label"][te_rows] = 1 - t3["label"][te_rows]  # 只翻转测试段的标签
    _, models3 = EV.run_t2(by_id["A-E2-SVM"], tabs3, params)  # 重新运行被试内
    check("被试内：把测试段的数据和标签换掉，该被试的模型、内层评分、选定的 C 逐位不变",
          weights_digest([res[("T2", "A-E2-SVM")][1][1]]) == weights_digest([models3[1]]))
    check("同样的输入重复运行，结果逐位相同（可复现）", weights_digest(EV.run_t1(by_id[sid], tabs, params)[1]) == weights_digest(base_models))

    print("十、质量门与失败处理")  # -----------------------------------------------------------------
    tabs4 = copy.deepcopy(tabs)  # 深复制
    tabs4[1]["n_valid_eeg"][:5] = 20  # 让 1 号被试前 5 次试验的有效电极数低于 24
    rows4, _ = EV.run_t1(by_id["A-E1-LDA"], {k: tabs4[k] for k in subs}, params)  # 运行
    r1 = [r for r in rows4 if r["subject"] == 1][:5]  # 这 5 次试验的记录
    check("有效电极不足的试验被拒绝：预测和分数留空，并写明原因", all(r["accepted"] == 0 and r["prediction"] == "" and r["score"] == "" and "头皮电极" in r["reject_reason"] for r in r1))
    tabs5 = copy.deepcopy(tabs)  # 深复制
    for s in subs[1:]:  # 让训练被试的心算试验大量不可用
        tabs5[s]["n_valid_eeg"][tabs5[s]["label"] == 1] = 0  # 全部低于门槛
    try:
        EV.run_t1(by_id["A-E1-LDA"], tabs5, params)  # 应当失败
        check("训练可用试验不足时停止并报告", False)  # 没有失败就是错
    except ModelFailure as exc:  # 正确地失败了
        check("训练可用试验不足时停止并报告，而不是继续", True, str(exc))
    sess_nan = SY.make_subject(1, params, seed=77, nan_eeg_at=(4, 200.0))  # 第 4 个电极在第 200 秒出现非有限值
    tn_, _ = FT.build_subject_table(sess_nan[:1], params)  # 只看第一段
    late = tn_["eeg_n0"] + 2000 > 200.0 * 200  # 任务窗结束晚于第 200 秒的试验
    check("脑电非有限值：该通道从那一刻起锁存，之后的试验该通道特征缺失，之前的不受影响；试验本身仍被接受",
          bool(np.isnan(tn_["E1"][late][:, 12:15]).all()) and bool(np.isfinite(tn_["E1"][~late][:, 12:15]).all())
          and bool((tn_["n_valid_eeg"][late] == 29).all()) and bool((tn_["n_valid_eeg"][~late] == 30).all()))
    sess_neg = SY.make_subject(1, params, seed=78, negative_at=(3, 150.0))  # fNIRS 第 3 列在第 150 秒出现负值
    tg_, _ = FT.build_subject_table(sess_neg[:1], params)  # 只看第一段
    late = tg_["nirs_m0"] + 100 > 1500  # 任务窗结束晚于第 150 秒的试验
    check("fNIRS 负值经整条流水线：之后的试验有效物理通道数为 35，该通道 HbO 和 HbR 的特征都缺失",
          bool((tg_["n_valid_nirs"][late] == 35).all()) and bool((tg_["n_valid_nirs"][~late] == 36).all())
          and bool(np.isnan(tg_["N1"][late][:, [6, 7, 78, 79]]).all()))

    print("十一、针对代码审核 R1–R5 的回归检查")  # -------------------------------------------------------
    def rows_for(task, cid, subs_, base_):  # 构造被试级指标行，用于检验族的逻辑
        return [{"task": task, "config_id": cid, "subject": s, "all_trial_BA": base_ + 0.01 * s} for s in subs_]  # 每人一个成绩
    refs = params["statistics"]["confirmatory_references"]  # 三个参照
    full = [r for t in ("T1", "T2") for cid, b in zip(refs, (0.6, 0.62, 0.7)) for r in rows_for(t, cid, subs, b)]  # 两个任务都齐全
    fam_full = M.confirmatory_family(full, params, subs)  # 完整家族
    fam_t1 = M.confirmatory_family([r for r in full if r["task"] == "T1"], params, subs)  # 只有 T1
    check("R1：两个任务、三个参照都齐全时，在固定的 4 项上做 Holm 校正",
          fam_full["family_status"] == "complete_family_of_4" and all("p_holm_family_of_4" in t for t in fam_full["tests"]) and len(fam_full["tests"]) == 4)
    check("R1：只运行 T1 时家族标为“不完整，待合并”，只保存原始检验，不在缩小的家族上做校正",
          fam_t1["family_status"].startswith("incomplete") and not any("p_holm_family_of_4" in t for t in fam_t1["tests"])
          and [t["status"] for t in fam_t1["tests"]] == ["computed", "computed", "missing", "missing"])
    fam_sub = M.confirmatory_family([r for r in full if r["subject"] != 9], params, subs)  # 少一名被试
    check("R1：被试集合不是应有的全部时，同样不给正式校正结论", fam_sub["family_status"].startswith("incomplete"))
    bad_rows = [r for r in full if not (r["task"] == "T1" and r["config_id"] == refs[0] and r["subject"] == 9)]  # A 参照少一人
    try:
        M.confirmatory_family(bad_rows, params, subs)  # 两个结构的被试不一致
        check("R1：配对前核对被试编号一致，不一致时停止", False)
    except RuntimeError as exc:
        check("R1：配对前核对被试编号一致，不一致时停止，不悄悄取交集", True, str(exc)[:40])
    adj4, _ = M.holm([0.02, 0.9, 1.0, 1.0])  # 员工6号给的数值例子：缺失两项按 p=1 保守处理
    check("R1：数值例子 p=[0.02,0.9] 在 4 项家族中校正为 [0.08,1,1,1]，与只在 2 项上校正的 [0.04,0.9] 不同", np.allclose(adj4, [0.08, 1, 1, 1]), adj4)

    base_sess = SY.make_session(1, 2, params, seed=4242)  # 一段正常的合成记录
    chm = data_io.load_channel_map()  # 通道映射
    check("R2：正常的合成记录通过全部输入核对", data_io.validate_session(base_sess, params, chm) is not None)

    def must_fail(name, mutate):  # 改坏一处后，输入核对必须停止
        s2 = copy.deepcopy(base_sess)  # 复制
        mutate(s2)  # 改坏
        try:
            data_io.validate_session(s2, params, chm)  # 核对
            check("R2：" + name + " → 被拒绝", False, "没有被拒绝")
        except RuntimeError as exc:
            check("R2：" + name + " → 被拒绝", True, str(exc)[:46])
    must_fail("fNIRS 有重复的任务开始时刻", lambda s: s.nirs_onset_ms.__setitem__(5, s.nirs_onset_ms[4]))
    must_fail("21 个任务开始时刻配 20 个事件编码", lambda s: setattr(s, "eeg_onset_ms", np.append(s.eeg_onset_ms, s.eeg_onset_ms[-1] + 28000)))
    def drop_pair(s):  # 两种信号都少一对试验，变成 18 次
        for a in ("eeg_onset_ms", "eeg_codes", "nirs_onset_ms", "nirs_codes"):
            setattr(s, a, getattr(s, a)[:18])
        s.eeg_y, s.nirs_y = s.eeg_y[:, :18], s.nirs_y[:, :18]
    must_fail("少一对试验，只剩 18 次", drop_pair)
    def swap_wl(s):  # 两个波长整组互换（数据和通道名一起换）
        s.nirs = np.concatenate([s.nirs[:, 36:], s.nirs[:, :36]], axis=1)
        s.nirs_names = s.nirs_names[36:] + s.nirs_names[:36]
    must_fail("760 与 850 两组整体互换", swap_wl)
    must_fail("fNIRS 采样率为 9.5", lambda s: setattr(s, "nirs_fs", 9.5))
    def reorder_eeg(s):  # 脑电两列互换（通道名一起换）
        s.eeg = s.eeg[:, [1, 0] + list(range(2, 32))]
        s.eeg_names = [s.eeg_names[1], s.eeg_names[0]] + s.eeg_names[2:]
    must_fail("脑电列顺序被打乱", reorder_eeg)
    must_fail("独热标签与事件编码不一致", lambda s: s.nirs_y.__setitem__((0, 0), 1 - s.nirs_y[0, 0]))
    def break_pairs(s):  # 把第 1、2 次试验改成同一类（两种信号一起改，保持两者一致）
        for codes, ma, bl in ((s.eeg_codes, 16, 32), (s.nirs_codes, 1, 2)):
            codes[0], codes[1] = ma, ma
            codes[2], codes[3] = bl, bl
        s.eeg_y = np.stack([(s.eeg_codes == 16), (s.eeg_codes == 32)]).astype(int)
        s.nirs_y = np.stack([(s.nirs_codes == 1), (s.nirs_codes == 2)]).astype(int)
    must_fail("相邻两次不是一类一次", break_pairs)

    sess_eog = SY.make_subject(1, params, seed=4343)  # 三段合成记录
    for s in sess_eog:  # 把两个眼电通道换成极小但不完全恒定的信号
        s.eeg[:, 30:32] = rng.normal(0, 1e-9, size=(s.eeg.shape[0], 2))
    te, _ = FT.build_subject_table(sess_eog, params)  # 建表
    check("R3：眼电信号极小时，眼电 E1 和 E2 的数值退化被逐通道标记，并计入退化总数",
          bool(te["deg_EOG_E1"].all()) and bool(te["deg_EOG_E2"].all()) and bool((te["n_degenerate"] >= 4).all()))
    lay = FT.feature_layout(params)  # 实际特征顺序
    check("R3：特征顺序表的列数与特征矩阵的列数逐字段一致",
          all(len(lay["features"][k]) == te[k].shape[1] for k in lay["features"]), {k: len(v) for k, v in lay["features"].items()})
    r3_rows, r3_models = EV.run_t2(by_id["C-E1-N1-DEC-SVM"], {s: tabs[s] for s in subs}, params)  # 跑一个结构
    fields = ("invalid_eog_channels", "degenerate_E1_channels", "degenerate_N2_hb_channels", "config_sha", "model_sha")  # 新增字段
    check("R3：逐试验结果含无效眼电、各类退化通道序号、配置与模型的身份哈希", all(f in r3_rows[0] for f in fields))
    mm3 = r3_models[0]  # 一个模型记录
    check("R3：模型记录分开保存内层选参耗时和最终拟合耗时，并导出训练中全缺失特征的列号",
          "seconds_final_fit" in mm3 and "seconds_inner_selection" in mm3 and "inactive_feature_indices" in mm3["heads"]["eeg"])

    y4 = np.array([1, 1, 0, 0]); s4 = np.array([0.5, 0.4, -0.1, -0.3]); a4 = np.ones(4, dtype=bool)  # 全部判对
    m4 = M.subject_metrics(y4, s4, a4, np.array([1, 1, 2, 2]), params)  # 第 1 位置只有心算，第 2 位置只有静息
    check("R4：某个位置只有一类时，该位置的平衡准确率为缺失、标为不可评，不会因分母取 1 被报成 0.5",
          np.isnan(m4["all_trial_BA_position1"]) and m4["position1_evaluable"] is False and m4["position1_n_nominal_BL"] == 0)
    m5 = M.subject_metrics(np.array([1, 0, 1, 0]), np.array([0.5, -0.4, np.nan, -0.3]), np.array([1, 1, 0, 1]).astype(bool), np.array([1, 2, 1, 2]), params)
    check("R4：各位置保存两类的名义数、接受数和覆盖率", m5["position1_n_nominal_MA"] == 2 and m5["position1_n_accepted_MA"] == 1 and abs(m5["position1_coverage_MA"] - 0.5) < 1e-12)
    sm = M.summarize([0.9, np.nan, 0.8, 0.7], params)  # 含一个缺失值
    check("R4：覆盖率等指标用同一套汇总：均值、标准差、中位数、四分位距、重抽样区间；缺失的被试不参与并计数",
          sm["n_subjects"] == 3 and sm["n_missing"] == 1 and all(k in sm for k in ("std_ddof1", "median", "IQR", "ci95_low", "ci95_high")))

    tabs6 = copy.deepcopy({s: tabs[s] for s in subs})  # 复制
    for s in subs:  # 让全部特征在所有试验里都相同（两个头都学不到任何东西）
        tabs6[s]["E1"][:] = 1.0
        tabs6[s]["N1"][:] = 2.0
    tabs6[1]["n_valid_eeg"][:] = 0  # 并让留出被试的测试试验全部被拒绝，预测阶段不会调用距离计算
    try:
        EV.Fitted(by_id["C-E1-N1-DEC-SVM"], params, 0.1).fit(FT.concat_tables([tabs6[s] for s in subs if s != 1]))  # 只调用拟合
        check("R5：拟合阶段就检查决策层融合每个头的权重范数（权重全为 0 时拟合本身报错）", False, "拟合没有报错")
    except ModelFailure as exc:
        check("R5：拟合阶段就检查决策层融合每个头的权重范数（权重全为 0 时拟合本身报错）", True, str(exc)[:50])
    try:
        EV.run_t1(by_id["C-E1-N1-DEC-SVM"], tabs6, params)  # 应在拟合时就失败
        check("R5：决策层融合的头权重范数为 0 时，在拟合阶段就停止，不依赖测试数据是否可用", False)
    except ModelFailure as exc:
        check("R5：决策层融合的头权重范数为 0 时，在拟合阶段就停止，不依赖测试数据是否可用，并带上任务、结构、折的信息",
              "任务T1" in str(exc) and "外层折" in str(exc), str(exc)[:60])

    if args.real_smoke:  # 真实数据的只读检查
        print("十二、真实数据只读检查（只读取和提取特征；不拟合模型，不计算任何分类结果）")  # ------------------
        raw_root = params["data"]["raw_root"]  # 冻结参数里的数据位置
        s1 = data_io.load_subject(raw_root, 1, params)  # 1 号被试的三个目标段
        tb, dg = FT.build_subject_table(s1, params)  # 特征表与噪声诊断
        check("1 号被试：60 次试验，两类各 30，每对一类一次，两种信号的标签逐次一致",
              len(tb["label"]) == 60 and int(tb["label"].sum()) == 30 and all(tb["label"][i] != tb["label"][i + 1] for i in range(0, 60, 2)))
        check("1 号被试：脑电 32 列、200 Hz；fNIRS 72 列、10 Hz", s1[0].eeg.shape[1] == 32 and s1[0].eeg_fs == 200 and s1[0].nirs.shape[1] == 72 and s1[0].nirs_fs == 10)
        check("1 号被试：两个弱光通道（OzPOz、OzO2）在全部 60 次试验中都被锁存，有效物理通道数恒为 34",
              bool((tb["n_valid_nirs"] == 34).all()) and bool(np.isnan(tb["N1"][:, [18, 19, 22, 23]]).all()), f"有效通道数取值 {sorted(set(tb['n_valid_nirs'].tolist()))}")
        check("1 号被试：30 个头皮电极和 2 个眼电通道全部有效", bool((tb["n_valid_eeg"] == 30).all()) and bool((tb["n_valid_eog"] == 2).all()))
        ok_mask = True  # 按有效掩码逐字段检查：有效通道的特征有限，无效通道的特征缺失
        for key, per in (("E1", 3), ("E2", 3), ("REF_E1", 3), ("REF_E2", 3)):  # 头皮电极的四组，每通道 3 列
            m = np.repeat(tb["eeg_valid"], per, axis=1)  # 展开成逐列掩码
            ok_mask &= bool(np.isfinite(tb[key][m]).all()) and bool(np.isnan(tb[key][~m]).all())  # 有效有限、无效缺失
        for key in ("EOG_E1", "EOG_E2"):  # 眼电两组，每通道 3 列
            m = np.repeat(tb["eog_valid"], 3, axis=1)  # 展开
            ok_mask &= bool(np.isfinite(tb[key][m]).all()) and bool(np.isnan(tb[key][~m]).all())  # 检查
        hbv = np.concatenate([tb["nirs_valid"], tb["nirs_valid"]], axis=1)  # HbO 与 HbR 共用物理通道的有效性
        for key, per in (("N1", 2), ("N2", 4), ("N3", 2), ("REF_N", 2)):  # fNIRS 四组
            m = np.repeat(hbv, per, axis=1)  # 展开成逐列掩码
            ok_mask &= bool(np.isfinite(tb[key][m]).all()) and bool(np.isnan(tb[key][~m]).all())  # 检查
        check("1 号被试：按有效掩码逐字段检查（E1、E2、两组参考窗对照、两组眼电、N1、N2、N3、fNIRS 参考窗对照，HbO 与 HbR 都查）："
              "有效通道的特征全部有限，被锁存通道的特征全部缺失", ok_mask)
        bad = [d for d in dg if d["has_nonpositive"]]  # 出现过非正光强的记录
        check("1 号被试噪声诊断：3 段 × 36 个物理通道共 108 条；出现过非正光强的为 6 条",
              len(dg) == 108 and len(bad) == 6, sorted({d["physical_channel_name"] for d in bad}))
        real_diag = N.noise_diagnostic  # 保存原函数
        N.noise_diagnostic = lambda inten, names, prm: [dict(r, ratio_physical_max=1e9, od_diff_std_760=1e9) for r in real_diag(inten, names, prm)]  # 把诊断值全部换掉
        try:
            tb2, dg2 = FT.build_subject_table(s1, params)  # 重新建表
        finally:
            N.noise_diagnostic = real_diag  # 恢复原函数
        same = all(np.array_equal(tb[k], tb2[k], equal_nan=True) for k in tb)  # 特征、掩码、计数是否逐位相同
        check("诊断与判定隔离：把诊断值全部替换成极端值后重新建表，全部特征、有效掩码和计数逐位不变", same and dg2[0]["ratio_physical_max"] == 1e9)

    n_fail = RESULTS.count(False)  # 未通过的项数
    print(f"\n合计 {len(RESULTS)} 项，通过 {len(RESULTS) - n_fail} 项，未通过 {n_fail} 项。")  # 汇总
    sys.exit(1 if n_fail else 0)  # 有未通过项时以非零状态退出


if __name__ == "__main__":  # 作为脚本运行时
    main()  # 进入主流程
