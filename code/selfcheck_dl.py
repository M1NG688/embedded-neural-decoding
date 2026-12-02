"""第二阶段（深度学习）单元自检：对照 DL-01 v1.1 第 9 节与增补件 A1 第 9 节。只用合成数据或手工小数组，不在真实数据上训练。
每项输出一行 ✓ 或 ✗；有任何 ✗ 时以非零状态退出。端到端（断点续跑、串并行等价、合成可学性）见 selfcheck_dl_runs.py。"""
import copy  # 复制
import os  # 路径
import sys  # 退出码
HERE = os.path.dirname(os.path.abspath(__file__))  # 代码目录
sys.path.insert(0, HERE)  # 找到包
import dlpipe  # 先设置 CUBLAS
import numpy as np  # 数值
import torch  # 张量
from mlpipe import params as P, data_io, synthetic as SY, eeg as E  # 第一阶段
from mlpipe.models import ModelFailure  # 失败类型
from dlpipe import config as CF, inputs as IN, standardize as STD, train as TR, nets, evaluate as DE, stats as STS  # 第二阶段

RESULTS = []  # 结果


def check(name, cond, ev=""):
    """记录并打印一项检查。"""
    ok = bool(cond); RESULTS.append(ok)  # 记录
    print(("  ✓ " if ok else "  ✗ ") + name + (("｜" + str(ev)) if ev != "" else ""), flush=True)  # 输出


def wsig(model):
    """模型全部权重与缓冲的签名。"""
    return DE.model_sha(model)  # 哈希


def main():
    gpu = TR.setup_device(cpu_threads=2); cpu = torch.device("cpu")  # 设备
    params = P.load_params(); chmap = data_io.load_channel_map(); dlp = CF.load_dl_params(); a1 = CF.load_a1_params()  # 参数
    cfg = CF.net_cfg(dlp, a1)  # 网络设置
    tcfg = copy.deepcopy(dlp["training"])  # 训练设置

    print("一、参数、结构号与种子")  # ------------------------------------------------------------
    check("DL-01 参数哈希与冻结登记一致", dlp["_sha256"] == CF.FROZEN_DL_SHA256, dlp["_sha256"][:16])
    check("结构号 1–14 唯一，覆盖三条路线全部需训练的结构", sorted(CF.STRUCTURE_ID.values()) == list(range(1, 15))
          and set(CF.STRUCTURE_ID) == {s for r in CF.ROUTE_STRUCTURES.values() for s in r})
    seeds = [CF.fit_seed(st, t, o, c["index"], i) for st in CF.STRUCTURE_ID for t in ("T1", "T2") for o in range(1, 30)
             for c in (CF.candidates(dlp, a1, st, 15) if st == "R1-C-FEAT" else CF.candidates(dlp, a1, st)) for i in range(0, 5)]  # 全部可能的种子
    check("全部可能的拟合种子互不相同（无碰撞）", len(seeds) == len(set(seeds)), f"{len(seeds)} 个")
    c_feat = CF.candidates(dlp, a1, "R1-C-FEAT", 25)  # R1-C-FEAT 候选
    check("A1：R1-C-FEAT 只取 Kf 等于 R1-B 选出值的 4 组，序号保持 12 组中的原序号；缺少 Kf 时报错",
          len(c_feat) == 4 and all(c["Kf"] == 25 for c in c_feat) and [c["index"] for c in c_feat] == [4, 5, 6, 7], [c["index"] for c in c_feat])
    try:
        CF.candidates(dlp, a1, "R1-C-FEAT"); okk = False  # 不应走到这里
    except RuntimeError:
        okk = True  # 报错
    check("R1-C-FEAT 没有 R1-B 的 Kf 时拒绝运行", okk)
    check("设备固定：fNIRS 小网络与路线 2 用 CPU，其余用 GPU", CF.device_kind("R1-B") == "cpu" and CF.device_kind("R2-A") == "cpu" and CF.device_kind("R1-A") == "cuda" and CF.device_kind("R3-B") == "cuda")

    print("二、输入：降采样、基线校正、因果性、标准化")  # ------------------------------------------------------------
    sess = SY.make_subject(1, params, seed=1001, eeg_effect=0.5, nirs_effect=0.5)  # 合成被试
    table, x = IN.build_dl_subject(sess, params, chmap)  # 输入
    epre = E.preprocess_eeg(sess[0].eeg, 200.0, params)  # 第一段前端
    t_ms = sess[0].eeg_onset_ms[3]  # 第 4 次试验
    n0 = int(np.ceil(t_ms * 100 / 1000 - 1e-9))  # 手算 100 Hz 起点
    b100 = epre["base"][0::2]  # 偶数下标
    brain = [i for i, c in enumerate(sess[0].eeg_names) if c not in params["eeg"]["eog_channels"]]  # 头皮电极
    c = brain[5]  # 一个电极
    man = b100[n0:n0 + 1000, c] / max(b100[n0 - 500:n0 - 200, c].std(), 1e-6)  # 手算基线校正
    check("降采样取全段偶数下标、100 Hz 起点 ⌈t×100/1000−1e−9⌉、任务窗除以参考窗总体标准差，与手算一致",
          x["n0_100"][3] == n0 and np.allclose(x["eeg"][3, 5], man, rtol=0, atol=1e-12), f"n0={n0}")
    out, hit = IN.baseline_correct(np.ones((3, 10)), np.vstack([np.zeros(5), np.arange(5.0), np.arange(5.0)]), np.array([True, True, False]))  # 小例子
    check("基线校正：参考窗方差为 0 时用下限 1e−6 并标记；无效通道整行置 0", hit[0] and out[0, 0] == 1e6 and (out[2] == 0).all() and np.isclose(out[1, 0], 1 / np.arange(5.0).std()))
    try:
        IN.baseline_correct(np.full((1, 10), np.nan), np.ones((1, 5)), np.array([True])); nf = False  # 不应走到这里
    except RuntimeError:
        nf = True  # 报错
    check("有效通道出现非有限值即停止", nf)
    s2 = copy.deepcopy(sess)  # 改原始数据
    k = 5; nk = int(np.ceil(s2[0].eeg_onset_ms[k] * 200 / 1000 - 1e-9))  # 第 6 次试验 200 Hz 起点
    s2[0].eeg[nk + 2010:, :] += np.random.default_rng(1).normal(0, 20, size=s2[0].eeg[nk + 2010:].shape)  # 任务窗结束之后加噪声
    _, x2 = IN.build_dl_subject(s2, params, chmap)  # 重新提取
    check("因果性：任务窗结束之后的原始 EEG 变化，不影响当前及更早试验的输入；之后的试验受影响",
          np.array_equal(x2["eeg"][:k + 1], x["eeg"][:k + 1]) and not np.array_equal(x2["eeg"][k + 1], x["eeg"][k + 1]))
    Xs = np.random.default_rng(2).normal(size=(6, 4, 5)); Xs[:, 2] = 3.0  # 第 2 行为常数
    V = np.ones((6, 4), bool); V[:, 1] = False; V[:3, 3] = False  # 第 1 行训练中全缺失；第 3 行部分缺失
    Xs[0, 3, 0] = np.nan  # 无效位置放 NaN
    st = STD.RowStandardizer().fit(Xs, V)  # 拟合
    Xt = np.random.default_rng(3).normal(size=(2, 4, 5)); Vt = np.ones((2, 4), bool)  # 测试中第 1 行有效
    o = st.transform(Xt, Vt)  # 变换
    m3 = Xs[3:, 3].mean(); s3 = Xs[3:, 3].std()  # 手算第 3 行
    check("标准化：训练全缺失的行为 inactive 且测试中仍置 0；部分缺失只用有效值；常数行触及下限；无效位置的 NaN 不影响；输出有限",
          st.inactive_[1] and (o[:, 1] == 0).all() and st.floor_hit_[2] and np.isclose(st.mean_[3], m3) and np.isclose(st.scale_[3], s3)
          and np.isfinite(o).all() and st.count_[3] == 15)

    print("三、批次（R1：保留尾批；A1 R1：路线 2 单样本尾批重分配）")  # ------------------------------------------------------------
    ok1, ok2 = True, True  # 两种规则
    for n in (16, 20, 32, 33, 40, 65):  # 训练数
        b1 = TR.batch_bounds(n, 32, False); b2 = TR.batch_bounds(n, 32, True)  # 两种
        for b, fix in ((b1, False), (b2, True)):  # 逐种
            idx = [i for a_, z in b for i in range(a_, z)]  # 覆盖
            good = idx == list(range(n)) and all(0 < z - a_ <= 32 for a_, z in b) and len(b) >= 1  # 每个恰好一次、≤32、至少一批
            if fix:  # 路线 2：没有大小为 1 的批
                good &= all(z - a_ >= 2 for a_, z in b)  # 检查
            ok1 &= good if not fix else True; ok2 &= good if fix else True  # 累计
    check("保留尾批：N=16/20/32/33/40/65 每轮每个试验恰好一次、批 ≤32、至少一次更新", ok1, TR.batch_bounds(33, 32, False))
    check("路线 2：单样本尾批从前一批移一个（33→[32,1] 变 [31,2]；65→[32,31,2]），无大小为 1 的批", ok2 and TR.batch_bounds(33, 32, True) == [(0, 31), (31, 33)]
          and TR.batch_bounds(65, 32, True) == [(0, 32), (32, 63), (63, 65)])
    f2 = nets.build("R2-B", {"F1": 4, "F2": 8}, cfg).train()  # fNIRSNet
    try:
        f2(torch.randn(1, 1, 72, 100)); bn_err = False  # 批大小 1
    except ValueError:
        bn_err = True  # 训练态 BN 报错
    check("反例：fNIRSNet 训练态遇到大小为 1 的批确实报错（规则必要）", bn_err)
    try:
        TR.fit("R2-B", {"index": 0, "F1": 4, "F2": 8, "Kf": None, "dropout": 0.0}, cfg, (torch.randn(1, 1, 72, 100),), torch.tensor([1]), 1, 1, tcfg, cpu); few = False  # 只有 1 个训练试验
    except ModelFailure:
        few = True  # 报错
    check("路线 2 训练试验少于 2 个时报错", few)
    Xb = torch.randn(33, 1, 72, 100); yb = torch.randint(0, 2, (33,))  # 33 个试验
    _, rb, _ = TR.fit("R2-B", {"index": 0, "F1": 4, "F2": 8, "Kf": None, "dropout": 0.0}, cfg, (Xb,), yb, 1, 2, tcfg, cpu)  # 能训练
    check("路线 2 用 33 个试验能正常训练：每轮 2 批 [31, 2]", rb["batch_sizes"] == [31, 2] and rb["updates_per_epoch_min"] == 2)

    print("四、网络结构")  # ------------------------------------------------------------
    nb = nets.build("R2-B", {"F1": 4, "F2": 8}, cfg); na = nets.build("R2-A", {"F1": 4, "F2": 8}, cfg)  # 路线 2
    tr_b = sum(p.numel() for p in nb.parameters()); tr_a = sum(p.numel() for p in na.parameters())  # 可训练参数
    check("路线 2 与作者代码逐层对应：整窗卷积核宽 = 输入长度、各卷积带偏置、Sigmoid；F1=4/F2=8 时可训练参数 B=778、A=4210（与员工6号纸面核算一致）",
          nb.branch.conv1.kernel_size == (1, 100) and na.branch.conv1.kernel_size == (1, 1000) and nb.branch.conv1.bias is not None
          and nb.branch.depth.bias is not None and nb.branch.point.bias is not None and tr_b == 778 and tr_a == 4210, f"B={tr_b} A={tr_a}")
    m3n = nets.build("R3-A", {"D": 8, "dropout": 0.1}, cfg)  # 路线 3
    br = m3n.branch  # 一路
    check("路线 3 逐层：stem 带偏置 + BN(D)；大、小核无偏置且各自独立 BN(M·D)；求和后 BN(D)；前馈逐点卷积带偏置；分组方式；不含 RevIN",
          br.stem.bias is not None and br.large.bias is None and br.small.bias is None and br.large_bn.num_features == 240 and br.small_bn.num_features == 240
          and br.norm.num_features == 8 and br.ffn1pw1.groups == 30 and br.ffn2pw1.groups == 8 and br.ffn1pw1.bias is not None
          and not any("revin" in n.lower() for n, _ in m3n.named_modules()))
    for p in m3n.parameters():  # 让 BN 统计量非平凡
        pass
    m3n.train()  # 训练一步以更新 BN 缓冲
    with torch.no_grad():
        for _ in range(3): m3n(torch.randn(16, 1, 30, 1000))  # 前向更新 BN 统计
    mc = nets.merge_check(m3n, "R3-A")  # 合并核对
    check("路线 3 部署合并（大小核与各 BN、BN(D)、stem BN 全部折叠）前后输出一致：先查有限值，再逐元素 |Δ| ≤ 1e−4 + 1e−4·|合并前|（S1-2）", mc["pass"] and mc["outputs_finite"], mc)
    m3bad = copy.deepcopy(m3n); m3bad.branch.norm.running_var.fill_(float("nan"))  # 负例：BN 统计量被写成 NaN
    mcb = nets.merge_check(m3bad, "R3-A")  # 核对
    check("负例：输出含 NaN 时合并核对判为不通过（S1：先查有限值）", (not mcb["pass"]) and (not mcb["outputs_finite"]), mcb)
    fu = nets.build("R1-C-FEAT", dict(F1_D_F2=[4, 2, 8], dropout=0.25, Kf=15), cfg).eval()  # 融合
    xe, xn = torch.randn(3, 1, 30, 1000), torch.randn(3, 1, 72, 100)  # 输入
    with torch.no_grad():
        same = torch.allclose(fu(xe, xn), fu.dense(torch.cat([fu.eeg(xe), fu.nirs(xn)], 1)))  # 拼接顺序
    check("C-FEAT 拼接顺序为 EEG 在前、fNIRS 在后", same)
    conv2 = torch.nn.Conv2d(1, 8, (1, 50), bias=False)  # 对照的二维卷积
    tc = nets.TemporalConv(8, 50); tc.conv.weight.data = conv2.weight.data.clone()  # 同权重
    xi = torch.randn(4, 1, 30, 1000, requires_grad=True); xj = xi.detach().clone().requires_grad_(True)  # 输入
    l, r_ = nets.same_pad(50)  # 补边
    ya = tc(xi); yb2 = conv2(torch.nn.functional.pad(xj, (l, r_, 0, 0)))  # 两种实现
    ga = torch.autograd.grad(ya.square().sum(), [xi, tc.conv.weight]); gb = torch.autograd.grad(yb2.square().sum(), [xj, conv2.weight])  # 梯度
    tol = lambda u, v: torch.allclose(u, v, atol=1e-5, rtol=1e-5)  # 容差
    check("A1 第 8 节：一维卷积实现与 Conv2d 的前向、输入梯度、权重梯度一致（偶数核补边左 24 右 25）",
          tol(ya, yb2) and tol(ga[0], gb[0]) and tol(ga[1], gb[1]) and (l, r_) == (24, 25))
    w_a = tc.conv.weight.detach().clone() - 0.1 * ga[1]; w_b = conv2.weight.detach().clone() - 0.1 * gb[1]  # 一次更新
    check("一次参数更新后两种实现的权重一致（容差内）", tol(w_a, w_b))
    if torch.cuda.is_available():  # fused Adam
        torch.manual_seed(0); p1 = torch.randn(1000, device=gpu, requires_grad=True); p2 = p1.detach().clone().requires_grad_(True)  # 两份参数
        o1 = torch.optim.Adam([p1], lr=1e-3, fused=True); o2 = torch.optim.Adam([p2], lr=1e-3, foreach=False)  # 两种实现
        g = torch.Generator(device=gpu).manual_seed(1)  # 合成梯度
        for _ in range(5):  # 若干步
            gg = torch.randn(1000, device=gpu, generator=g); p1.grad = gg.clone(); p2.grad = gg.clone(); o1.step(); o2.step()  # 更新
        st1, st2 = o1.state[p1], o2.state[p2]  # 状态
        check("fused Adam 与普通实现在合成梯度下若干步后的参数与一阶、二阶矩一致（绝对 1e−6、相对 1e−5）",
              torch.allclose(p1, p2, atol=1e-6, rtol=1e-5) and torch.allclose(st1["exp_avg"], st2["exp_avg"], atol=1e-6, rtol=1e-5)
              and torch.allclose(st1["exp_avg_sq"], st2["exp_avg_sq"], atol=1e-6, rtol=1e-5))

    print("五、训练：有限值、确定性、推理模式、验证标签")  # ------------------------------------------------------------
    caught = []  # 注入检查
    for dev in [d for d in (gpu, cpu) if d.type == "cuda" or True]:  # GPU（批量检查内核）与 CPU（逐个检查）
        for name in ("损失", "梯度", "参数", "Adam状态", "BN缓冲"):  # 五类
            fl = TR.FiniteFlag(dev)  # 标志
            good = [torch.ones(3, device=dev), torch.zeros(2, device=dev)]  # 正常
            bad = torch.tensor([1.0, float("nan") if name != "参数" else float("inf")], device=dev)  # 注入
            fl.add(good); fl.add(good + [bad])  # 计入
            try:
                fl.raise_if_bad(name); caught.append(False)  # 不应走到这里
            except ModelFailure:
                caught.append(True)  # 停止
    check("FiniteFlag 检测器本身：给检测器传入含 NaN/Inf 的张量即停止（GPU 批量检查内核与 CPU 逐个检查；只测检测器，训练中的接线见第七节）", all(caught), f"{sum(caught)}/{len(caught)}")
    Xn = torch.randn(20, 1, 30, 1000, device=gpu); Xn[3, 0, 0, 0] = float("nan"); yn = torch.randint(0, 2, (20,), device=gpu)  # 输入含 NaN
    try:
        TR.fit("R1-A", CF.candidates(dlp, a1, "R1-A")[0], cfg, (Xn,), yn, 1, 1, tcfg, gpu); nanstop = False  # 不应走到这里
    except ModelFailure:
        nanstop = True  # 停止
    check("训练中出现非有限值（含 NaN 的输入）立即停止，不提交结果", nanstop)
    Xd = torch.randn(40, 1, 30, 1000, device=gpu); yd = torch.randint(0, 2, (40,), device=gpu)  # 数据
    c0 = CF.candidates(dlp, a1, "R1-A")[1]  # 候选
    m_a, _, _ = TR.fit("R1-A", c0, cfg, (Xd,), yd, 77, 3, tcfg, gpu); m_b, _, _ = TR.fit("R1-A", c0, cfg, (Xd,), yd, 77, 3, tcfg, gpu)  # 同种子两次
    check("同一种子 GPU 训练两次，权重与 BN 缓冲逐位相同（R1-A）", wsig(m_a) == wsig(m_b))
    for st_ in ("R3-B",):  # 路线 3 也核对一次
        X3 = torch.randn(40, 1, 72, 100, device=gpu); c3 = CF.candidates(dlp, a1, st_)[0]  # 数据
        q1, _, _ = TR.fit(st_, c3, cfg, (X3,), yd, 5, 3, tcfg, gpu); q2, _, _ = TR.fit(st_, c3, cfg, (X3,), yd, 5, 3, tcfg, gpu)  # 两次
        check("同一种子 GPU 训练两次逐位相同（R3-B）", wsig(q1) == wsig(q2))
    Xv = torch.randn(30, 1, 30, 1000, device=gpu)  # 验证数据
    calls = []  # 记录 BN 缓冲

    def efn(model):  # 评估函数：记录 BN 缓冲是否被改变
        before = {k: v.clone() for k, v in model.state_dict().items()}  # 前
        p = TR.predict_proba(model, (Xv,))  # 推理
        after = model.state_dict()  # 后
        calls.append(all(torch.equal(before[k], after[k]) for k in before) and not torch.is_grad_enabled() is False)  # 状态不变
        return float(p.mean())  # 任意成绩

    m_e, _, sc = TR.fit("R1-A", c0, cfg, (Xd,), yd, 77, 3, tcfg, gpu, efn, 1)  # 带检查点评估
    check("检查点评估在推理模式下进行：权重与 BN 缓冲不变；带评估与不带评估训练出的权重逐位相同（评估不影响训练轨迹）",
          all(calls) and len(sc) == 3 and wsig(m_e) == wsig(m_a))
    yv1 = np.ones(30, dtype=int); yv2 = np.r_[np.ones(10, dtype=int), np.zeros(20, dtype=int)]  # 两套比例不同的验证标签

    def efn_lab(lab):  # 用某套标签算成绩：概率与标签的平均差（任何非常数情况下两套标签的成绩都不同）
        return lambda model: float(np.mean(np.abs(TR.predict_proba(model, (Xv,)) - lab)))  # 平均绝对差
    w1, _, s1 = TR.fit("R1-A", c0, cfg, (Xd,), yd, 77, 3, tcfg, gpu, efn_lab(yv1), 1)  # 标签 1
    w2, _, s2 = TR.fit("R1-A", c0, cfg, (Xd,), yd, 77, 3, tcfg, gpu, efn_lab(yv2), 1)  # 标签 2
    check("改动验证标签会改变检查点成绩，但固定候选与轮数时训练出的权重逐位不变", wsig(w1) == wsig(w2) and s1 != s2)

    print("六、选择规则、C-DEC 与统计")  # ------------------------------------------------------------
    cands = CF.candidates(dlp, a1, "R1-B")  # 12 组
    npar = {c["index"]: nets.deployed_params(nets.build("R1-B", c, cfg)) for c in cands}  # 参数量
    scores = [{25: 0.6, 50: 0.7} for _ in cands]  # 全部同分 0.7
    ch, ep, sc_ = DE.select(cands, scores, npar, 1e-9)  # 选择
    check("同分规则：全部同分时取参数更少、Kf 更短、轮数更少、失活率更小", ch["F1_D_F2"] == [4, 2, 8] and ch["Kf"] == 15 and ep == 50 and ch["dropout"] == 0.25, (ch["index"], ep))
    scores[7] = {25: 0.71, 50: 0.7}  # 唯一最高
    ch, ep, _ = DE.select(cands, scores, npar, 1e-9)  # 选择
    check("唯一最高的“候选 × 检查点”被选中", ch["index"] == 7 and ep == 25)
    stat_rows = []  # 构造被试级
    rng = np.random.default_rng(5)  # 随机
    for t in ("T1", "T2"):
        for cid in ("R1-C-FEAT", "R1-A", "R1-B", "C-E1-N1-FEAT-LDA"):
            for s in range(1, 30): stat_rows.append({"task": t, "config_id": cid, "subject": s, "all_trial_BA": float(rng.uniform(0.5, 0.9))})  # 成绩
    fam = STS.confirmatory_family(stat_rows, list(range(1, 30)), params)  # 完整
    fam2 = STS.confirmatory_family([r for r in stat_rows if not (r["config_id"] == "R1-A" and r["task"] == "T2")], list(range(1, 30)), params)  # 缺一项
    fam3 = STS.confirmatory_family(stat_rows, list(range(1, 31)), params)  # 应有 30 人
    try:
        STS.confirmatory_family(stat_rows + stat_rows[:1], list(range(1, 30)), params); dup = False  # 重复
    except RuntimeError:
        dup = True  # 拒绝
    check("确认性检验族：6 项齐全且被试恰为 1–29 才给 Holm；缺项或被试集合不符标为不完整；重复行拒绝",
          fam["family_status"] == "complete_family_of_6" and len(fam["tests"]) == 6 and "p_holm_family_of_6" in fam["tests"][0]
          and fam2["family_status"].startswith("incomplete") and fam3["family_status"].startswith("incomplete") and dup)

    seventh(params, chmap, dlp, a1, cfg, tcfg, gpu, cpu)  # 第七节：数据隔离、失败注入、尾批（R4、R5）
    n_fail = RESULTS.count(False)  # 未通过
    print(f"\n合计 {len(RESULTS)} 项，通过 {len(RESULTS) - n_fail} 项，未通过 {n_fail} 项。")  # 汇总
    sys.exit(1 if n_fail else 0)  # 退出码


def small_pool(params, chmap, n=5):
    """5 名合成被试的数据池（T1 内层要求训练被试能均分成 4 组）。"""
    return DE.Pool({s: IN.build_dl_subject(SY.make_subject(s, params, seed=1000 + s, eeg_effect=0.5, nirs_effect=0.5), params, chmap) for s in range(1, n + 1)})  # 返回


def tampered(pool, rows):
    """复制数据池，把指定行的全部网络输入换成大噪声、标签取反（有效性字段不动，接受条件不变）。"""
    p2 = copy.deepcopy(pool)  # 复制
    rng = np.random.default_rng(9)  # 随机
    for k in ("eeg", "nirs", "eeg_ref", "nirs_ref", "eog"):  # 数值输入
        p2.x[k][rows] = rng.normal(0, 50, size=p2.x[k][rows].shape)  # 换成噪声
    p2.t["label"][rows] = 1 - p2.t["label"][rows]  # 标签取反
    return p2  # 返回


def injected_fit(st, kind, cand, cfg, tcfg, dev):
    """在真实 fit 的第 3 步向某类状态注入非有限值；返回 True 表示在该步（第 2 轮）停止，否则返回说明文字。"""
    orig_build, orig_opt = TR.nets.build, TR.make_optimizer  # 原函数
    cnt = {"fwd": 0, "bwd": 0, "step": 0}  # 计数

    def build(struct, c, cf_):  # 建模型后挂上注入钩子
        m = orig_build(struct, c, cf_)  # 原模型
        p0 = next(m.parameters())  # 第一个参数
        if kind == "损失":  # 第 3 次训练态前向的输出乘 NaN → 损失为 NaN
            def out_hook(mod, i, o):  # 钩子
                if mod.training:  # 只计训练态
                    cnt["fwd"] += 1
                    if cnt["fwd"] == 3: return o * float("nan")  # 注入
                return o  # 原样
            m.register_forward_hook(out_hook)
        if kind == "梯度":  # 第 3 次反向的梯度乘 NaN
            def grad_hook(g):  # 钩子
                cnt["bwd"] += 1
                return g * float("nan") if cnt["bwd"] == 3 else g  # 注入
            p0.register_hook(grad_hook)
        return m  # 返回

    def make_opt(model, o, device):  # 优化器：第 3 次更新后（该步检查之前）把参数写成 Inf、Adam 一阶矩或 BN 滑动均值写成 NaN
        opt = orig_opt(model, o, device); step0 = opt.step; p0 = next(model.parameters())  # 原优化器
        bn = [mm for mm in model.modules() if isinstance(mm, torch.nn.modules.batchnorm._BatchNorm)][0]  # 第一个 BN
        def step(*a, **k):  # 包装
            r = step0(*a, **k)  # 原更新
            cnt["step"] += 1
            if cnt["step"] == 3:  # 第 3 步
                with torch.no_grad():
                    if kind == "参数": p0.view(-1)[0] = float("inf")  # 参数
                    if kind == "Adam状态": opt.state[p0]["exp_avg"].view(-1)[0] = float("nan")  # Adam 状态
                    if kind == "BN缓冲": bn.running_mean.view(-1)[0] = float("nan")  # BN 缓冲
            return r  # 返回
        opt.step = step  # 替换
        return opt  # 返回

    shape = nets.input_shapes(st)  # 输入形状
    X = tuple(torch.randn(40, 1, *s_, device=dev) for s_ in shape); y = torch.randint(0, 2, (40,), device=dev)  # 40 个试验：每轮 2 步
    TR.nets.build, TR.make_optimizer = build, make_opt  # 临时替换
    try:
        TR.fit(st, cand, cfg, X, y, 3, 3, tcfg, dev)  # 训练 3 轮
        return "未停止"  # 不应走到这里
    except ModelFailure as exc:  # 停止
        return True if "第 2 轮" in str(exc) else str(exc)  # 第 3 步 = 第 2 轮第 1 步
    finally:
        TR.nets.build, TR.make_optimizer = orig_build, orig_opt  # 恢复


def seventh(params, chmap, dlp, a1, cfg, tcfg, gpu, cpu):
    """R5：直接的数据隔离检查（经过真实的外层划分、prepare 与 run_fold）；训练中五类状态的实际注入；检查内核不改正常数值；路线 2 各结构尾批。R4：推理与合并失败的拦截。"""
    print("七、数据隔离、失败注入与尾批（DL-CODE-01 R4、R5）")  # ------------------------------------------------------------
    pool = small_pool(params, chmap)  # 合成数据池
    ok = True  # 划分隔离
    for task in ("T1", "T2"):  # 两个任务
        for outer in pool.subjects:  # 每个外层
            dev, te = DE.outer_rows(pool, task, outer, params)  # 外层
            ok &= len(np.intersect1d(dev, te)) == 0  # 开发与测试不重叠
            if task == "T1":  # 留出被试
                ok &= set(pool.t["subject"][te].tolist()) == {outer} and outer not in set(pool.t["subject"][dev].tolist())  # 测试只含外层被试
            else:  # 段划分
                ok &= set(pool.t["original_session"][te].tolist()) == {params["splits"]["T2_outer"]["test_original_session"]} and set(pool.t["subject"][np.r_[dev, te]].tolist()) == {outer}  # 测试段
            for _, tr, va, _ in DE.inner_splits(pool, task, outer, dlp, params):  # 内层
                ok &= len(np.intersect1d(tr, va)) == 0 and len(np.intersect1d(np.r_[tr, va], te)) == 0 and set(np.r_[tr, va].tolist()) <= set(dev.tolist())  # 不碰测试、两两不重叠
    check("数据划分：T1、T2 每个外层的测试行与开发行不重叠；内层训练与验证不重叠且都在开发行内、不含任何测试行", ok)
    same_all = True  # prepare 不变性
    for task, outer in (("T1", 1), ("T2", 2)):  # 两个任务各一例
        dev, te = DE.outer_rows(pool, task, outer, params)  # 外层
        p2 = tampered(pool, te)  # 改测试行的输入与标签
        for st in ("R1-C-FEAT", "R1-EEG-REF", "R1-NIRS-REF", "R2-C-FEAT"):  # 覆盖 eeg、nirs、eeg_ref、nirs_ref 的标准化
            a = DE.prepare(pool, st, dev, [te], params, cpu); b = DE.prepare(p2, st, dev, [te], params, cpu)  # 两次准备
            same_all &= all(torch.equal(u, v) for u, v in zip(a[0], b[0])) and torch.equal(a[1], b[1]) and a[3] == b[3] and a[4] == b[4]  # 训练输入、标签、标准化参数、计数相同
            same_all &= not all(torch.equal(u, v) for u, v in zip(a[2][0], b[2][0]))  # 测试输入确实变了
    check("经真实 prepare：把测试行的全部输入换成噪声、标签取反后，训练输入、训练标签、标准化参数与训练计数逐位不变（测试输入确实改变）", same_all)
    d2 = copy.deepcopy(dlp); d2["training"]["max_epochs"] = 25; d2["training"]["checkpoint_every"] = 25  # 缩短（非正式）
    inv = []  # run_fold 不变性
    for task, outer in (("T1", 1), ("T2", 2)):  # 两个任务
        dev, te = DE.outer_rows(pool, task, outer, params)  # 外层
        r1 = DE.run_fold(pool, "R2-B", task, outer, d2, a1, params, cpu); r2 = DE.run_fold(tampered(pool, te), "R2-B", task, outer, d2, a1, params, cpu)  # 两次完整流程
        inv.append(r1[1]["model_sha256"] == r2[1]["model_sha256"] and r1[1]["chosen_candidate"] == r2[1]["chosen_candidate"] and r1[1]["chosen_epochs"] == r2[1]["chosen_epochs"]
                   and [x["scores"] for x in r1[1]["inner"]] == [x["scores"] for x in r2[1]["inner"]] and not np.array_equal(r1[2], r2[2]))  # 选择、内层成绩、最终模型相同，测试概率不同
    check("经真实 run_fold（R2-B，T1 与 T2，缩短到 25 轮）：改测试行的输入与标签后，内层成绩、选定候选与轮数、最终模型哈希逐位不变，只有测试概率改变", all(inv), inv)
    caught = {}  # 训练中五类状态的实际注入
    for dev, st in ((cpu, "R2-B"), (gpu, "R1-A")):  # CPU 逐个检查与 GPU 批量检查各一种结构
        if dev.type == "cuda" and not torch.cuda.is_available():  # 没有 GPU
            continue  # 跳过
        cand = CF.candidates(dlp, a1, st)[0]  # 候选
        for kind in ("损失", "梯度", "参数", "Adam状态", "BN缓冲"):  # 五类
            caught[f"{dev.type}/{kind}"] = injected_fit(st, kind, cand, cfg, tcfg, dev)  # 注入
    check("训练中的实际接线：在真实 fit 的第 3 步分别向损失、梯度、参数、Adam 状态、BN 缓冲注入 NaN/Inf，都在该步（第 2 轮）停止（CPU R2-B 与 GPU R1-A）",
          all(v is True for v in caught.values()) and len(caught) >= 5, caught)
    sticky = []  # 坏值之后再检查好值
    for dev in [d for d in (cpu, gpu) if d.type == "cpu" or torch.cuda.is_available()]:  # 两种设备
        fl = TR.FiniteFlag(dev); fl.add([torch.tensor([float("nan")], device=dev)]); fl.add([torch.ones(4, device=dev)])  # 先坏后好
        try:
            fl.raise_if_bad("x"); sticky.append(False)  # 不应走到这里
        except ModelFailure:
            sticky.append(True)  # 停止
    check("同一步内先检查到坏值、再检查正常张量，标志不会被清除（CPU 与 GPU）", all(sticky), sticky)
    if torch.cuda.is_available():  # 检查内核不改变正常数值
        g_ = torch.Generator(device=gpu).manual_seed(4); ts = [torch.randn(1000, device=gpu, generator=g_) * 10.0 ** e for e in (-30, -3, 0, 3, 30)]  # 各种量级
        before = [t.clone() for t in ts]; fl = TR.FiniteFlag(gpu); fl.add(ts)  # 检查
        check("GPU 批量检查内核（乘以 1.0）对正常数值逐位不变，标志保持为 0", all(torch.equal(a_, b_) for a_, b_ in zip(ts, before)) and float(fl.found.item()) == 0)
    tails = {}  # 路线 2 各结构的尾批
    for st in ("R2-A", "R2-B", "R2-C-FEAT", "R2-EOG"):  # 四个结构
        X = tuple(torch.randn(33, 1, *s_) for s_ in nets.input_shapes(st)); y = torch.randint(0, 2, (33,))  # 33 个试验
        _, rec, _ = TR.fit(st, CF.candidates(dlp, a1, st)[0], cfg, X, y, 1, 2, tcfg, cpu)  # 训练 2 轮
        tails[st] = rec["batch_sizes"] == [31, 2] and rec["updates_total"] == 4  # 每轮 [31, 2]
    check("路线 2 全部四个结构（A、B、C-FEAT、EOG）用 33 个试验实际训练：每轮 [31, 2]，没有大小为 1 的批，训练态 BN 不报错", all(tails.values()), tails)

    class InfNet(torch.nn.Module):  # 输出含 Inf 的小模型
        def forward(self, x):  # 前向
            return torch.full((x.shape[0], 2), float("inf"))  # Inf logits
    try:
        TR.predict_proba(InfNet(), (torch.zeros(3, 1, 2, 2),)); inf_stop = False  # 不应走到这里
    except ModelFailure:
        inf_stop = True  # 停止
    check("R4：推理 logits 出现 Inf 时 predict_proba 报错停止（不再返回 NaN 概率）", inf_stop)
    orig_mc = DE.nets.merge_check  # 原合并核对
    DE.nets.merge_check = lambda model, struct: {"outputs_finite": True, "max_abs_error": 1.0, "max_rel_error": 1.0, "criterion": "injected", "pass": False}  # 注入：合并核对不通过
    try:
        DE.run_fold(pool, "R3-B", "T2", 2, d2, a1, params, gpu); mstop = False  # 不应走到这里
    except ModelFailure as exc:
        mstop = "部署合并核对不通过" in str(exc)  # 停止且说明原因
    finally:
        DE.nets.merge_check = orig_mc  # 恢复
    check("R4：在真实 run_fold 中注入“部署合并核对不通过”，该折立即报错停止，不返回测试记录", mstop)


if __name__ == "__main__":  # 作为脚本运行时
    main()  # 进入主流程
