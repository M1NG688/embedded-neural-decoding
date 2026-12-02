"""S 路线的训练（SNN-01 v1.2 第 4 节，其余设置同 DL-01 第 5 节）：每次拟合重置随机数、新建模型与优化器；批大小 ≤32 且保留尾批；
损失 = 交叉熵 + Σ_分支 λ_分支 × 该分支失活前隐藏脉冲的平均发放率；更新前做全局梯度范数裁剪（v1.3，上限 1.0）；每步检查损失、梯度、参数、Adam 状态与 k 的合法性。
全部在 CPU 上计算（融合循环层是 CPU 实现），float32。"""
import time  # 计时
import numpy as np  # 数组
import torch  # 张量
from torch import nn  # 损失
from mlpipe.models import ModelFailure  # 失败类型
from dlpipe.train import batch_bounds, reset_rng  # 与第二阶段相同的批边界与随机数重置
from dlpipe import power  # 断电保护
from . import nets  # 网络
from . import runtime as RT  # 本项目的暂停安全点（平台适配，协议 v1.2）

IMPL = {"rec_plif": "numba_cpu_fused_v2_detach_recurrent_spike", "li_readout": "closed_form_window_mean_v1", "encoder": "numba_updown_v1", "device": "cpu", "grad_clip": "global_l2_float64_v1"}  # 实现标签（续跑身份）
GRAD_CLIP_NORM = 1.0  # v1.3 修订（2026-10-21 用户选定）：主修正为循环脉冲不传梯度（kernels/layers）；另把全部参数梯度的整体 L2 范数裁剪到不超过 1.0 作为安全网


def to_float(batch_arrays, idx):
    """把 uint8 脉冲按行号取出并转为 float32 张量。"""
    return {br: torch.from_numpy(a[idx].astype(np.float32)) for br, a in batch_arrays.items()}  # 返回


def make_optimizer(model, o):
    """Adam（CPU 上显式 foreach 实现，同 S1-1 对 CPU 的约定）。"""
    return torch.optim.Adam(model.parameters(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"], weight_decay=o["weight_decay"], foreach=True, fused=False)  # 返回


def _finite_or_stop(model, opt, loss, where):
    """有限值与合法范围检查：损失、梯度、参数、Adam 状态；k = sigmoid(a) 有限且在 (0,1)。"""
    bad = not bool(torch.isfinite(loss))  # 损失
    for p in model.parameters():  # 参数与梯度
        bad |= not bool(torch.isfinite(p).all()) or (p.grad is not None and not bool(torch.isfinite(p.grad).all()))  # 检查
        for v in opt.state.get(p, {}).values():  # Adam 状态
            if torch.is_tensor(v) and v.is_floating_point():
                bad |= not bool(torch.isfinite(v).all())  # 检查
    for a in [b.a for b in model.branch.values()] + [model.a_o]:  # k 的合法范围
        k = float(torch.sigmoid(a.detach()))  # k
        bad |= not (0.0 < k < 1.0)  # 饱和到 0 或 1 视为非法
    if bad:  # 有问题
        raise ModelFailure("出现非有限值或 k 超出 (0,1)：" + where)  # 停止


def check_params(snn):
    """v1.3：冻结参数中的训练修订须与代码实现一致（循环脉冲不传梯度、裁剪上限），否则拒绝运行。"""
    tr = snn["training"]  # 训练设置
    if not str(tr.get("recurrent_spike_gradient", "")).startswith("stop") or float(tr.get("grad_clip_global_l2", -1)) != GRAD_CLIP_NORM:  # 不一致
        raise RuntimeError("SNN-01 参数中的 recurrent_spike_gradient / grad_clip_global_l2 与代码实现不一致，已停止")  # 停止


def clip_grad_global(model, max_norm=GRAD_CLIP_NORM):
    """全局梯度范数裁剪（v1.3）：范数用 float64 计算（梯度很大时 float32 平方会溢出）；范数非有限即按数值失败停止；
    范数 > max_norm 时全部梯度乘以 max_norm/范数。返回（裁剪前的范数, 是否裁剪）。"""
    grads = [p.grad for p in model.parameters() if p.grad is not None]  # 全部梯度
    norm = float(torch.sqrt(sum((g.double() ** 2).sum() for g in grads)))  # 整体 L2 范数（float64）
    if not np.isfinite(norm):  # 梯度本身已非有限
        raise ModelFailure("梯度范数非有限，已停止")  # 停止
    if norm > max_norm:  # 需要裁剪
        coef = max_norm / norm  # 缩放系数（float64 计算）
        for g in grads:
            g.mul_(coef)  # 原地缩放（float32）
        return norm, True  # 已裁剪
    return norm, False  # 未裁剪


def total_loss(ce, logits, y, spikes, lam):
    """损失 = 交叉熵 + Σ_分支 λ_分支 × 该分支失活前隐藏脉冲的平均发放率（批 × H × T_br）。返回（损失, {分支: 发放率}）。"""
    rates = {br: spikes[br].mean() for br in lam}  # 失活前的平均发放率（各分支按自己的步数平均）
    return ce(logits, y) + sum(lam[br] * rates[br] for br in lam), rates  # 两路分别乘各自的 λ


def fit(struct, settings, n_inputs, train_arrays, ytr, seed, epochs, tcfg, eval_fn=None, checkpoint_every=None):
    """一次拟合。train_arrays: {分支: uint8 脉冲 (n,T,2C)}；ytr: 标签 (n,)。eval_fn(model) 在检查点调用（推理模式），返回该检查点的评估结果。
    返回（模型, 记录, {轮数: 评估结果}）。"""
    t0 = time.perf_counter()  # 计时
    n, bs = int(len(ytr)), int(tcfg["batch_size"])  # 样本数、批大小上限
    reset_rng(seed)  # 重置 Python、NumPy、PyTorch 随机数（模型初始化与失活掩码都用 PyTorch 全局随机流）
    model = nets.build(struct, settings, n_inputs)  # 新建模型
    opt = make_optimizer(model, tcfg["optimizer"])  # 新建优化器
    gen = torch.Generator().manual_seed(seed)  # 独立的打乱随机流
    y = torch.from_numpy(ytr)  # 标签
    lam = {br: float(settings[br]["lambda"]) for br in model.names}  # 各分支的发放率惩罚系数
    ce = nn.CrossEntropyLoss()  # 两类等权
    bounds = batch_bounds(n, bs, False)  # 保留尾批
    loss_log, rate_log, scores, paused = [], [], {}, 0.0  # 记录
    n_steps, n_clip, gmax = 0, 0, 0.0  # 梯度裁剪统计
    for ep in range(1, epochs + 1):  # 逐轮
        paused += power.wait_if_paused()  # 断电保护
        paused += RT.wait_if_paused("worker")  # 本项目暂停开关：每轮开始前是安全点（只认 control\EFF\PAUSE，写带请求与实例标识的确认）
        model.train()  # 训练模式（失活开启）
        perm = torch.randperm(n, generator=gen).numpy()  # 本轮打乱
        tot, rsum = 0.0, {br: 0.0 for br in model.names}  # 累计
        for a, b in bounds:  # 每轮恰好遍历全部样本一次
            idx = perm[a:b]  # 本批
            logits, spikes = model(to_float(train_arrays, idx), train=True)  # 前向
            loss, rates = total_loss(ce, logits, y[idx], spikes, lam)  # 损失（发放率用失活前脉冲）
            opt.zero_grad()  # 清零
            loss.backward()  # 反向
            gn, clipped = clip_grad_global(model)  # 全局梯度范数裁剪（v1.3）
            n_steps += 1; n_clip += int(clipped); gmax = max(gmax, gn)  # 记录
            opt.step()  # 更新
            _finite_or_stop(model, opt, loss, f"{struct} 第 {ep} 轮")  # 检查
            tot += float(loss) * (b - a)  # 累计
            for br in model.names:
                rsum[br] += float(rates[br]) * (b - a)  # 累计
        loss_log.append(tot / n); rate_log.append({br: rsum[br] / n for br in model.names})  # 记录
        if eval_fn is not None and checkpoint_every and ep % checkpoint_every == 0:  # 检查点
            scores[ep] = eval_fn(model)  # 推理模式评估
    rec = {"seed": int(seed), "epochs": int(epochs), "n_train": n, "batch_sizes": [b - a for a, b in bounds], "loss_log": loss_log,
           "train_rate_log": rate_log, "taus": model.taus(), "seconds": time.perf_counter() - t0, "paused_seconds": paused, "device": "cpu",
           "grad_clip": {"max_norm": GRAD_CLIP_NORM, "steps": n_steps, "clipped_steps": n_clip, "max_grad_norm_before_clip": gmax}}  # 记录
    return model, rec, scores  # 返回


def infer(model, arrays, batch=64):
    """推理模式（无失活、二值脉冲）：返回心算概率 (n,) 与 {分支: 隐藏脉冲 uint8 (n,T_br,H)}。"""
    model.eval()  # 推理模式
    n = next(iter(arrays.values())).shape[0]  # 试次数
    probs, spk = [], {br: [] for br in model.names}  # 结果
    with torch.no_grad():  # 不计算梯度
        for i in range(0, n, batch):  # 分块
            idx = np.arange(i, min(i + batch, n))  # 行
            logits, spikes = model(to_float(arrays, idx), train=False)  # 前向
            if not bool(torch.isfinite(logits).all()):  # 分数须有限
                raise ModelFailure("推理分数出现非有限值，已停止")  # 停止
            probs.append(torch.softmax(logits.double(), dim=1)[:, 1].numpy())  # 心算概率
            for br in model.names:
                spk[br].append(spikes[br].numpy().astype(np.uint8))  # 脉冲
    p = np.concatenate(probs) if probs else np.zeros(0)  # 概率
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):  # 概率范围
        raise ModelFailure("推理概率非有限或超出 [0,1]，已停止")  # 停止
    return p, {br: np.concatenate(v) for br, v in spk.items()}  # 返回


def op_counts(model, arrays, hidden_spikes):
    """逐试次运算代理（方案第 5 节，推理模式）：返回 dict，含逐试次 AC、U、c=AC+U、分类型明细，以及 v1.3 第 7 节的逻辑计数（按冻结的逐步算法，不是桌面指令数，不是能量）。
    AC：每个非零输入脉冲 × H；第 t 步的隐藏脉冲在 t+1<T_br 时 × H（循环）；每个隐藏脉冲 × 2（读出）。U：每次 PLIF 神经元更新与每次 LI 读出神经元更新各计 1。"""
    n = next(iter(arrays.values())).shape[0]  # 试次数
    ac = np.zeros(n, dtype=np.int64); detail = {}  # 结果
    U = 2 * model.T  # LI 读出：2 个神经元 × 主时钟步数
    T = model.T  # 主时钟步数
    logical = {"li_bias_adds": 2 * T, "li_leak_mults": 2 * T, "li_addsub": 4 * T,
               "window_avg_adds": 2 * (T - 1), "window_avg_mults": 2}  # 读出部分的逻辑计数（v1.3 第 7 节定义；每试次固定）
    for br in model.names:  # 逐分支
        H = model.branch[br].n_hidden  # 规模
        Tb = model.steps[br]  # 该分支实际执行的步数
        s_in = arrays[br].reshape(n, -1).sum(1).astype(np.int64)  # 输入脉冲总数
        hs = hidden_spikes[br]  # (n,T,H)
        h_all = hs.reshape(n, -1).sum(1).astype(np.int64)  # 隐藏脉冲总数
        h_last = hs[:, -1, :].reshape(n, -1).sum(1).astype(np.int64)  # 最后一步的隐藏脉冲（没有下一次循环更新）
        ac_in, ac_rec, ac_out = s_in * H, (h_all - h_last) * H, h_all * 2  # 三类累加
        ac += ac_in + ac_rec + ac_out  # 合计
        U += H * Tb  # PLIF 更新次数
        detail[br] = {"input_spikes": s_in, "hidden_spikes": h_all, "ac_input": ac_in, "ac_recurrent": ac_rec, "ac_readout": ac_out,
                      "plif_updates": H * Tb, "firing_rate": h_all / float(H * Tb),
                      "plif_bias_adds": H * Tb, "plif_leak_mults": H * Tb, "plif_addsub": 2 * H * Tb, "plif_compares": H * Tb,
                      "zero_input_spike_trial": (s_in == 0), "zero_hidden_spike_trial": (h_all == 0)}  # 明细（零脉冲标记：均值即接受试次中的比例）
    return {"AC": ac, "U": int(U), "c": ac + U, "detail": detail, "logical": logical}  # 返回
