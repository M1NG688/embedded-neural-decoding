"""SNN-02 的建网、一次拟合与推理（补充方案 v0.3.1 第 3 节；训练规则沿用 SNN-01 v1.3）。
Adam、批大小 32、保留尾批、种子与确定性同 SNN-01；全局梯度范数裁剪 1.0（float64）；损失、梯度、参数、Adam 状态、全部 k 的有限值与范围检查；
路线一沿用参照网络的权重范数约束（A-I、C-FEAT-I 的 EEGNet 部分同 R1-A / R1-C-FEAT；B-I 同 R2-B，没有约束）与尾批规则（fNIRSNet 有 BN，单样本尾批并入前一批）。
损失 = CE + λ·r（单分支：r 为各 PLIF 层发放率的等权平均）；C-FEAT：CE + λ_A·r_A + λ_B·r_B。"""
import time  # 计时
import numpy as np  # 数组
import torch  # 张量
from torch import nn  # 损失
from mlpipe.models import ModelFailure  # 数值失败
from dlpipe.train import batch_bounds, reset_rng  # 与第二阶段相同的批边界与随机数重置
from dlpipe.nets import Net, apply_max_norm  # 分类头与权重范数约束
from dlpipe import power  # 断电保护
from snnpipe.train import make_optimizer, clip_grad_global, GRAD_CLIP_NORM  # SNN-01 的优化器与梯度裁剪（只读复用）
from snnpipe import runtime as RT  # 暂停安全点
from . import nets as N  # 网络
from . import config as C2  # 臂定义
from . import control as CT  # 带重试的暂停确认


def build(arm, setting, inherit, dlp):
    """按臂、设置（候选或 C-FEAT 设置）与路线一继承的第二阶段超参数建网络。"""
    e = dlp["route1"]["eeg_branch"]  # R1-A 的固定核长与池化

    def eegnet(tau0):
        F1, D, F2 = inherit["R1-A"]["F1_D_F2"]  # 继承的网络大小
        return N.spiking_eegnet(30, 1000, F1, D, F2, e["temporal_kernel"], e["pool1"], e["separable_kernel"], e["pool2"], inherit["R1-A"]["dropout"], tau0)  # S2A-I 骨架

    def fnirsnet(tau0):
        return N.SpikingFNIRSNet(72, 100, inherit["R2-B"]["F1"], inherit["R2-B"]["F2"], tau0)  # S2B-I 骨架

    if arm == "S2A-I":
        return Net(eegnet(setting["tau0"]))  # 骨架 + Dense
    if arm == "S2B-I":
        return Net(fnirsnet(setting["tau0"]))  # 骨架 + Dense
    if arm == "S2C-FEAT-I":
        return N.feat_fusion_r1(eegnet(setting["A"]["tau0"]), fnirsnet(setting["B"]["tau0"]))  # 拼接 + Dense
    if arm == "S2A-II":
        return N.SNetA2(setting["K"], setting["rec2"], setting["tau0"])  # 返回
    if arm == "S2B-II":
        return N.SNetB2(setting["rec1"], setting["tau0"])  # 返回
    if arm == "S2C-FEAT-II":
        return N.SNetC2(setting["A"]["K"], setting["A"]["rec2"], setting["B"]["rec1"], setting["A"]["tau0"])  # 返回
    raise RuntimeError(f"未知的臂 {arm}")  # 停止


def forward(model, arm, batch, train):
    """统一的前向：返回两类分数 (批, 2)。路线一用 nn.Module 的训练/推理状态控制失活与 BN；路线二由 train 控制失活掩码。"""
    model.train(train)  # 状态（推理态下 BN 用运行统计、失活关闭）
    if arm in ("S2A-I", "S2B-I"):
        return model(batch["x"])  # 返回
    if arm == "S2C-FEAT-I":
        return model(batch["xe"], batch["xn"])  # EEG 在前
    return model(batch, train=train)  # 路线二


def rate_penalty(model, arm, setting):
    """发放率惩罚（失活前脉冲；各层按本层神经元 × 本层实际更新步数平均，层间等权）。"""
    if arm == "S2C-FEAT-I":
        rA = torch.stack(N.layer_rates(model.eeg)).mean(); rB = torch.stack(N.layer_rates(model.nirs)).mean()  # 两分支
        return setting["lambda_A"] * rA + setting["lambda_B"] * rB, {"A": float(rA), "B": float(rB)}  # 返回
    if arm == "S2C-FEAT-II":
        r = model.branch_rates()  # 两分支
        return setting["lambda_A"] * r["A"] + setting["lambda_B"] * r["B"], {k: float(v) for k, v in r.items()}  # 返回
    r = N.mean_rate(model)  # 单分支
    return setting["lambda"] * r, {"all": float(r)}  # 返回


def finite_or_stop(model, opt, loss, where):
    """损失、参数、梯度、Adam 状态、浮点缓冲（BN 的 running_mean / running_var 等）有限；全部 PLIF 层与 LI 读出的 k = sigmoid(a) 在 (0,1) 内。"""
    bad = not bool(torch.isfinite(loss))  # 损失
    for name, b in model.named_buffers():  # BN 运行统计等浮点缓冲（推理时会用到，不能只靠分数检查兜底）
        if b.is_floating_point() and not bool(torch.isfinite(b).all()):
            raise ModelFailure(f"缓冲 {name} 出现非有限值：" + where)  # 停止
    for p in model.parameters():
        bad |= not bool(torch.isfinite(p).all()) or (p.grad is not None and not bool(torch.isfinite(p.grad).all()))  # 参数与梯度
        for v in opt.state.get(p, {}).values():
            if torch.is_tensor(v) and v.is_floating_point():
                bad |= not bool(torch.isfinite(v).all())  # Adam 状态
    for name, p in model.named_parameters():
        if name.endswith(".a") or name.endswith("a_o"):  # PLIF 与 LI 的参数
            k = float(torch.sigmoid(p.detach()))  # k
            bad |= not (0.0 < k < 1.0)  # 饱和视为非法
    if bad:
        raise ModelFailure("出现非有限值或 k 超出 (0,1)：" + where)  # 停止


def fit(arm, setting, inherit, dlp, data, ytr, seed, epochs, eval_fn=None, checkpoint_every=None):
    """一次拟合。data: inputs.Inputs（被接受的训练试次）；返回（模型, 记录, {轮数: 检查点评估结果}）。"""
    t0 = time.perf_counter()  # 计时
    tcfg = dlp["training"]  # 优化器与批大小（同 SNN-01）
    n, bs = int(len(ytr)), int(tcfg["batch_size"])  # 样本数、批大小
    reset_rng(seed)  # 模型初始化与失活掩码用 PyTorch 全局随机流
    model = build(arm, setting, inherit, dlp)  # 新建
    opt = make_optimizer(model, tcfg["optimizer"])  # Adam
    gen = torch.Generator().manual_seed(seed)  # 打乱随机流
    y = torch.from_numpy(ytr)  # 标签
    ce = nn.CrossEntropyLoss()  # 两类等权
    bounds = batch_bounds(n, bs, arm in ("S2B-I", "S2C-FEAT-I"))  # fNIRSNet 的 BN：单样本尾批并入前一批（同 R2）
    maxnorm = arm in ("S2A-I", "S2C-FEAT-I")  # EEGNet 部分的权重范数约束（同 R1）
    loss_log, rate_log, scores, paused = [], [], {}, 0.0  # 记录
    n_steps, n_clip, gmax = 0, 0, 0.0  # 裁剪统计
    for ep in range(1, epochs + 1):  # 逐轮
        paused += power.wait_if_paused() + CT.wait_if_paused("worker")  # 每轮开始前是安全点
        perm = torch.randperm(n, generator=gen).numpy()  # 打乱
        tot, rsum = 0.0, {}  # 累计
        for a, b in bounds:  # 每轮恰好遍历全部样本一次
            idx = perm[a:b]  # 本批
            logits = forward(model, arm, data.batch(idx), True)  # 前向（训练态）
            pen, rates = rate_penalty(model, arm, setting)  # 发放率惩罚
            loss = ce(logits, y[idx]) + pen  # 损失
            opt.zero_grad(); loss.backward()  # 反向
            gn, clipped = clip_grad_global(model)  # 全局范数裁剪（float64）
            n_steps += 1; n_clip += int(clipped); gmax = max(gmax, gn)  # 记录
            opt.step()  # 更新
            if maxnorm:
                apply_max_norm(model)  # 权重范数约束
            finite_or_stop(model, opt, loss, f"{arm} 第 {ep} 轮")  # 检查
            tot += float(loss) * (b - a)  # 累计
            for k, v in rates.items():
                rsum[k] = rsum.get(k, 0.0) + v * (b - a)  # 累计
        loss_log.append(tot / n); rate_log.append({k: v / n for k, v in rsum.items()})  # 记录
        if eval_fn is not None and checkpoint_every and ep % checkpoint_every == 0:  # 检查点
            scores[ep] = eval_fn(model)  # 推理态评估
    rec = {"seed": int(seed), "epochs": int(epochs), "n_train": n, "batch_sizes": [b - a for a, b in bounds], "loss_log": loss_log,
           "train_rate_log": rate_log, "seconds": time.perf_counter() - t0, "paused_seconds": paused, "device": "cpu",
           "grad_clip": {"max_norm": GRAD_CLIP_NORM, "steps": n_steps, "clipped_steps": n_clip, "max_grad_norm_before_clip": gmax}}  # 记录
    return model, rec, scores  # 返回


def infer(model, arm, data, batch=64):
    """推理态：返回心算概率 (n,) 与每个 PLIF 层的逐试次脉冲统计 [{"counts", "last", "shape"}]（运算计数用）。"""
    n = data.n  # 试次数
    probs, layers = [], None  # 结果
    with torch.no_grad():
        for i in range(0, n, batch):
            idx = np.arange(i, min(i + batch, n))  # 行
            logits = forward(model, arm, data.batch(idx), False)  # 推理态
            if not bool(torch.isfinite(logits).all()):
                raise ModelFailure("推理分数出现非有限值，已停止")  # 停止
            probs.append(torch.softmax(logits.double(), dim=1)[:, 1].numpy())  # 心算概率
            mods = N.plif_modules(model)  # 全部 PLIF 层
            if layers is None:
                layers = [{"counts": [], "last": [], "steps": [], "shape": m.shape} for m in mods]  # 初始化
            for L, m in zip(layers, mods):
                L["counts"].append(m.counts.numpy()); L["last"].append(getattr(m, "last", torch.zeros_like(m.counts)).numpy())  # 记录
                L["steps"].append(getattr(m, "step_counts", m.counts[:, None]).numpy())  # 每步脉冲数（路线一池化计数用）
    p = np.concatenate(probs) if probs else np.zeros(0)  # 概率
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
        raise ModelFailure("推理概率非有限或超出 [0,1]，已停止")  # 停止
    for L in layers or []:
        L["counts"] = np.concatenate(L["counts"]).astype(np.int64); L["last"] = np.concatenate(L["last"]).astype(np.int64)  # 合并
        L["steps"] = np.concatenate(L["steps"]).astype(np.int64)  # (试次, 步)
    return p, layers or []  # 返回
