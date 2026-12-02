"""SNN-03 的建网、拟合与推理（阶段 2 细则）。"""  # 模块说明
import time  # 计时
import numpy as np  # 数组
import torch  # 张量
from torch import nn  # 损失
from mlpipe.models import ModelFailure  # 数值失败
from dlpipe.train import batch_bounds, reset_rng  # 批边界与随机数
from .nets3 import SNetA3, SNetB3  # 网络

WARM_EPOCHS = 20  # ANN 预热轮数
BAND_LOW = 0.01  # 发放率下带
BAND_HIGH = 0.25  # 发放率上带


def build(arm, setting, input_shape=None):  # 建网，直接调用时沿用 D0 默认尺寸
    """A/B 主臂用 N3；PLIF 臂用 mode='plif'。"""  # 函数说明
    mode = "plif" if arm.endswith("-PLIF") else "n3"  # 模式
    dims = {} if input_shape is None else dict(zip(("C", "T"), input_shape[-2:]))  # 通道数与时间长度
    if arm in ("S3-A", "S3-A-PLIF"):  # A 组
        return SNetA3(M=setting["M"], G=setting["G"], K=setting["K"], mode=mode, **dims)  # 返回
    if arm in ("S3-B", "S3-B-PLIF"):  # B 组
        return SNetB3(M=setting["M"], G=setting["G"], K=setting["K"], mode=mode, **dims)  # 返回
    raise ValueError(f"未知训练臂：{arm}")  # 停止


def forward(model, batch):  # 前向
    return model(batch["x"])  # 输入 (B,1,C,T)


def rate_penalty(model, mu):  # 两侧带状惩罚
    r = model.last_rate_tensor  # 逐通道发放率
    pen = torch.relu(BAND_LOW - r).pow(2) + torch.relu(r - BAND_HIGH).pow(2)  # 两侧
    return mu * pen.mean(), float(model.last_rate)  # 返回惩罚与层发放率


def _check_finite(model, loss):  # 有限值检查
    if not bool(torch.isfinite(loss)):  # 损失
        raise ModelFailure("训练损失非有限，已停止")  # 停止
    for p in model.parameters():  # 参数
        if not bool(torch.isfinite(p).all()):  # 非有限
            raise ModelFailure("参数出现非有限值，已停止")  # 停止
        if p.grad is not None and not bool(torch.isfinite(p.grad).all()):  # 梯度
            raise ModelFailure("梯度出现非有限值，已停止")  # 停止


def _epoch(model, opt, data, y, bounds, mu):  # 一轮训练
    n = len(y)  # 样本数
    perm = torch.randperm(n)  # 打乱
    ce = nn.CrossEntropyLoss()  # 损失
    total, rate = 0.0, 0.0  # 累计
    for a, b in bounds:  # 逐批
        idx = perm[a:b]  # 本批
        logits = forward(model, data.batch(idx.numpy()))  # 前向
        pen, rate = rate_penalty(model, mu)  # 惩罚
        loss = ce(logits, y[idx]) + pen  # 总损失
        opt.zero_grad()  # 清梯度
        loss.backward()  # 反向
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 裁剪
        _check_finite(model, loss)  # 检查
        opt.step()  # 更新
        total += float(loss) * (b - a)  # 累计
    return total / n, rate  # 返回


def fit(arm, setting, data, ytr, seed, epochs, eval_fn=None, checkpoint_every=None):  # 一次拟合
    """顺序：标定 → 可选 ANN 预热 → N3 正式训练 → 第 5 轮死网检查。"""  # 函数说明
    t0 = time.perf_counter()  # 总计时
    reset_rng(seed)  # 初始化随机流
    model = build(arm, setting, data.shapes["x"])  # 按当前数据尺寸建网
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)  # Adam
    n = int(len(ytr))  # 样本数
    y = torch.from_numpy(ytr)  # 标签
    bounds = batch_bounds(n, 32, False)  # 批边界
    xcal = data.batch(np.arange(min(256, n)))["x"]  # 标定批
    calib_alpha, calib_rate = model.calibrate(xcal)  # 标定
    warm_seconds = 0.0  # 预热耗时
    if setting.get("warm"):  # 预热
        t_warm = time.perf_counter()  # 开始
        model.set_mode("ann")  # ANN
        for _ in range(WARM_EPOCHS):  # 20 轮
            _epoch(model, opt, data, y, bounds, 10.0)  # 固定 μ
        model.set_mode("n3")  # 回到 N3
        model.calibrate(xcal)  # 重新标定
        warm_seconds = time.perf_counter() - t_warm  # 记录
    loss_log, rate_log, scores = [], [], {}  # 记录
    recalibrated = False  # 死网标记
    for ep in range(1, epochs + 1):  # 逐轮
        mu = 10.0 * min(1.0, (ep - 1) / 9.0)  # μ 前 10 轮升到 10
        loss, rate = _epoch(model, opt, data, y, bounds, mu)  # 一轮
        loss_log.append(loss); rate_log.append(rate)  # 记录
        if ep == 5 and rate < 0.005:  # 第 5 轮死网
            model.recalibrate_dead(xcal)  # 重新标定一次
            recalibrated = True  # 标记
        if eval_fn is not None and checkpoint_every and ep % checkpoint_every == 0:  # 检查点
            scores[ep] = eval_fn(model)  # 评估
    rec = {"seed": int(seed), "epochs": int(epochs), "n_train": n, "batch_sizes": [b - a for a, b in bounds],
           "loss_log": loss_log, "train_rate_log": rate_log, "checkpoints": sorted(scores),
           "seconds": time.perf_counter() - t0, "warm_seconds": warm_seconds, "recalibrated": recalibrated,
           "calib_alpha": float(calib_alpha), "calib_rate": float(calib_rate)}  # 记录
    return model, rec, scores  # 返回


def infer(model, data, batch=64):  # 推理
    """返回 p_MA (n,) 与单个神经元层的逐试次脉冲数。"""  # 函数说明
    n = data.n  # 试次数
    probs, counts = [], []  # 结果
    with torch.no_grad():  # 只前向
        for i in range(0, n, batch):  # 逐批
            idx = np.arange(i, min(i + batch, n))  # 行
            logits = forward(model, data.batch(idx))  # 前向
            probs.append(torch.softmax(logits.double(), dim=1)[:, 1].numpy())  # 第 2 类概率
            counts.append(model.last_spikes.numpy())  # 本批脉冲数
    p = np.concatenate(probs) if probs else np.zeros(0)  # 概率
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):  # 检查
        raise ModelFailure("推理概率非有限或超出 [0,1]，已停止")  # 停止
    layers = [{"counts": np.concatenate(counts).astype(np.int64), "shape": (model.T, model.n_ch)}] if counts else []  # 单层
    return p, layers  # 返回
