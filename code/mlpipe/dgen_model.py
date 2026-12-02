"""D 路线的生成器（DGEN-01 v1.2 第 5、6 节）：网络结构、训练、生成。生成器内部用 float32，CPU 确定性运行。"""
import hashlib  # 权重哈希
import time  # 计时
import numpy as np  # 数值计算
import torch  # 神经网络
from torch import nn  # 网络层
from .models import ModelFailure  # 与 ABC 共用的失败类型

LAT = 32  # 潜向量维数


class Generator(nn.Module):
    """脑电编码器 + fNIRS 编码器（只在训练时用）+ 共享的条件层与解码器。"""

    def __init__(self):
        super().__init__()  # 初始化父类
        self.enc_e = nn.Sequential(nn.Conv1d(6, 16, 5, padding=2), nn.ReLU(), nn.Conv1d(16, 16, 5, padding=2), nn.ReLU(),
                                   nn.Flatten(), nn.Linear(320, LAT))  # 脑电编码器：6×20 → 32
        self.enc_n = nn.Sequential(nn.Flatten(), nn.Linear(200, 64), nn.ReLU(), nn.Linear(64, LAT))  # fNIRS 编码器：2×100 → 32
        self.cond = nn.Sequential(nn.Linear(LAT + 2, 32), nn.ReLU())  # 条件层：潜向量 + 二维坐标
        self.dec = nn.Linear(32, 200)  # 解码器：输出 2×100

    def decode(self, z, xy):
        """共享的条件层与解码器。"""
        return self.dec(self.cond(torch.cat([z, xy], dim=1))).view(-1, 2, 100)  # 拼接坐标后解码并变形

    def forward(self, x, xy):
        """部署时的路径：脑电 → 潜向量 → 解码。"""
        return self.decode(self.enc_e(x), xy)  # 生成


def deployed_parameter_count(model):
    """部署部分（脑电编码器、条件层、解码器）的参数个数。"""
    return sum(p.numel() for m in (model.enc_e, model.cond, model.dec) for p in m.parameters())  # 求和


def macs_per_channel():
    """每个（试验，通道）部署路径的乘加次数，按各层形状计算（不含激活函数）。"""
    conv1 = 16 * 6 * 5 * 20  # 第一层卷积：输出 16 路 × 输入 6 路 × 核 5 × 20 个位置
    conv2 = 16 * 16 * 5 * 20  # 第二层卷积
    lin = 320 * LAT  # 编码器的线性层
    cond = (LAT + 2) * 32  # 条件层
    dec = 32 * 200  # 解码器
    return conv1 + conv2 + lin + cond + dec  # 合计


def constants_record(consts):
    """标准化常数的可读记录（写进生成器记录，供核对继承关系）。"""
    return {"in_mean": [float(v) for v in consts["in_mean"]], "in_std": [float(v) for v in consts["in_std"]],
            "y_std": [float(v) for v in consts["y_std"]], "flags": consts["flags"]}  # 转成列表


def save_generator(path, model, consts):
    """保存一个生成器的权重和标准化常数。"""
    torch.save({"state_dict": model.state_dict(), "in_mean": consts["in_mean"], "in_std": consts["in_std"], "y_std": consts["y_std"]}, path)  # 写文件


def weights_sha(model):
    """全部权重的哈希，用于核对“续训起点与基础生成器逐位相同”等。"""
    h = hashlib.sha256()  # 新建哈希
    for k, v in sorted(model.state_dict().items()):  # 按名称排序
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())  # 名称与数值
    return h.hexdigest()  # 返回


def _setup_torch(threads):
    """固定线程数并开启确定性算法。"""
    torch.set_num_threads(threads)  # 线程数
    torch.use_deterministic_algorithms(True)  # 确定性算法


def fit_constants(X, Y, floor):
    """由训练样本计算标准化常数：6 路输入各一个均值和标准差；HbO、HbR 目标各一个总体标准差（ddof=0）。
    目标缩放时只除以标准差，不减目标均值（见 prepare）。"""
    mu = X.mean(axis=(0, 2))  # 每路输入的均值（对样本和时间格平均）
    sd = X.std(axis=(0, 2))  # 每路输入的标准差
    flags = {"input_std_below_floor": int((sd <= floor).sum())}  # 记录触及下限的路数
    sd = np.where(sd <= floor, 1.0, sd)  # 低于下限取 1
    ysd = Y.std(axis=(0, 2))  # 目标的总体标准差：对样本和 100 个时间点合在一起计算，HbO、HbR 各一个
    if not (ysd > floor).all():  # 任一色团的标准差不大于下限（或非有限）：训练数据异常
        raise ModelFailure("生成目标的标准差低于下限，已停止：HbO %.3g，HbR %.3g" % (ysd[0], ysd[1]))  # 停止
    return {"in_mean": mu, "in_std": sd, "y_std": ysd, "flags": flags}  # 返回常数


def prepare(X, Y, xy, consts):
    """按常数标准化并裁剪，转成 float32 张量。"""
    xs = np.clip((X - consts["in_mean"][None, :, None]) / consts["in_std"][None, :, None], -5, 5)  # 输入标准化并裁剪
    out = [torch.tensor(xs, dtype=torch.float32), torch.tensor(xy, dtype=torch.float32)]  # 输入与坐标
    if Y is not None:  # 训练时还有目标
        ys = np.clip(Y / consts["y_std"][None, :, None], -5, 5)  # 目标除以标准差（不减均值）后裁剪；编码器输入与损失都用这一份
        out.append(torch.tensor(ys, dtype=torch.float32))  # 加入
    return out  # 返回张量列表


def _loss(model, x, xy, y):
    """总损失 = 生成误差 + 自编码误差 + 0.1×余弦项 + 0.05×潜向量误差（DGEN-01 v1.1 第 5 节的精确定义）。"""
    e = model.enc_e(x)  # 脑电潜向量
    x0 = model.enc_n(y)  # fNIRS 潜向量
    l_gen = ((model.decode(e, xy) - y) ** 2).mean()  # 对 批次×2×100 平均
    l_ae = ((model.decode(x0, xy) - y) ** 2).mean()  # 同上
    cos = (e * x0).sum(dim=1) / torch.clamp(e.norm(dim=1) * x0.norm(dim=1), min=1e-8)  # 逐样本余弦，分母下限 1e−8
    l_cos = (1.0 - cos).mean()  # 对批次平均
    l_lat = ((x0 - e) ** 2).mean()  # 对 批次×32 平均
    return l_gen + l_ae + 0.1 * l_cos + 0.05 * l_lat, (l_gen.item(), l_ae.item(), l_cos.item(), l_lat.item())  # 返回总损失与分项


def train_stage(model, tensors, ids, lr, epochs, batch, weight_decay, rng_gen, log, trace=None):
    """一个训练阶段：新建 Adam；样本按稳定编号排序后由训练随机流打乱分批；出现非有限值立即停止。
    trace 不为空时，逐批记下该批样本的稳定编号（只供自检核对批次成员）。"""
    x, xy, y = tensors  # 输入、坐标、目标
    order = np.lexsort(tuple(ids[:, k] for k in reversed(range(ids.shape[1]))))  # 按稳定编号排序（被试、段、试验、通道）
    x, xy, y = x[order], xy[order], y[order]  # 重排
    sid = ids[order]  # 排序后的稳定编号
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)  # 每个阶段新建优化器
    n = x.shape[0]  # 样本数
    n_batches = 0  # 实际更新次数
    for ep in range(epochs):  # 逐轮
        perm = torch.randperm(n, generator=rng_gen)  # 由训练随机流打乱
        tot = np.zeros(5)  # 本轮损失累计
        for i in range(0, n, batch):  # 逐批，最后一个不满的批次保留
            idx = perm[i:i + batch]  # 本批样本
            if trace is not None:  # 自检用
                trace.append(sid[idx.numpy()].copy())  # 记下本批的稳定编号
            loss, parts = _loss(model, x[idx], xy[idx], y[idx])  # 计算损失
            if not torch.isfinite(loss):  # 损失非有限
                raise ModelFailure("生成器训练损失出现非有限值")  # 停止
            opt.zero_grad()  # 清零梯度
            loss.backward()  # 反向传播
            for p in model.parameters():  # 检查梯度
                if p.grad is not None and not torch.isfinite(p.grad).all():  # 梯度非有限
                    raise ModelFailure("生成器梯度出现非有限值")  # 停止
            opt.step()  # 更新
            for p in model.parameters():  # 检查权重
                if not torch.isfinite(p).all():  # 权重非有限
                    raise ModelFailure("生成器权重出现非有限值")  # 停止
            n_batches += 1  # 计数
            tot += np.array([loss.item(), *parts]) * len(idx)  # 按样本数累计
        log.append({"epoch": ep + 1, "loss": tot[0] / n, "l_gen": tot[1] / n, "l_ae": tot[2] / n, "l_cos": tot[3] / n, "l_lat": tot[4] / n})  # 记录本轮平均损失
    return {"n_samples": int(n), "n_updates": n_batches}  # 返回样本数与更新次数


def train_from_scratch(pre_data, ft_data, cfg, seed):
    """跨被试生成器：先计算常数（预训练集与微调集合并），再预训练、微调。pre_data/ft_data 是 (X, Y, xy, ids)。"""
    _setup_torch(cfg["cpu_threads"])  # 线程与确定性
    t0 = time.perf_counter()  # 计时
    Xall = np.concatenate([pre_data[0], ft_data[0]]); Yall = np.concatenate([pre_data[1], ft_data[1]])  # 合并
    consts = fit_constants(Xall, Yall, 1e-12)  # 常数，在两个阶段中保持不变
    torch.manual_seed(seed)  # 初始化用模型训练种子
    model = Generator()  # 新建网络（PyTorch 默认初始化）
    init_sha = weights_sha(model)  # 初始权重哈希
    rng_gen = torch.Generator().manual_seed(seed)  # 批次顺序的训练随机流
    log = []  # 训练日志
    sp = train_stage(model, prepare(*pre_data[:3], consts), pre_data[3], cfg["pretrain"]["lr"], cfg["pretrain"]["epochs"],
                     cfg["batch_size_channel_trials"], cfg["weight_decay"], rng_gen, log)  # 预训练（运动想象段）
    sf = train_stage(model, prepare(*ft_data[:3], consts), ft_data[3], cfg["finetune"]["lr"], cfg["finetune"]["epochs"],
                     cfg["batch_size_channel_trials"], cfg["weight_decay"], rng_gen, log)  # 微调（心算段）
    rec = {"seed": seed, "init_weights_sha256": init_sha, "final_weights_sha256": weights_sha(model),
           "stage_pretrain": sp, "stage_finetune": sf, "loss_log": log, "seconds": time.perf_counter() - t0,
           "threads": torch.get_num_threads(), "init": "PyTorch_default", "adam": {"betas": [0.9, 0.999], "eps": 1e-8}}  # 记录
    return model, consts, rec  # 返回


def finetune_copy(base_model, base_consts, data, cfg, seed, base_id):
    """被试内续训：复制基础生成器的权重、继承其常数、新建优化器，只训练一个阶段。"""
    _setup_torch(cfg["cpu_threads"])  # 线程与确定性
    t0 = time.perf_counter()  # 计时
    model = Generator()  # 新建网络
    model.load_state_dict(base_model.state_dict())  # 复制基础生成器的权重
    start_sha = weights_sha(model)  # 起点权重哈希（应与基础生成器相同）
    rng_gen = torch.Generator().manual_seed(seed)  # 本变体的训练随机流
    log = []  # 日志
    st = train_stage(model, prepare(*data[:3], base_consts), data[3], cfg["t2_own_finetune"]["lr"], cfg["t2_own_finetune"]["epochs"],
                     cfg["batch_size_channel_trials"], cfg["weight_decay"], rng_gen, log)  # 续训
    rec = {"seed": seed, "base_generator_id": base_id, "start_weights_sha256": start_sha, "base_weights_sha256": weights_sha(base_model),
           "final_weights_sha256": weights_sha(model), "stage_own_finetune": st, "loss_log": log,
           "seconds": time.perf_counter() - t0, "threads": torch.get_num_threads(), "constants": "inherited_from_base"}  # 记录
    return model, base_consts, rec  # 常数原样继承


def generate(model, consts, X, xy):
    """生成：输入 样本 × 6 × 20，输出 样本 × 2 × 100（微摩尔每升，float64）。"""
    with torch.no_grad():  # 不需要梯度
        x, c = prepare(X, None, xy, consts)  # 标准化、裁剪、转 float32
        out = model(x, c).double().numpy()  # 前向并转回 float64
    return out * consts["y_std"][None, :, None]  # 乘回目标标准差
