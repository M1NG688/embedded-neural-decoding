"""训练（DL-01 v1.1 第 5 节；增补件 A1 第 2.2、8 节）：每次拟合重置随机数、新建模型与优化器；保留尾批（路线 2 的单样本尾批重分配）；
路线 1 每次更新后施加权重范数上限；按检查点在验证数据上评估（推理模式、不计算梯度、BN 缓冲不变）；每步一次同步的有限值检查。"""
import random  # Python 随机数
import time  # 计时
import numpy as np  # 数值计算
import torch  # 张量
from torch import nn  # 损失
from mlpipe.models import ModelFailure  # 与第一阶段相同的失败类型
from . import nets  # 网络
from . import config as CF  # 结构的输入顺序
from . import power  # 断电保护

IMPL = {"temporal_conv": "conv1d_v1", "adam_cuda": "fused", "adam_cpu": "foreach", "finite_check": "fused_flag_one_sync_per_step_v1",
        "route2_tail_batch": "move_one_from_previous_v1"}  # 实现版本标签（断点续跑时须一致）


def setup_device(cpu_threads=None):
    """确定性与精度设置；返回可用的 GPU 设备（没有则为 CPU）。必须在任何 CUDA 运算之前调用。"""
    torch.use_deterministic_algorithms(True, warn_only=False)  # 不确定算法直接报错
    torch.backends.cudnn.benchmark = False  # 关闭自动调优
    torch.backends.cuda.matmul.allow_tf32 = False  # 关闭 TF32
    torch.backends.cudnn.allow_tf32 = False  # 关闭 TF32
    torch.set_float32_matmul_precision("highest")  # 最高精度
    if cpu_threads is not None:  # CPU 训练线程数固定并记录
        torch.set_num_threads(int(cpu_threads))  # 设置
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备


def environment():
    """运行环境记录（逐位复现只承诺同一环境）。"""
    import scipy, sklearn  # 版本
    env = {"torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "cuda_available": torch.cuda.is_available(),
           "cpu_threads": torch.get_num_threads(), "impl": IMPL}  # 版本与实现标签
    if torch.cuda.is_available():  # GPU
        env["gpu"] = torch.cuda.get_device_name(0)  # 型号
        try:
            import subprocess  # 查询驱动
            env["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip()  # 驱动版本
        except Exception as exc:  # 查询失败
            env["driver"] = "unavailable: " + type(exc).__name__  # 记录
    return env  # 返回


def reset_rng(seed):
    """在建立模型之前，用本次种子重置 Python、NumPy、PyTorch CPU 与 CUDA 的随机数。"""
    random.seed(seed)  # Python
    np.random.seed(seed % (2 ** 32))  # NumPy
    torch.manual_seed(seed)  # PyTorch CPU 与全部 CUDA 设备


def batch_bounds(n, bs, fix_single):
    """每轮的批边界（保留尾批）。fix_single 为真（路线 2）时，若最后一批只有 1 个试验，从前一批移一个过去：[32,1]→[31,2]。"""
    bounds = [(i, min(i + bs, n)) for i in range(0, n, bs)]  # 保留尾批
    if fix_single and len(bounds) >= 2 and bounds[-1][1] - bounds[-1][0] == 1:  # 单样本尾批
        a, b = bounds[-2]  # 前一批
        bounds[-2] = (a, b - 1)  # 前一批少一个
        bounds[-1] = (b - 1, n)  # 末批多一个
    return bounds  # 返回


class FiniteFlag:
    """每步的有限值标志：本步损失、更新前梯度、更新后参数、Adam 状态、BN 缓冲各自检查，累计到一个标志，每步只同步一次。"""

    def __init__(self, device):
        self.found = torch.zeros(1, device=device)  # 非有限标志（>0 表示出现非有限值）
        self.cuda = device.type == "cuda"  # 是否在 GPU 上
        self.one = torch.ones(1, device=device)  # 缩放因子 1（乘以 1 不改变任何值）

    def add(self, tensors):
        """把一组张量的有限性计入标志。GPU 上用 PyTorch 的批量检查内核（乘以 1.0，数值逐位不变）；CPU 上逐个检查。"""
        ts = [t for t in tensors if t is not None and t.is_floating_point()]  # 浮点张量
        if not ts:  # 没有
            return  # 返回
        if self.cuda:  # GPU：一次批量检查
            torch._amp_foreach_non_finite_check_and_unscale_(ts, self.found, self.one)  # 有非有限值时把 found 置 1
        else:  # CPU：逐个
            for t in ts:  # 逐个张量
                self.found += (~torch.isfinite(t)).any().float()  # 累计

    def raise_if_bad(self, what):
        """一次同步：出现非有限值即停止。"""
        if float(self.found.item()) > 0:  # 同步
            raise ModelFailure("出现非有限值：" + what)  # 停止
        self.found.zero_()  # 清零


def predict_proba(model, X, batch=512):
    """推理模式下给出心算类的概率（float64）。X 为输入张量的元组。BN 用滑动统计量，失活关闭，不计算梯度。
    logits 或概率出现非有限值、概率超出 [0, 1] 时立即停止（不转成普通类别，不进入选参或测试结果）。"""
    model.eval()  # 推理模式
    out = []  # 结果
    with torch.no_grad():  # 不计算梯度
        n = X[0].shape[0]  # 样本数
        for i in range(0, n, batch):  # 分块
            logits = model(*[x[i:i + batch] for x in X])  # 前向
            if not bool(torch.isfinite(logits).all()):  # logits 非有限
                raise ModelFailure("推理输出（logits）出现非有限值，已停止")  # 停止
            out.append(torch.softmax(logits, dim=1)[:, 1].double().cpu())  # 心算类概率
    p = torch.cat(out).numpy() if out else np.zeros(0)  # 合并
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):  # 概率范围
        raise ModelFailure("推理概率非有限或超出 [0, 1]，已停止")  # 停止
    return p  # 返回


def make_optimizer(model, o, device):
    """Adam：GPU 上用合并实现（fused=True，不可用即报错，不静默退回）；CPU 上显式用 foreach=True、fused=False（S1-1）。"""
    args = dict(lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"], weight_decay=o["weight_decay"])  # 超参数
    if device.type == "cuda":  # GPU
        return torch.optim.Adam(model.parameters(), fused=True, **args)  # 合并实现（失败会抛错）
    return torch.optim.Adam(model.parameters(), foreach=True, fused=False, **args)  # CPU：显式 foreach 实现


def fit(struct, cand, cfg, Xtr, ytr, seed, epochs, tcfg, device, eval_fn=None, checkpoint_every=None):
    """一次拟合。Xtr: 训练输入张量元组（已在 device 上），ytr: 标签张量（0/1）。
    eval_fn(model) 在每个检查点被调用（推理模式），返回该检查点的验证成绩。返回（模型, 记录, 检查点成绩）。"""
    t0 = time.perf_counter()  # 计时
    route2 = struct.startswith("R2")  # 路线 2：单样本尾批重分配
    n, bs = int(ytr.shape[0]), int(tcfg["batch_size"])  # 样本数、批大小上限
    if route2 and n < 2:  # 路线 2 至少 2 个训练试验
        raise ModelFailure(f"{struct} 训练试验不足 2 个（{n}）")  # 停止
    reset_rng(seed)  # 重置全部随机数
    input_keys = CF.INPUT_KEYS_BY_SUFFIX[CF.suffix(struct)]  # 与 prepare 的张量顺序相同
    input_shapes = {key: tuple(x.shape[-2:]) for key, x in zip(input_keys, Xtr)}  # 通道与时间维
    model = nets.build(struct, cand, {**cfg, "input_shapes": input_shapes}).to(device)  # 按实际输入建网
    opt = make_optimizer(model, tcfg["optimizer"], device)  # 新建优化器
    gen = torch.Generator().manual_seed(seed)  # 独立的打乱随机流（相当于 DataLoader 的 RandomSampler，num_workers=0）
    loss_fn = nn.CrossEntropyLoss()  # 两类等权
    flag = FiniteFlag(device)  # 有限值标志
    params = list(model.parameters())  # 参数
    buffers = [b for nm, b in model.named_buffers() if nm.endswith("running_mean") or nm.endswith("running_var")]  # BN 缓冲
    maxnorm = nets.uses_max_norm(struct)  # 只有路线 1
    bounds = batch_bounds(n, bs, route2)  # 批边界（每轮相同；打乱顺序每轮不同）
    updates, loss_log, scores = [], [], {}  # 每轮更新次数、每轮平均损失、检查点成绩
    paused = 0.0  # 本次拟合中因断电保护等待的秒数（本进程实测）
    for ep in range(1, epochs + 1):  # 逐轮
        paused += power.wait_if_paused()  # 断电保护：暂停期间在此等待（不改变任何数值）
        model.train()  # 训练模式
        perm = torch.randperm(n, generator=gen).to(device)  # 本轮打乱
        tot = torch.zeros((), device=device)  # 损失累计
        for a, b in bounds:  # 每轮恰好遍历全部样本一次
            idx = perm[a:b]  # 本批
            loss = loss_fn(model(*[x[idx] for x in Xtr]), ytr[idx])  # 损失
            opt.zero_grad()  # 清零梯度
            loss.backward()  # 反向传播
            flag.add([loss.detach().reshape(1)] + [p.grad for p in params])  # 损失与更新前的梯度
            opt.step()  # 更新
            if maxnorm:  # 权重范数上限
                nets.apply_max_norm(model)  # 施加
            st = [s for p in params for k, s in opt.state.get(p, {}).items() if k in ("exp_avg", "exp_avg_sq")]  # Adam 状态
            flag.add(params + st + buffers)  # 更新后的参数、Adam 状态、BN 缓冲
            flag.raise_if_bad(f"{struct} 第 {ep} 轮")  # 每步一次同步
            tot = tot + loss.detach() * (b - a)  # 损失在设备上累计
        if len(bounds) < 1:  # 每轮至少一次优化器更新
            raise ModelFailure(f"{struct} 第 {ep} 轮没有任何优化器更新（训练样本 {n}）")  # 停止
        updates.append(len(bounds)); loss_log.append(float(tot) / n)  # 记录
        if eval_fn is not None and checkpoint_every and ep % checkpoint_every == 0:  # 检查点
            scores[ep] = eval_fn(model)  # 推理模式评估（不消耗训练随机数，不影响训练轨迹）
    rec = {"seed": int(seed), "epochs": int(epochs), "n_train": n, "batch_sizes": [b - a for a, b in bounds],
           "updates_per_epoch_min": int(min(updates)) if updates else 0, "updates_total": int(sum(updates)), "loss_log": loss_log,
           "seconds": time.perf_counter() - t0, "paused_seconds": paused, "device": device.type}  # 记录（seconds 为墙钟历时，含暂停等待与并行争用）
    return model, rec, scores  # 返回
