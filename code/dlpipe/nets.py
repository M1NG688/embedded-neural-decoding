"""第二阶段的三条路线的网络（DL-01 v1.1 第 4 节；增补件 A1 第 2、3 节）。PyTorch 2.6.0，float32。
路线 1：EEGNet 骨架（两种模态共用，按模态调参）；路线 2：fNIRSNet（作者结构，适配 EEG）；路线 3：ModernTCN 小型适配版。"""
import copy  # 部署合并时复制
import torch  # 张量
from torch import nn  # 网络层
import torch.nn.functional as F  # 函数


def same_pad(k):
    """长度不变的补边：左 ⌊(k−1)/2⌋、右 ⌈(k−1)/2⌉（偶数核）。"""
    return (k - 1) // 2, k - 1 - (k - 1) // 2  # 左、右


# ---------------------------------------------------------------- 路线 1：EEGNet 骨架
class TemporalConv(nn.Module):
    """时间卷积 Conv2d(1, F1, (1, kt))（无偏置，长度不变的补边）。参数形状与初始化同 Conv2d；
    计算时把每一行当作一条独立序列，用数学上等价的一维卷积实现（A1 第 8 节；实现版本 temporal_conv=conv1d_v1）。"""

    def __init__(self, F1, kt):
        super().__init__()  # 初始化
        self.conv = nn.Conv2d(1, F1, (1, kt), bias=False)  # 参数（形状 F1×1×1×kt，初始化与 Conv2d 相同）
        self.pad = same_pad(kt)  # 左、右补边

    def forward(self, x):
        b, _, r, t = x.shape  # (批, 1, 行, 时间)
        z = F.pad(x.reshape(b * r, 1, t), self.pad)  # 每一行一条序列，补边
        y = F.conv1d(z, self.conv.weight.reshape(self.conv.out_channels, 1, -1))  # (批×行, F1, 时间)
        return y.reshape(b, r, -1, t).permute(0, 2, 1, 3)  # 变回 (批, F1, 行, 时间)


class Branch(nn.Module):
    """路线 1 的一路 EEGNet 骨架：时间卷积 → 深度空间卷积 → 可分离卷积 → 展平。输入 (批, 1, 行, 时间)。"""
    route = 1  # 所属路线

    def __init__(self, rows, T, F1, D, F2, kt, pool1, ksep, pool2, p):
        super().__init__()  # 初始化
        self.temporal = nn.Sequential(TemporalConv(F1, kt), nn.BatchNorm2d(F1))  # 时间卷积 + BN
        self.spatial = nn.Conv2d(F1, F1 * D, (rows, 1), groups=F1, bias=False)  # 深度空间卷积（权重范数上限 1）
        self.block1 = nn.Sequential(nn.BatchNorm2d(F1 * D), nn.ELU(alpha=1.0), nn.AvgPool2d((1, pool1)), nn.Dropout(p))  # BN、ELU、池化、失活
        l2, r2 = same_pad(ksep)  # 可分离卷积补边
        self.separable = nn.Sequential(nn.ZeroPad2d((l2, r2, 0, 0)), nn.Conv2d(F1 * D, F1 * D, (1, ksep), groups=F1 * D, bias=False),
                                       nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(alpha=1.0),
                                       nn.AvgPool2d((1, pool2)), nn.Dropout(p))  # 深度卷积 + 逐点卷积 + BN、ELU、池化、失活
        self.out_dim = F2 * ((T // pool1) // pool2)  # 展平后的特征维数

    def forward(self, x):
        return torch.flatten(self.separable(self.block1(self.spatial(self.temporal(x)))), 1)  # 展平特征


# ---------------------------------------------------------------- 路线 2：fNIRSNet
class FNIRSNetBranch(nn.Module):
    """路线 2 的一路（据作者代码）：整窗时间卷积（带偏置、无补边）→ BN → Sigmoid → 深度空间卷积（带偏置）→ 逐点卷积（带偏置）
    → BN → Sigmoid → 展平（F2 个值）。没有失活与权重范数约束。"""
    route = 2  # 所属路线

    def __init__(self, rows, T, F1, F2):
        super().__init__()  # 初始化
        self.conv1 = nn.Conv2d(1, F1, (1, T), bias=True)  # 整窗时间卷积：输出时间长度为 1
        self.bn1 = nn.BatchNorm2d(F1)  # BN
        self.depth = nn.Conv2d(F1, F1, (rows, 1), groups=F1, bias=True)  # 深度空间卷积
        self.point = nn.Conv2d(F1, F2, 1, bias=True)  # 逐点卷积
        self.bn2 = nn.BatchNorm2d(F2)  # BN（输入为 (批, F2, 1, 1)，批大小为 1 时训练态会报错，见 A1 R1 的尾批规则）
        self.out_dim = F2  # 特征维数

    def forward(self, x):
        x = torch.sigmoid(self.bn1(self.conv1(x)))  # (批, F1, 行, 1)
        x = torch.sigmoid(self.bn2(self.point(self.depth(x))))  # (批, F2, 1, 1)
        return torch.flatten(x, 1)  # 展平


# ---------------------------------------------------------------- 路线 3：ModernTCN 小型适配版
class MTCNBranch(nn.Module):
    """路线 3 的一路（据作者分类代码逐层，A1 v1.1 第 3.1 节）：每个变量单独分块嵌入 → 1 个块（大、小核深度卷积各带独立 BN 并相加
    → BN(D) → 变量内前馈 → 跨变量前馈 → 残差）→ GELU → Dropout → 展平。输入 (批, 1, M, T)。"""
    route = 3  # 所属路线

    def __init__(self, M, T, D, P, L, S, r, p):
        super().__init__()  # 初始化
        if T % P:  # 时间长度须能被分块大小整除（本项目的设置都满足，不需补边）
            raise ValueError("时间长度不能被分块大小整除")  # 停止
        self.M, self.D, self.N = M, D, T // P  # 变量数、特征维、段数
        self.stem = nn.Conv1d(1, D, P, stride=P, bias=True)  # 分块嵌入（各变量共用权重）
        self.stem_bn = nn.BatchNorm1d(D)  # BN(D)
        self.large = nn.Conv1d(M * D, M * D, L, groups=M * D, bias=False, padding=L // 2)  # 大核深度卷积
        self.large_bn = nn.BatchNorm1d(M * D)  # 大核分支的 BN
        self.small = nn.Conv1d(M * D, M * D, S, groups=M * D, bias=False, padding=S // 2)  # 小核深度卷积
        self.small_bn = nn.BatchNorm1d(M * D)  # 小核分支的独立 BN
        self.norm = nn.BatchNorm1d(D)  # 求和后的 BN(D)
        self.ffn1pw1 = nn.Conv1d(M * D, M * D * r, 1, groups=M, bias=True)  # 变量内前馈 1
        self.ffn1pw2 = nn.Conv1d(M * D * r, M * D, 1, groups=M, bias=True)  # 变量内前馈 2
        self.ffn2pw1 = nn.Conv1d(D * M, D * M * r, 1, groups=D, bias=True)  # 跨变量前馈 1
        self.ffn2pw2 = nn.Conv1d(D * M * r, D * M, 1, groups=D, bias=True)  # 跨变量前馈 2
        self.drop = nn.Dropout(p)  # 主干失活（各处共用同一失活率，每次调用各自独立采样）
        self.head_drop = nn.Dropout(p)  # 分类头前的失活
        self.out_dim = M * D * self.N  # 展平后的特征维数

    def mix(self, z, B):
        """大小核深度卷积并联之后的部分（部署合并后由合并卷积接替前半段）。z: (B, M·D, N)。"""
        M, D, N = self.M, self.D, self.N  # 尺寸
        z = self.norm(z.reshape(B * M, D, N)).reshape(B, M * D, N)  # BN(D)：统计跨“批×变量”与时间位置
        z = self.drop(self.ffn1pw2(F.gelu(self.drop(self.ffn1pw1(z)))))  # 变量内前馈（Dropout 在 GELU 之前，照作者代码）
        z = z.reshape(B, M, D, N).permute(0, 2, 1, 3).reshape(B, D * M, N)  # 改成特征维在前
        z = self.drop(self.ffn2pw2(F.gelu(self.drop(self.ffn2pw1(z)))))  # 跨变量前馈
        return z.reshape(B, D, M, N).permute(0, 2, 1, 3)  # 变回 (B, M, D, N)

    def embed(self, x):
        """分块嵌入：(B, 1, M, T) → (B, M, D, N)。"""
        B = x.shape[0]  # 批大小
        z = self.stem_bn(self.stem(x.reshape(B * self.M, 1, -1)))  # (B·M, D, N)
        return z.reshape(B, self.M, self.D, self.N)  # 变形

    def forward(self, x):
        B = x.shape[0]  # 批大小
        h = self.embed(x)  # (B, M, D, N)
        z = h.reshape(B, self.M * self.D, self.N)  # 深度卷积的布局
        z = self.large_bn(self.large(z)) + self.small_bn(self.small(z))  # 两个分支各自 BN 后相加
        h = h + self.mix(z, B)  # 残差
        return torch.flatten(self.head_drop(F.gelu(h)), 1)  # GELU → Dropout → 展平


class MTCNDeployed(nn.Module):
    """路线 3 的部署形式：stem 的 BN 折叠进 stem；大、小核及各自 BN 合并成一个带偏置的深度卷积，并再折叠求和后的 BN(D)；
    之后的前馈与分类头不变。只用于推理模式的核对和资源计数，不再训练。"""

    def __init__(self, br):
        super().__init__()  # 初始化
        M, D = br.M, br.D  # 尺寸
        self.M, self.D, self.N = M, D, br.N  # 记录
        sw, sb = _fold(br.stem.weight, br.stem.bias, br.stem_bn)  # stem 折叠 BN
        self.stem = nn.Conv1d(1, D, br.stem.kernel_size[0], stride=br.stem.stride[0], bias=True)  # 部署 stem
        self.stem.weight.data, self.stem.bias.data = sw, sb  # 写入
        lw, lb = _fold(br.large.weight, None, br.large_bn)  # 大核折叠 BN
        smw, smb = _fold(br.small.weight, None, br.small_bn)  # 小核折叠 BN
        L, S = br.large.kernel_size[0], br.small.kernel_size[0]  # 核长
        pad = (L - S) // 2  # 小核左右补零
        w = lw + F.pad(smw, (pad, pad))  # 合并卷积核
        b = lb + smb  # 合并偏置
        scale = br.norm.weight / torch.sqrt(br.norm.running_var + br.norm.eps)  # BN(D) 的缩放（每个特征维 d）
        shift = br.norm.bias - br.norm.running_mean * scale  # 平移
        s_c = scale.repeat(M)  # 通道 c = m·D + d 对应的缩放
        t_c = shift.repeat(M)  # 平移
        self.dw = nn.Conv1d(M * D, M * D, L, groups=M * D, bias=True, padding=L // 2)  # 部署深度卷积
        self.dw.weight.data = w * s_c.reshape(-1, 1, 1)  # 折叠 BN(D)
        self.dw.bias.data = b * s_c + t_c  # 偏置
        self.ffn1pw1, self.ffn1pw2 = copy.deepcopy(br.ffn1pw1), copy.deepcopy(br.ffn1pw2)  # 前馈原样
        self.ffn2pw1, self.ffn2pw2 = copy.deepcopy(br.ffn2pw1), copy.deepcopy(br.ffn2pw2)  # 前馈原样
        self.out_dim = br.out_dim  # 特征维数

    def forward(self, x):
        B, M, D, N = x.shape[0], self.M, self.D, self.N  # 尺寸
        h = self.stem(x.reshape(B * M, 1, -1)).reshape(B, M, D, N)  # 分块嵌入
        z = self.dw(h.reshape(B, M * D, N))  # 合并后的深度卷积（已含 BN(D)）
        z = self.ffn1pw2(F.gelu(self.ffn1pw1(z)))  # 变量内前馈（推理时失活为恒等）
        z = z.reshape(B, M, D, N).permute(0, 2, 1, 3).reshape(B, D * M, N)  # 特征维在前
        z = self.ffn2pw2(F.gelu(self.ffn2pw1(z)))  # 跨变量前馈
        h = h + z.reshape(B, D, M, N).permute(0, 2, 1, 3)  # 残差
        return torch.flatten(F.gelu(h), 1)  # GELU → 展平


def _fold(weight, bias, bn):
    """把 BN（推理模式的滑动统计量）折叠进前一层卷积（作者的 fuse_bn 算式）。"""
    std = torch.sqrt(bn.running_var + bn.eps)  # 标准差
    t = bn.weight / std  # 缩放
    b0 = bias if bias is not None else torch.zeros_like(bn.running_mean)  # 原偏置
    return weight * t.reshape(-1, *([1] * (weight.dim() - 1))), bn.bias + (b0 - bn.running_mean) * t  # 新权重、新偏置


# ---------------------------------------------------------------- 分类网络与融合
class Net(nn.Module):
    """单路分类网络：一路骨架 + 全连接分类（带偏置）。"""

    def __init__(self, branch):
        super().__init__()  # 初始化
        self.branch = branch  # 骨架
        self.dense = nn.Linear(branch.out_dim, 2)  # 分类层

    def forward(self, x):
        return self.dense(self.branch(x))  # 两类的输出（未归一化）


class FeatFusion(nn.Module):
    """特征层融合（C-FEAT）：EEG 一路与 fNIRS 一路各自得到特征，EEG 在前拼接，接一个全连接层，联合训练。"""

    def __init__(self, eeg_branch, nirs_branch):
        super().__init__()  # 初始化
        self.eeg, self.nirs = eeg_branch, nirs_branch  # 两路
        self.dense = nn.Linear(eeg_branch.out_dim + nirs_branch.out_dim, 2)  # 分类层

    def forward(self, xe, xn):
        return self.dense(torch.cat([self.eeg(xe), self.nirs(xn)], dim=1))  # EEG 在前


ROUTE = {"R1": 1, "R2": 2, "R3": 3}  # 结构编号前缀 → 路线
KIND = {"A": "eeg", "B": "nirs", "EEG-REF": "eeg_ref", "NIRS-REF": "nirs_ref", "EOG": "eog"}  # 结构后缀 → 输入类型
SHAPES = {"eeg": (30, 1000), "eog": (2, 1000), "eeg_ref": (30, 300), "nirs": (72, 100), "nirs_ref": (72, 30)}  # 输入尺寸


def branch_for(route, kind, cand, cfg):
    """按路线、输入类型和候选建立一路骨架。cfg 为 {"r1": DL-01 route1 设置, "r2": A1 route2 设置, "r3": A1 route3 设置}。"""
    rows, T = cfg.get("input_shapes", {}).get(kind, SHAPES[kind])  # 优先使用当前数据尺寸
    if route == 1:  # EEGNet 骨架
        F1, D, F2 = cand["F1_D_F2"]  # 网络大小
        p = cand["dropout"]  # 失活率
        e, n = cfg["r1"]["eeg_branch"], cfg["r1"]["fnirs_branch"]  # 两路设置
        if kind in ("eeg", "eog"):  # EEG 或眼电任务窗
            return Branch(rows, T, F1, D, F2, e["temporal_kernel"], e["pool1"], e["separable_kernel"], e["pool2"], p)  # 返回
        if kind == "eeg_ref":  # EEG 参考窗，池化 2 改为 4
            return Branch(rows, T, F1, D, F2, e["temporal_kernel"], e["pool1"], e["separable_kernel"], 4, p)  # 返回
        if kind == "nirs":  # fNIRS 任务窗，Kf 由候选给出
            return Branch(rows, T, F1, D, F2, cand["Kf"], n["pool1"], n["separable_kernel"], n["pool2"], p)  # 返回
        if kind == "nirs_ref":  # fNIRS 参考窗，池化 1、2 均为 2
            return Branch(rows, T, F1, D, F2, cand["Kf"], 2, n["separable_kernel"], 2, p)  # 返回
    if route == 2:  # fNIRSNet：整窗核宽 = 输入时间长度
        return FNIRSNetBranch(rows, T, cand["F1"], cand["F2"])  # 返回
    if route == 3:  # ModernTCN 小型版
        c3 = cfg["r3"]  # 设置
        key = {"eeg": "A", "nirs": "B", "eog": "EOG"}[kind]  # 分块与核长按模态
        P = c3["patch"][key]["P"]  # 分块大小
        L, S = c3["large_small_kernel"][key]  # 大、小核
        return MTCNBranch(rows, T, cand["D"], P, L, S, c3["ffn_ratio"], cand["dropout"])  # 返回
    raise ValueError((route, kind))  # 未知组合


def build(struct, cand, cfg):
    """按结构编号建立整个网络，例如 R1-A、R2-C-FEAT、R3-EOG。"""
    route = ROUTE[struct[:2]]  # 路线
    suffix = struct[3:]  # 后缀
    if suffix == "C-FEAT":  # 特征层融合
        return FeatFusion(branch_for(route, "eeg", cand, cfg), branch_for(route, "nirs", cand, cfg))  # 两路
    return Net(branch_for(route, KIND[suffix], cand, cfg))  # 单路


def input_shapes(struct):
    """该结构每种输入的 (行, 时间)。"""
    suffix = struct[3:]  # 后缀
    return [SHAPES["eeg"], SHAPES["nirs"]] if suffix == "C-FEAT" else [SHAPES[KIND[suffix]]]  # 列表


def apply_max_norm(model):
    """只用于路线 1：深度空间卷积每个输出核 L2 ≤1；全连接每个类别的输入权重向量 ≤0.25（torch.renorm，dim=0）。"""
    with torch.no_grad():  # 不记录梯度
        for m in model.modules():  # 逐层
            if isinstance(m, Branch):  # 空间卷积
                m.spatial.weight.data = torch.renorm(m.spatial.weight.data, p=2, dim=0, maxnorm=1.0)  # 每个输出核
        model.dense.weight.data = torch.renorm(model.dense.weight.data, p=2, dim=0, maxnorm=0.25)  # 每个类别输出


def uses_max_norm(struct):
    """只有路线 1 有权重范数约束（路线 2、3 的作者实现没有）。"""
    return struct.startswith("R1")  # 判断


def deploy_model(model):
    """部署形式（推理模式的副本）：路线 3 的分支换成合并后的 MTCNDeployed；路线 1、2 的 BN 只在计数时视为并入卷积。"""
    m = copy.deepcopy(model).eval()  # 副本
    if isinstance(m, FeatFusion):  # 融合
        if isinstance(m.eeg, MTCNBranch):  # 路线 3
            m.eeg, m.nirs = MTCNDeployed(m.eeg), MTCNDeployed(m.nirs)  # 合并
    elif isinstance(m.branch, MTCNBranch):  # 路线 3 单路
        m.branch = MTCNDeployed(m.branch)  # 合并
    return m  # 返回


def deployed_params(model):
    """部署部分的参数个数（BN 并入卷积）：
    路线 1：卷积权重 + 每个 BN 并入后在该卷积输出通道上的偏置 + 全连接；
    路线 2：卷积权重与偏置（BN 并入已有偏置）+ 全连接；路线 3：合并后的部署模型的全部参数。"""
    dm = deploy_model(model)  # 部署形式
    n = 0  # 计数
    for m in dm.modules():  # 逐层
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):  # 卷积
            n += m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)  # 权重与偏置
        elif isinstance(m, nn.BatchNorm2d):  # 路线 1 中无偏置卷积后的 BN：并入后变成偏置（路线 2 的卷积已有偏置，不再加）
            parent_has_bias = any(isinstance(b, FNIRSNetBranch) and (m is b.bn1 or m is b.bn2) for b in dm.modules())  # 路线 2 的 BN
            n += 0 if parent_has_bias else m.num_features  # 加
        elif isinstance(m, nn.Linear):  # 全连接
            n += m.weight.numel() + m.bias.numel()  # 加
    return int(n)  # 返回


def macs(model, struct):
    """部署形式的网络层乘加次数（每次判断），按各层输出尺寸计算；不含激活、池化、BN、除法、开方、抽取（这些另行计数）。"""
    dm = deploy_model(model)  # 部署形式（路线 3 为合并后）
    total = 0  # 合计
    hooks = []  # 钩子

    def hook(m, i, o):  # 统计
        nonlocal total
        if isinstance(m, TemporalConv):  # 时间卷积（内部用一维卷积实现）：输出元素数 × 核长
            total += o.numel() * m.conv.kernel_size[1]  # 加
        elif isinstance(m, nn.Conv2d):  # 二维卷积
            total += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]  # 加
        elif isinstance(m, nn.Conv1d):  # 一维卷积
            total += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0]  # 加
        elif isinstance(m, nn.Linear):  # 全连接
            total += m.in_features * m.out_features  # 加

    for m in dm.modules():  # 注册（时间卷积内部的 Conv2d 不会被调用，不重复计）
        if isinstance(m, (TemporalConv, nn.Conv2d, nn.Conv1d, nn.Linear)):  # 只统计这几类
            hooks.append(m.register_forward_hook(hook))  # 钩子
    with torch.no_grad():  # 不需要梯度
        dev = next(dm.parameters()).device  # 设备
        dm(*[torch.zeros(1, 1, *s, device=dev) for s in input_shapes(struct)])  # 前向一次
    for h in hooks:  # 移除钩子
        h.remove()  # 移除
    return int(total)  # 返回


def merge_check(model, struct, n=64, seed=0):
    """路线 3 部署合并核对（A1 v1.1 第 3.2 节，判据按 S1-2 修正）：合成输入上比较合并前后的输出，先查有限值再按 allclose 判定。"""
    g = torch.Generator().manual_seed(seed)  # 固定随机数
    dev = next(model.parameters()).device  # 设备
    xs = [torch.randn(n, 1, *s, generator=g).to(dev) for s in input_shapes(struct)]  # 合成输入
    model.eval()  # 推理模式
    with torch.no_grad():  # 不需要梯度
        a = model(*xs).double()  # 合并前
        b = deploy_model(model)(*xs).double()  # 合并后
    finite = bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())  # S1：先确认两侧输出都是有限值
    err = (a - b).abs()  # 绝对误差
    rel = err / torch.clamp(a.abs(), min=1e-6)  # 相对误差（只记录，不作判据）
    mae, mre = float(err.max()), float(rel.max())  # 最大值
    ok = finite and bool((err <= 1e-4 + 1e-4 * a.abs()).all())  # S1 判据：逐元素 |Δ| ≤ 1e-4 + 1e-4·|合并前|
    return {"outputs_finite": finite, "max_abs_error": mae, "max_rel_error": mre, "criterion": "S1_allclose_atol1e-4_rtol1e-4", "pass": ok}  # 返回
