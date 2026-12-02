"""SNN-02 网络（补充方案 v0.3.1 第 3、4 节）。
路线一（R-I）：第二阶段 R1-A / R2-B 的骨架原样建立，只把激活函数模块换成 PLIF（act="elu"/"sigmoid" 时还原为参照，供自检逐层比对）。
路线二（R-II）：A 为"频带 + 空间组合 + 相对能量曲线"前端，B 为水平/差分输入；两层 PLIF + LI 读出。
C 组：特征融合两条路线各一个类；决策融合不训练，在评估时取两路概率的平均（见 evaluate）。
每个前向结束后，各 PLIF 层失活前的发放率记在 rates()（按本层神经元 × 本层实际更新步数平均），供发放率惩罚使用。"""
import numpy as np  # 数组
import torch  # 张量
from torch import nn  # 层
from mlpipe.models import ModelFailure  # 数值失败
from dlpipe.nets import Branch as EEGNetBranch, FNIRSNetBranch, Net, FeatFusion  # 第二阶段参照骨架（只读复用）
from snnpipe.config import a_from_tau  # a₀ = −ln(τ₀ − 1)
from snnpipe.layers import RecPLIFFunction, li_weights  # SNN-01 的循环 PLIF 与 LI 闭式权重
from . import kernels as K  # 前馈 PLIF

KEEP = 0.8  # 路线二失活保留概率（沿用 v1.3）
TS_B1 = 8  # S2B-I 的模拟步数（方案 4.1，固定）
EPS = 1e-6  # 相对能量的下限 ε（方案 4.2）
TRAIL = 50  # A-II 任务窗尾随平均的窗长（0.5 秒，100 Hz）
STRIDE = 10  # A-II 每 10 点取 1 个（取每块最后一点）
H1, H2 = 32, 16  # 路线二两层 PLIF 的规模


class PLIFFunction(torch.autograd.Function):
    """前馈 PLIF：X (批,T,H) float32 → S (批,T,H)。a 为本层共享的标量参数，k = sigmoid(a)。"""

    @staticmethod
    def forward(ctx, X, a):
        k = float(torch.sigmoid(a.detach()))  # k(a)
        if not (k == k and 0.0 < k < 1.0):  # 有限且在 (0,1)
            raise ModelFailure("PLIF 的 k 非有限或超出 (0,1)，已停止")  # 停止
        S, Hs, D, bad = K.plif_ff_forward(X.detach().contiguous().numpy(), np.float32(k))  # 前向
        if bad:  # 内部状态出现非有限值
            raise ModelFailure(f"PLIF 内部状态出现 {bad} 个非有限值，已停止")  # 停止
        ctx.save_for_backward(a)  # 保存
        ctx.np_cache = (S, Hs, D, k)  # 反向用
        return torch.from_numpy(S)  # 返回

    @staticmethod
    def backward(ctx, gS):
        a, = ctx.saved_tensors  # 取回
        S, Hs, D, k = ctx.np_cache  # 取回
        gX, gk = K.plif_ff_backward(gS.contiguous().numpy().astype(np.float32, copy=False), S, Hs, D, np.float32(k))  # 反向
        kk = torch.sigmoid(a.detach())  # k
        ga = torch.tensor(float(gk), dtype=a.dtype) * kk * (1 - kk)  # dk/da = k(1−k)
        return torch.from_numpy(gX), ga.reshape(a.shape)  # 返回


def new_a(tau0):
    """每层一个可学习 a，初值 a₀ = −ln(τ₀ − 1)。"""
    return nn.Parameter(torch.tensor([a_from_tau(tau0)], dtype=torch.float32))  # 参数


class PLIFAct(nn.Module):
    """路线一的"激活函数"：输入 (批, C, R, T) 实数电流，沿最后一维（时间）推进，状态维数 C·R。输出同形状 0/1 脉冲。"""

    def __init__(self, tau0):
        super().__init__()  # 初始化
        self.a = new_a(tau0)  # 本层 a
        self.rate = None  # 最近一次前向的发放率（失活前）

    def forward(self, x):
        B, C, R, T = x.shape  # 尺寸
        X = x.permute(0, 3, 1, 2).reshape(B, T, C * R).contiguous().float()  # (批, T, C·R)
        S = PLIFFunction.apply(X, self.a)  # 脉冲
        self.rate = S.mean()  # 神经元 × 步平均
        self.step_counts = S.detach().reshape(B, T, -1).sum(2)  # 每试次每步的脉冲数（运算计数按实际被池化使用的步统计）
        self.counts = self.step_counts.sum(1)  # 每试次脉冲总数
        self.shape = (T, C * R)  # 本层 (步数, 神经元数)
        return S.reshape(B, T, C, R).permute(0, 2, 3, 1)  # 变回 (批, C, R, T)


def plif_modules(model):
    """模型中的全部 PLIF 层（按注册顺序）。"""
    return [m for m in model.modules() if isinstance(m, (PLIFAct, PLIFLayer))]  # 列表


def layer_rates(model):
    """各 PLIF 层最近一次前向的发放率（失活前）。"""
    return [m.rate for m in plif_modules(model)]  # 列表


# ---------------------------------------------------------------- 路线一
def spiking_eegnet(rows, T, F1, D, F2, kt, pool1, ksep, pool2, p, tau0, act="plif"):
    """S2A-I 的骨架：与 R1-A 的 dlpipe Branch 完全相同，两处 ELU 换成 PLIF（act="elu" 时保持 ELU，供还原对照）。"""
    br = EEGNetBranch(rows, T, F1, D, F2, kt, pool1, ksep, pool2, p)  # 参照骨架
    if act == "plif":  # 只换激活函数，其余模块（BN、池化、失活、补边）不动
        br.block1[1] = PLIFAct(tau0)  # PLIF 1：沿 1000 步推进，状态维数 F1·D
        br.separable[4] = PLIFAct(tau0)  # PLIF 2：沿 L1 = 1000 // pool1 步推进，状态维数 F2
    return br  # 返回


class SpikingFNIRSNet(FNIRSNetBranch):
    """S2B-I 的骨架：与 R2-B 的 FNIRSNetBranch 参数完全相同。整窗卷积 + BN 只算一次，同一电流重复驱动 TS_B1 个模拟步；
    两处 Sigmoid 换成 PLIF；深度卷积与逐点卷积按原来两层分别执行；最后对 TS_B1 步取平均。act="sigmoid" 时还原为参照（每步相同，平均后与参照相等）。"""

    def __init__(self, rows, T, F1, F2, tau0, act="plif"):
        super().__init__(rows, T, F1, F2)  # 参照参数
        self.act = act  # 激活类型
        if act == "plif":
            self.plif1, self.plif2 = PLIFAct(tau0), PLIFAct(tau0)  # 两层 PLIF
        self.conv1_calls = 0  # 整窗卷积执行次数（自检：每个前向只算一次）

    def forward(self, x):
        self.conv1_calls += 1  # 计数
        I = self.bn1(self.conv1(x))  # (批, F1, 行, 1)：只算一次
        I = I.expand(-1, -1, -1, TS_B1)  # 同一电流重复 8 步（不复制计算）
        s1 = self.plif1(I) if self.act == "plif" else torch.sigmoid(I)  # PLIF 1：状态维数 F1·行
        z = self.bn2(self.point(self.depth(s1)))  # (批, F2, 1, 8)：深度卷积输入为脉冲，逐点卷积输入为实数
        s2 = self.plif2(z) if self.act == "plif" else torch.sigmoid(z)  # PLIF 2
        return torch.flatten(s2.mean(-1), 1)  # 8 步平均 → (批, F2)


# ---------------------------------------------------------------- 路线二
class PLIFLayer(nn.Module):
    """路线二的一层：I = W_in·d(s_in) + b（+ R·d(s_prev)，可选循环）；PLIF；每试次一个、全部时间步共用的失活掩码（训练时 0.8 保留、倒置缩放）。"""

    def __init__(self, n_in, n_out, tau0, recurrent):
        super().__init__()  # 初始化
        self.w_in = nn.Linear(n_in, n_out)  # 输入全连接（PyTorch 默认初始化）
        self.recurrent = recurrent  # 是否循环
        if recurrent:
            self.w_rec = nn.Linear(n_out, n_out, bias=False)  # 循环权重
        self.a = new_a(tau0)  # 本层 a
        self.n_out = n_out  # 规模
        self.rate = None  # 发放率

    def forward(self, x, train):
        """x: (批, T, n_in) 已失活缩放的输入。返回（失活前脉冲 S, 失活缩放 m (批, n_out)）。"""
        B = x.shape[0]  # 批
        m = ((torch.rand(B, self.n_out) < KEEP).float() / KEEP) if train else torch.ones(B, self.n_out)  # 每试次重抽
        X = self.w_in(x).contiguous()  # 输入电流
        if self.recurrent:  # 循环：复用 SNN-01 的融合实现（循环脉冲 detach，循环权重照常求导）
            S = RecPLIFFunction.apply(X, self.w_rec.weight, self.a, m)  # 脉冲
        else:
            S = PLIFFunction.apply(X, self.a)  # 脉冲
        self.rate = S.mean()  # 本层发放率（神经元 × 本层步数）
        self.counts = S.detach().reshape(B, -1).sum(1)  # 每试次脉冲总数
        self.last = S.detach()[:, -1, :].reshape(B, -1).sum(1)  # 最后一步的脉冲数（没有下一次循环更新）
        self.shape = (X.shape[1], self.n_out)  # (步数, 神经元数)
        return S, m  # 返回


class LIReadout(nn.Module):
    """LI 读出（沿用 v1.3 第 3.2 节）：U[t] = U[t−1] + k(a_o)(−U[t−1] + Z[t] + b_o)，两类分数取窗口内 U 的平均（闭式权重）。"""

    def __init__(self):
        super().__init__()  # 初始化
        self.a_o = new_a(10.0)  # τ₀ = 10 步

    def weights(self, T):
        k = float(torch.sigmoid(self.a_o.detach()))  # k_o
        if not (k == k and 0.0 < k < 1.0):
            raise ModelFailure("LI 读出的 k 非有限或超出 (0,1)，已停止")  # 停止
        w = li_weights(self.a_o, T)  # (T,)
        if not bool(torch.isfinite(w).all()):
            raise ModelFailure("LI 读出权重非有限，已停止")  # 停止
        return w  # 返回


def two_layer(n_in, tau0, rec1, rec2):
    """路线二的两层 PLIF：H1 = 32 → H2 = 16。"""
    return nn.ModuleList([PLIFLayer(n_in, H1, tau0, rec1), PLIFLayer(H1, H2, tau0, rec2)])  # 两层


def run_layers(layers, x, train):
    """逐层前向，下一层收到上一层失活缩放后的脉冲 d(s)。返回最后一层的 d(s)。"""
    for L in layers:  # 逐层
        S, m = L(x, train)  # 本层
        x = S * m[:, None, :]  # 失活后的脉冲
    return x  # (批, T, H2)


def sampled_trailing_mean(z):
    """实际前向（也是计数所依据的逻辑算法）：沿最后一维做累加和 c[t]（T−1 次加法），只在取点 t_k = 10k + 9 处
    计算 m = (c[t_k] − c[t_k − 50]) / n_k（t_k ≥ 50 时 1 次减法；n_k = min(t_k + 1, 50)；1 次乘以预先算好的 1/n_k）。返回 (…, T/10)。"""
    c = torch.cumsum(z.double(), dim=-1)  # 累加（float64，避免相减抵消）
    t = torch.arange(STRIDE - 1, z.shape[-1], STRIDE)  # 取点
    prev = torch.where((t >= TRAIL)[None], c[..., (t - TRAIL).clamp(min=0)], torch.zeros_like(c[..., t]))  # c[t−50]（t<50 时为 0）
    n = torch.clamp(t + 1, max=TRAIL).to(c.dtype)  # 已有点数
    return ((c[..., t] - prev) / n).float()  # 返回


def trailing_mean(z):
    """沿最后一维的因果尾随平均（全部时刻；只供自检核对 sampled_trailing_mean）：m[t] = mean(z[max(0, t−49) … t])。"""
    c = torch.cumsum(z.double(), dim=-1)  # 累加（float64，避免相减抵消）
    prev = torch.cat([torch.zeros_like(c[..., :TRAIL]), c[..., :-TRAIL]], dim=-1)  # c[t−50]（t<50 时为 0）
    n = torch.clamp(torch.arange(z.shape[-1]) + 1, max=TRAIL).to(c.dtype)  # 已有点数：min(t+1, 50)
    return ((c - prev) / n).float()  # 返回


class BandEnergy(nn.Module):
    """S2A-II 前端的学习部分与固定运算（方案 4.2 第 4–5 步）：每个频带一个 K × 30 的空间组合（无偏置）→ 平方 →
    任务窗 50 点尾随平均（前 49 点只对已有点平均，不用任务窗之前的数据）→ 每 10 点取最后一点（100 步）→ ln(max(m,ε)) − ln(max(m_ref,ε))。
    输入已经过因果频带滤波、按参考窗基础信号标准差逐试次缩放，且无效电极已置 0（inputs 准备）。"""

    def __init__(self, K, n_bands=4, rows=30):
        super().__init__()  # 初始化
        self.spatial = nn.ModuleList([nn.Linear(rows, K, bias=False) for _ in range(n_bands)])  # 每个频带一个 K×30（默认初始化）
        self.K, self.n_bands = K, n_bands  # 规模

    def forward(self, task, ref):
        """task: (批, 4, 30, 1000)；ref: (批, 4, 30, 300)。返回 e: (批, 100, 4K)。"""
        W = torch.stack([l.weight for l in self.spatial])  # (4, K, 30)
        z = torch.einsum("bnct,nkc->bnkt", task, W) ** 2  # 任务窗各路平方 (批,4,K,1000)
        zr = torch.einsum("bnct,nkc->bnkt", ref, W) ** 2  # 参考窗各路平方 (批,4,K,300)
        m = sampled_trailing_mean(z)  # 尾随平均，只在 t = 10k + 9 处计算（100 步）
        mref = zr.mean(-1, keepdim=True)  # 参考窗平均 (批,4,K,1)
        e = torch.log(torch.clamp(m, min=EPS)) - torch.log(torch.clamp(mref, min=EPS))  # 相对能量（对数比）
        return e.reshape(e.shape[0], -1, e.shape[-1]).transpose(1, 2).contiguous()  # (批, 100, 4K)


class FeatA2(nn.Module):
    """S2A-II 的特征部分：BandEnergy → PLIF(32，前馈) → PLIF(16，是否循环为候选)。输出 d(s) (批, 100, 16)。"""

    def __init__(self, K, rec2, tau0=2.0):
        super().__init__()  # 初始化
        self.front = BandEnergy(K)  # 前端
        self.layers = two_layer(4 * K, tau0, False, rec2)  # 两层

    def forward(self, task, ref, train):
        return run_layers(self.layers, self.front(task, ref), train)  # 脉冲


class FeatB2(nn.Module):
    """S2B-II 的特征部分：144 路 L/D（已按训练部分 z 标准化）→ PLIF(32，是否循环为候选) → PLIF(16，前馈)。输出 d(s) (批, 20, 16)。"""

    def __init__(self, rec1, tau0=2.0, n_in=144):
        super().__init__()  # 初始化
        self.layers = two_layer(n_in, tau0, rec1, False)  # 两层

    def forward(self, x, train):
        return run_layers(self.layers, x, train)  # 脉冲


class SNetA2(nn.Module):
    """S2A-II：FeatA2 → LI 读出（100 步）。"""

    def __init__(self, K, rec2, tau0=2.0):
        super().__init__()  # 初始化
        self.feat = FeatA2(K, rec2, tau0)  # 特征
        self.w_out = nn.Linear(H2, 2)  # 读出（带偏置 b_o）
        self.readout = LIReadout()  # LI

    def forward(self, inputs, train=False):
        d = self.feat(inputs["task"], inputs["ref"], train)  # 脉冲
        return logits_from(self.w_out(d), self.readout.weights(d.shape[1]))  # 分数


class SNetB2(nn.Module):
    """S2B-II：FeatB2 → LI 读出（20 步）。"""

    def __init__(self, rec1, tau0=2.0):
        super().__init__()  # 初始化
        self.feat = FeatB2(rec1, tau0)  # 特征
        self.w_out = nn.Linear(H2, 2)  # 读出（带偏置）
        self.readout = LIReadout()  # LI

    def forward(self, inputs, train=False):
        d = self.feat(inputs["ld"], train)  # 脉冲
        return logits_from(self.w_out(d), self.readout.weights(d.shape[1]))  # 分数


def logits_from(Z, w):
    """Z: (批, T, 2) 读出输入（已含偏置）；w: (T,) LI 闭式窗口平均权重。返回两类分数 (批, 2)。"""
    if not bool(torch.isfinite(Z).all()):
        raise ModelFailure("读出输入出现非有限值，已停止")  # 停止
    out = (Z * w[None, :, None]).sum(1)  # 加权求和
    if not bool(torch.isfinite(out).all()):
        raise ModelFailure("分数出现非有限值，已停止")  # 停止
    return out  # 返回


# ---------------------------------------------------------------- C 组特征融合
def feat_fusion_r1(eeg_branch, nirs_branch):
    """S2C-FEAT-I：A-I 池化后的脉冲率展平 + B-I 的 8 步平均脉冲率，拼接后接 Dense（与 R1-C-FEAT 的 FeatFusion 相同）。"""
    return FeatFusion(eeg_branch, nirs_branch)  # 返回


class SNetC2(nn.Module):
    """S2C-FEAT-II：10 Hz 主时钟 100 步。A 分支每步更新；B 分支只在 k mod 5 = 4 时推进它的第 k // 5 步，其余步 B 状态保持、送读出的 B 脉冲为 0。
    LI 每个主时钟步都漏电：U[k] = U[k−1] + k_o(−U[k−1] + W_A·d(s_A[k]) + W_B·d(s_B[k]) + b_o)，读出取 100 步平均。
    由于 B 分支的状态只依赖它自己的输入，按自己的 20 步连续计算与"在主时钟上保持不变"数学上相同；同一步内的顺序 A → B → LI 由闭式求和体现。"""

    def __init__(self, K, rec2_a, rec1_b, tau0=2.0):
        super().__init__()  # 初始化
        self.a = FeatA2(K, rec2_a, tau0)  # A 分支特征（只继承设置，从头初始化）
        self.b = FeatB2(rec1_b, tau0)  # B 分支特征
        self.w_a = nn.Linear(H2, 2)  # A 的读出权重（带共享偏置 b_o）
        self.w_b = nn.Linear(H2, 2, bias=False)  # B 的读出权重（不带偏置）
        self.readout = LIReadout()  # 共享 LI

    def forward(self, inputs, train=False):
        dA = self.a(inputs["task"], inputs["ref"], train)  # (批, 100, 16)：同一步内先 A
        dB = self.b(inputs["ld"], train)  # (批, 20, 16)：再 B
        w = self.readout.weights(dA.shape[1])  # 100 步闭式权重
        return c2_logits(self.w_a(dA), self.w_b(dB), w)  # 分数

    def branch_rates(self):
        """各分支内各层发放率的等权平均（C-FEAT 的损失 λ_A·r_A + λ_B·r_B 用）。"""
        return {"A": torch.stack(layer_rates(self.a)).mean(), "B": torch.stack(layer_rates(self.b)).mean()}  # 返回


def c2_logits(ZA, ZB, w):
    """ZA: (批, T, 2) 含偏置；ZB: (批, T/5, 2)；w: (T,)。B 的第 m 步只出现在主时钟 k = 5m + 4，其余步送读出为 0。"""
    if not (bool(torch.isfinite(ZA).all()) and bool(torch.isfinite(ZB).all())):
        raise ModelFailure("读出输入出现非有限值，已停止")  # 停止
    out = (ZA * w[None, :, None]).sum(1) + (ZB * w[4::5][None, :, None]).sum(1)  # 加权求和
    if not bool(torch.isfinite(out).all()):
        raise ModelFailure("分数出现非有限值，已停止")  # 停止
    return out  # 返回


def mean_rate(model):
    """单分支模型：各 PLIF 层发放率的等权平均（方案第 3 节）。"""
    return torch.stack(layer_rates(model)).mean()  # 返回
