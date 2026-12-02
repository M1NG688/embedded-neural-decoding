"""S 路线网络（SNN-01 v1.2 第 3 节）：每个分支 = 全连接输入 + 循环 PLIF 隐藏层；共享 LI 读出取窗口平均。
单分支（S-A、S-B 及对照）和双时钟双分支（S-C）用同一个类；S-C 中 fNIRS 分支每 10 个主时钟步执行一次。"""
import torch  # 张量
from torch import nn  # 层
from mlpipe.models import ModelFailure  # 数值失败
from . import config as SC  # 结构定义
from .layers import RecPLIFFunction, li_weights  # 融合循环层与 LI 闭式权重

KEEP = 0.8  # 失活保留概率（方案 3.2：Dropout 0.2）


class Branch(nn.Module):
    """一个分支：I = W_in·s_in + b + R·d(s_prev)；PLIF（每层一个可学习 a）。权重与偏置用 PyTorch nn.Linear 默认初始化。"""

    def __init__(self, n_in, n_hidden, tau0):
        super().__init__()  # 初始化
        self.w_in = nn.Linear(n_in, n_hidden)  # 输入全连接（带偏置 b）
        self.w_rec = nn.Linear(n_hidden, n_hidden, bias=False)  # 循环权重 R
        self.a = nn.Parameter(torch.tensor([SC.a_from_tau(tau0)], dtype=torch.float32))  # PLIF 参数，k = sigmoid(a) = 1/τ₀
        self.n_hidden = n_hidden  # 规模

    def forward(self, s_in, mscale):
        """s_in: (批,T,输入数) float32 脉冲；mscale: (批,H) 失活缩放。返回 S (批,T,H)（失活前的二值脉冲）。"""
        return RecPLIFFunction.apply(self.w_in(s_in), self.w_rec.weight, self.a, mscale)  # 融合循环层


class SNet(nn.Module):
    """branches: {分支名: (输入数, 时间步)}；分支名为 eeg 或 nirs。主时钟步数取 eeg 分支（若有），否则取唯一分支。"""

    def __init__(self, struct, settings, n_inputs):
        super().__init__()  # 初始化
        self.struct = struct  # 结构
        self.names = list(SC.BRANCHES[struct])  # 分支名
        self.steps = {br: SC.BRANCHES[struct][br][3] for br in self.names}  # 各分支步数
        self.T = self.steps["eeg"] if "eeg" in self.steps else self.steps[self.names[0]]  # 主时钟步数
        self.ratio = {br: self.T // self.steps[br] for br in self.names}  # 每多少个主时钟步执行一次（S-C 的 fNIRS 为 10）
        self.branch = nn.ModuleDict({br: Branch(n_inputs[br], SC.HIDDEN[SC.kind_of(br)], settings[br]["tau0"]) for br in self.names})  # 分支
        first = self.names[0]  # 第一个分支的读出带偏置 b_o，其余分支的读出不带偏置（读出共享一个偏置）
        self.w_out = nn.ModuleDict({br: nn.Linear(SC.HIDDEN[SC.kind_of(br)], 2, bias=(br == first)) for br in self.names})  # 读出权重
        self.a_o = nn.Parameter(torch.tensor([SC.a_from_tau(10.0)], dtype=torch.float32))  # LI 读出参数，初值 τ₀ = 10 步

    def masks(self, batch, train):
        """每个试次一个、全部时间步共用的失活缩放（训练：掩码/0.8；推理：全 1）。"""
        out = {}  # 结果
        for br in self.names:  # 逐分支
            H = self.branch[br].n_hidden  # 规模
            out[br] = ((torch.rand(batch, H) < KEEP).float() / KEEP) if train else torch.ones(batch, H)  # 缩放
        return out  # 返回

    def forward(self, inputs, train=False):
        """inputs: {分支: (批,T_br,输入数) float32}。返回（两类分数 (批,2)，{分支: 失活前脉冲 S}）。
        分数 = 主时钟上 LI 电位的窗口平均 = Σ_t w_t·(Σ_br Z_br[t] + b_o)，fNIRS 分支的 Z 只出现在它执行的主时钟步（其余步为 0）。"""
        B = next(iter(inputs.values())).shape[0]  # 批大小
        ms = self.masks(B, train)  # 失活缩放
        k_o = float(torch.sigmoid(self.a_o.detach()))  # 读出 k
        if not (k_o == k_o and 0.0 < k_o < 1.0):  # 有限且在 (0,1)
            raise ModelFailure("LI 读出的 k 非有限或超出 (0,1)，已停止")  # 停止
        w = li_weights(self.a_o, self.T)  # (T,) 闭式窗口平均权重
        if not bool(torch.isfinite(w).all()):  # 权重须有限
            raise ModelFailure("LI 读出权重非有限，已停止")  # 停止
        logits, spikes = 0.0, {}  # 结果
        for br in self.names:  # 逐分支
            S = self.branch[br](inputs[br], ms[br])  # 失活前脉冲
            spikes[br] = S  # 记录（发放率惩罚与运算统计用）
            Z = self.w_out[br](S * ms[br][:, None, :])  # 读出输入 W_out·d(s)，(批,T_br,2)；有偏置的分支把 b_o 加在它执行的步上
            if not bool(torch.isfinite(Z).all()):  # 读出中间量须有限（不以最终分数代替）
                raise ModelFailure("读出输入出现非有限值，已停止")  # 停止
            wb = w[::self.ratio[br]]  # 该分支执行的主时钟步 t = ratio·m 对应的权重
            if self.w_out[br].bias is not None and self.ratio[br] != 1:  # 偏置须在每个主时钟步都加（只有第一个分支带偏置，且它总是主时钟分支）
                raise RuntimeError("读出偏置必须挂在主时钟分支上")  # 防止定义错误
            logits = logits + (Z * wb[None, :, None]).sum(1)  # 加权求和
        if not bool(torch.isfinite(logits).all()):  # 分数须有限（训练与推理共用）
            raise ModelFailure("分数出现非有限值，已停止")  # 停止
        return logits, spikes  # 返回

    def taus(self):
        """学到的时间常数（τ = 1/sigmoid(a)）。"""
        out = {br: float(1.0 / torch.sigmoid(self.branch[br].a.detach())) for br in self.names}  # 各分支
        out["readout"] = float(1.0 / torch.sigmoid(self.a_o.detach()))  # 读出
        return out  # 返回


def build(struct, settings, n_inputs):
    """建网络。"""
    return SNet(struct, settings, n_inputs)  # 返回
