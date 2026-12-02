"""SNN-03 的 A/B 网络：空间 1×1、因果 FIR、N3/PLIF/ANN 神经元、分段计数、线性读出。"""  # 模块说明
import math  # 对数
import numpy as np  # 数组
import torch  # 张量
from torch import nn  # 层
from . import kernels3 as K  # 神经元核

MODE_CODE = {"n3": K.MODE_N3, "plif": K.MODE_PLIF, "ann": K.MODE_ANN}  # 模式编码


class N3Function(torch.autograd.Function):  # 神经元自动微分
    """前向调用 numba，反向也调用 numba；复位项在核内 detach。"""  # 类说明

    @staticmethod  # 静态方法
    def forward(ctx, X, a, g, mode):  # 前向
        S, H = K.n3_forward(X.detach().contiguous().numpy(), a.detach().numpy(), g.detach().numpy(), mode)  # 计算
        ctx.save_for_backward(X, a, g)  # 保存反向所需张量
        ctx.S = S  # 保存脉冲
        ctx.H = H  # 保存膜电位
        ctx.mode = mode  # 保存模式
        return torch.from_numpy(S)  # 返回脉冲

    @staticmethod  # 静态方法
    def backward(ctx, gS):  # 反向
        X, a, g = ctx.saved_tensors  # 取回张量
        gX, ga, gg = K.n3_backward(gS.contiguous().numpy().astype(np.float32, copy=False),  # 脉冲梯度
                                   X.detach().contiguous().numpy(), ctx.S, ctx.H,  # 输入、脉冲、膜电位
                                   a.detach().numpy(), g.detach().numpy(), ctx.mode)  # 参数与模式
        return torch.from_numpy(gX), torch.from_numpy(ga), torch.from_numpy(gg), None  # 返回梯度


class SNet3(nn.Module):  # A/B 共用网络
    """输入 (B,1,C,T) 或 (B,C,T)，输出 logits (B,2)；mode 只影响神经元与 ON/OFF 宽度。"""  # 类说明

    def __init__(self, C, T, M, G, K, mode="n3"):  # 构造
        super().__init__()  # 初始化父类
        self.C, self.T, self.M, self.G, self.K = C, T, M, G, K  # 保存尺寸
        self.mode = mode  # 当前模式
        self.mode_code = MODE_CODE[mode]  # 模式编码
        self.n_ch = 2 * M if mode == "plif" else 4 * M  # 神经元数
        self.D = 1 if mode == "plif" else 2  # 最大发放数
        self.ws = nn.Linear(C, M, bias=False)  # 空间 1×1
        self.fir = nn.Conv1d(M, 2 * M, K, groups=M, bias=True, padding=K - 1)  # 因果深度 FIR
        tau = np.geomspace(1.5, 6.0, self.n_ch)  # 对数铺开的 τ
        a0 = -np.log(tau - 1.0)  # a = logit(1/τ)
        self.a = nn.Parameter(torch.tensor(a0, dtype=torch.float32))  # 可学衰减
        self.g = nn.Parameter(torch.ones(self.n_ch))  # 增益初值 1
        self.readout = nn.Linear(self.n_ch * G, 2)  # 线性读出
        nn.init.normal_(self.readout.weight, mean=0.0, std=0.01)  # 读出权重
        nn.init.zeros_(self.readout.bias)  # 读出偏置
        self.last_rate_tensor = torch.zeros(self.n_ch)  # 最近一次逐通道发放率
        self.last_rate = torch.tensor(0.0)  # 最近一次层平均发放率

    def _input(self, x):  # 统一输入形状
        return x.reshape(x.shape[0], self.C, self.T).float()  # (B,C,T)

    def _spikes(self, x):  # 到神经元为止的前向
        y = self.ws(x.transpose(1, 2)).transpose(1, 2)  # 空间组合
        u = self.fir(y)[..., :self.T]  # 因果 FIR，丢掉右侧补边
        I = u if self.mode == "plif" else torch.cat([u, -u], dim=1)  # ON/OFF
        return N3Function.apply(I, self.a, self.g, self.mode_code)  # 脉冲

    def forward(self, x):  # 前向
        s = self._spikes(self._input(x))  # 脉冲
        self.last_rate_tensor = s.mean(dim=(0, 2)) / self.D  # 逐通道发放率
        self.last_rate = s.mean() / self.D  # 层平均发放率
        self.last_spikes = s.detach().sum(dim=(1, 2))  # 每个试次的脉冲总数
        seg = s.reshape(s.shape[0], self.n_ch, self.G, self.T // self.G).sum(-1)  # 分段计数
        return self.readout(torch.log1p(seg.reshape(s.shape[0], -1)))  # log1p 后读出

    def calibrate(self, x_batch):  # 公共缩放因子标定
        x = self._input(x_batch)  # 统一输入
        base = self.g.detach().clone()  # 当前 g
        lo, hi = -10.0, 10.0  # log2 区间
        alpha, rate = 1.0, 0.0  # 初值
        with torch.no_grad():  # 只做前向
            for _ in range(20):  # 固定 20 次
                mid = (lo + hi) / 2.0  # 中点
                alpha = 2.0 ** mid  # 公共缩放
                self.g.copy_(base * alpha)  # 临时缩放
                rate = float(self._spikes(x).mean() / self.D)  # 当前发放率
                if rate < 0.115:  # 低于目标
                    lo = mid  # 往大调
                else:  # 不低于目标
                    hi = mid  # 往小调
            self.g.copy_(base * alpha)  # 落到最后一个 α
            rate = float(self._spikes(x).mean() / self.D)  # 最终发放率
        return float(alpha), float(rate)  # 返回 α 与 rate

    def set_mode(self, mode):  # 切换模式
        if mode not in MODE_CODE:  # 未知模式
            raise ValueError(f"未知模式：{mode}")  # 停止
        if (mode == "plif") != (self.mode == "plif"):  # PLIF 与 N3 的通道形状不同
            raise ValueError("PLIF 需用 mode='plif' 单独构造")  # 停止
        self.mode = mode  # 更新模式
        self.mode_code = MODE_CODE[mode]  # 更新编码
        self.D = 1 if mode == "plif" else 2  # 更新最大发放数

    def recalibrate_dead(self, x_batch):  # 死网处理：增益回到初值后重新标定
        self.g.data.fill_(1.0)  # g 回到初值 1
        return self.calibrate(x_batch)  # 重新标定

    def layer_rates(self):  # 与 snn2pipe 对齐的接口
        return [float(self.last_rate.detach().cpu())]  # 单层列表


class SNetA3(SNet3):  # A 组默认尺寸
    """EEG：C=30、T=1000、K=50。"""  # 类说明

    def __init__(self, C=30, T=1000, M=8, G=10, K=50, mode="n3"):  # 构造
        super().__init__(C, T, M, G, K, mode)  # 调用基类


class SNetB3(SNet3):  # B 组默认尺寸
    """fNIRS：C=72、T=100、K=20。"""  # 类说明

    def __init__(self, C=72, T=100, M=4, G=5, K=20, mode="n3"):  # 构造
        super().__init__(C, T, M, G, K, mode)  # 调用基类