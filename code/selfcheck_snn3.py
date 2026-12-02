"""SNN-03 阶段 1 自检：前向、反向、因果性、标定、死网恢复，共 5 项。"""  # 模块说明
import argparse  # 参数
import math  # 纯 Python 参考
import sys  # 导入路径
from pathlib import Path  # 路径
import numpy as np  # 数组
import torch  # 张量

HERE = Path(__file__).resolve().parent  # code 目录
sys.path.insert(0, str(HERE))  # 让 snn3pipe 可导入
from snn3pipe import kernels3 as K  # 神经元核
from snn3pipe.nets3 import SNetA3, SNetB3  # 网络

ROOT = HERE.parent  # 项目根
DEFAULT_CACHE = ROOT / "results" / "SNN2_正式_20261030" / "cache"  # 默认缓存
MODES = ("n3", "plif", "ann")  # 三种模式
CODES = {"n3": K.MODE_N3, "plif": K.MODE_PLIF, "ann": K.MODE_ANN}  # 模式编码


def ref_forward(X, a, g, mode):  # 纯 Python 逐步参考
    """X: (B,C,T) numpy；返回 S、H；与 numba 前向逐元素对应。"""  # 函数说明
    B, C, T = X.shape  # 尺寸
    S = np.zeros((B, C, T), dtype=np.float32)  # 脉冲
    H = np.zeros((B, C, T), dtype=np.float32)  # 膜电位
    for b in range(B):  # 逐试次
        for c in range(C):  # 逐通道
            k = 1.0 / (1.0 + math.exp(-float(a[c])))  # 衰减
            gc = float(g[c])  # 增益
            V = 0.0  # 初值
            for t in range(T):  # 逐步
                Ht = V + k * (gc * float(X[b, c, t]) - V)  # 充电
                H[b, c, t] = Ht  # 保存
                if mode == K.MODE_PLIF:  # PLIF
                    s = 1.0 if Ht >= 1.0 else 0.0  # 阈值
                    V = Ht * (1.0 - s)  # 硬复位
                elif mode == K.MODE_ANN:  # ANN
                    s = min(max(Ht, 0.0), 2.0)  # 截断
                    V = Ht - s  # 软复位
                else:  # N3
                    s = min(max(math.floor(Ht), 0.0), 2.0)  # 分级
                    V = Ht - s  # 软复位
                S[b, c, t] = s  # 保存
    return S, H  # 返回


class RefSpike(torch.autograd.Function):  # torch 参考的脉冲节点
    """前向硬脉冲，反向按模式给代理导数；复位项在参考网络里 detach。"""  # 类说明

    @staticmethod  # 静态方法
    def forward(ctx, H, mode):  # 前向
        h = H.detach().cpu().numpy()  # 膜电位
        if mode == K.MODE_PLIF:  # PLIF
            s = (h >= 1.0).astype(np.float32)  # 阈值
        elif mode == K.MODE_ANN:  # ANN
            s = np.clip(h, 0.0, 2.0).astype(np.float32)  # 截断
        else:  # N3
            s = np.clip(np.floor(h), 0.0, 2.0).astype(np.float32)  # 分级
        ctx.save_for_backward(H)  # 保存膜电位
        ctx.mode = mode  # 保存模式
        return torch.from_numpy(s)  # 返回

    @staticmethod  # 静态方法
    def backward(ctx, gS):  # 反向
        H, = ctx.saved_tensors  # 取回
        h = H.detach().cpu().numpy()  # 膜电位
        if ctx.mode == K.MODE_PLIF:  # PLIF
            ds = 1.0 / (1.0 + np.pi * np.pi * (h - 1.0) ** 2)  # arctan
        elif ctx.mode == K.MODE_ANN:  # ANN
            ds = ((h > 0.0) & (h < 2.0)).astype(np.float32)  # 截断区间
        else:  # N3
            ds = np.maximum(0.0, 1.0 - np.abs(h - 1.0)) + np.maximum(0.0, 1.0 - np.abs(h - 2.0))  # 双三角窗
        return torch.from_numpy(gS.cpu().numpy() * ds.astype(np.float32)), None  # 返回 H 梯度


def ref_forward_torch(X, a, g, mode):  # torch 参考前向，供 autograd
    """X: (B,C,T)；用 RefSpike 处理脉冲，其余用普通张量运算。"""  # 函数说明
    B, C, T = X.shape  # 尺寸
    k = torch.sigmoid(a)  # 衰减
    V = torch.zeros(B, C)  # 膜电位
    out = []  # 脉冲序列
    for t in range(T):  # 逐步
        H = V + k[None, :] * (g[None, :] * X[:, :, t] - V)  # 充电
        s = RefSpike.apply(H, mode)  # 脉冲
        out.append(s)  # 保存
        V = H * (1.0 - s.detach()) if mode == K.MODE_PLIF else H - s.detach()  # 复位
    return torch.stack(out, dim=2)  # (B,C,T)


def check_forward():  # 自检 1
    for mode in MODES:  # 三种模式
        torch.manual_seed(11)  # 固定随机
        X = torch.randn(3, 5, 17) * 0.7  # 随机输入
        a = torch.randn(5)  # 随机 a
        g = torch.rand(5) + 0.5  # 随机 g
        S, H = K.n3_forward(X.numpy(), a.numpy(), g.numpy(), CODES[mode])  # numba
        Sr, Hr = ref_forward(X.numpy(), a.numpy(), g.numpy(), CODES[mode])  # Python
        assert np.array_equal(S, Sr) if mode != "ann" else np.allclose(S, Sr, atol=1e-6)  # 脉冲一致（ANN 连续，用容差）
        assert np.max(np.abs(H - Hr)) <= 1e-6  # 膜电位误差
        print(f"PASS 1 {mode}: 脉冲一致，H 误差 {np.max(np.abs(H - Hr)):.2e}")  # 输出


def check_backward():  # 自检 2
    for mode in MODES:  # 三种模式
        torch.manual_seed(12)  # 固定随机
        X = torch.randn(2, 4, 9) * 0.5  # 输入
        a = torch.randn(4, requires_grad=True)  # 可学 a
        g = (torch.rand(4) + 0.5).requires_grad_()  # 可学 g
        gS = torch.randn(2, 4, 9)  # 上游梯度
        S, H = K.n3_forward(X.numpy(), a.detach().numpy(), g.detach().numpy(), CODES[mode])  # numba 前向
        gX, ga, gg = K.n3_backward(gS.numpy(), X.numpy(), S, H, a.detach().numpy(), g.detach().numpy(), CODES[mode])  # numba 反向
        ar = a.detach().clone().requires_grad_()  # 参考 a
        gr = g.detach().clone().requires_grad_()  # 参考 g
        Xr = X.detach().clone().requires_grad_()  # 参考输入
        Sr = ref_forward_torch(Xr, ar, gr, CODES[mode])  # 参考前向
        (Sr * gS).sum().backward()  # autograd
        eX = np.max(np.abs(gX - Xr.grad.numpy()))  # 输入误差
        ea = np.max(np.abs(ga - ar.grad.numpy()))  # a 误差
        eg = np.max(np.abs(gg - gr.grad.numpy()))  # g 误差
        assert eX <= 1e-4 and ea <= 1e-4 and eg <= 1e-4  # 梯度阈值
        print(f"PASS 2 {mode}: gX={eX:.2e} ga={ea:.2e} gg={eg:.2e}")  # 输出


def check_causal():  # 自检 3
    torch.manual_seed(13)  # 固定随机
    for mode in MODES:  # 三种模式
        model = SNetA3(C=4, T=12, M=1, G=2, K=3, mode=mode)  # 小网络
        x = torch.randn(2, 4, 12)  # 输入 (B,C,T)
        with torch.no_grad():  # 只做前向
            s0 = model._spikes(x)  # 原脉冲
            x2 = x.clone()  # 副本
            x2[:, :, 7:] += 1.0  # 改动 t=6 之后
            s1 = model._spikes(x2)  # 新脉冲
        assert torch.equal(s0[:, :, :7], s1[:, :, :7])  # t≤6 不变
        print(f"PASS 3 {mode}: 改动 t=6 之后，前 7 步脉冲不变")  # 输出


def load_batch(cache):  # 读真实缓存的一小批
    eeg = np.array(np.load(Path(cache) / "npy" / "x__eeg.npy", mmap_mode="r")[:64], dtype=np.float32, copy=True)  # EEG
    nirs = np.array(np.load(Path(cache) / "npy" / "x__nirs.npy", mmap_mode="r")[:64], dtype=np.float32, copy=True)  # fNIRS
    return torch.from_numpy(eeg), torch.from_numpy(nirs)  # 张量


def check_calibration(cache):  # 自检 4
    torch.manual_seed(14)  # 固定随机
    eeg, nirs = load_batch(cache)  # 数据
    cases = [("A-n3", SNetA3(), eeg), ("B-n3", SNetB3(), nirs), ("B-plif", SNetB3(mode="plif"), nirs)]  # 三个网络
    for name, model, x in cases:  # 逐个
        alpha, rate = model.calibrate(x)  # 标定
        assert 0.08 <= rate <= 0.15, (name, alpha, rate)  # 区间
        print(f"PASS 4 {name}: α={alpha:.3f} rate={rate:.4f}")  # 输出


def check_dead(cache):  # 自检 5
    torch.manual_seed(15)  # 固定随机
    eeg, _ = load_batch(cache)  # EEG
    model = SNetA3()  # N3 网络
    model.g.data.fill_(1e-4)  # 人为死网
    alpha, rate = model.recalibrate_dead(eeg)  # 一次死网处理
    assert rate > 0.005, (alpha, rate)  # 恢复门槛
    print(f"PASS 5 死网恢复: α={alpha:.3f} rate={rate:.4f}")  # 输出


def main():  # 主入口
    parser = argparse.ArgumentParser()  # 参数解析
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))  # 缓存路径
    args = parser.parse_args()  # 解析
    check_forward()  # 1
    check_backward()  # 2
    check_causal()  # 3
    check_calibration(args.cache)  # 4
    check_dead(args.cache)  # 5
    print("PASS 5/5")  # 总结
    return 0  # 成功


if __name__ == "__main__":  # 脚本入口
    raise SystemExit(main())  # 运行