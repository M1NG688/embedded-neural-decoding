"""按实际 gen_fold58 配置重算传统 A/C 的 3 频带乘法代理计数。"""
import csv  # 表格
import re  # 解析生成的 C
from pathlib import Path  # 路径
import sys  # 导入
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")  # 项目根
sys.path.insert(0, str(ROOT / "code"))  # 项目代码
from mlpipe import params as P  # 冻结参数
from snn2pipe import ops as O2  # 通用计数
from snn3pipe import ops_trad as OT  # 旧公式与新配置组合


def parse(gen_path, stream_path):  # 读实际导出配置
    g = Path(gen_path).read_text(encoding="utf-8-sig")  # 生成 C
    s = Path(stream_path).read_text(encoding="utf-8-sig")  # 流式代码
    fs = int(re.search(r"\.eeg_fs = (\d+)", g).group(1))  # 采样率
    n_ch = int(re.search(r"\.n_brain = (\d+)", g).group(1))  # 头皮电极
    n_bands = int(re.search(r"\.n_bands = (\d+)", g).group(1))  # 频带数
    eb = re.search(r"static const bci_stage_t eb_st\[(\d+)\] = (.*?);", g, re.S)  # 基础滤波
    base_secs = sum(int(x) for x in re.findall(r"\.nsec = (\d+)", eb.group(2)))  # 基础节数
    band_secs = 0  # 频带节数
    for name in re.findall(r"static const bci_cascade_t bands\[\d+\] = \{(.*?)\};", g, re.S)[0].split("},"):  # 每个频带
        m = re.search(r"\.st = (bd\d+_st)", name)  # 阶段名
        if m:  # 有
            block = re.search(r"static const bci_stage_t " + m.group(1) + r"\[\d+\] = (.*?);", g, re.S).group(1)  # 阶段定义
            band_secs += sum(int(x) for x in re.findall(r"\.nsec = (\d+)", block))  # 加节数
    ref0 = int(re.search(r"#define\s+EEG_REF0\s+\((-?\d+)\)", s).group(1))  # 参考起点
    ref1 = int(re.search(r"#define\s+EEG_REF1\s+\((-?\d+)\)", s).group(1))  # 参考终点
    task = int(re.search(r"#define\s+EEG_TASK\s+(\d+)", s).group(1))  # 任务窗
    return fs, n_ch, n_bands, base_secs, band_secs, ref1 - ref0, task  # 返回


def main():  # 主程序
    fs, n_ch, n_bands, base_secs, band_secs, n_ref, n_task = parse(
        ROOT / "board_deploy/build/gen_fold58/bci_signal_gen.c",
        ROOT / "board_deploy/core/bci_stream.c")  # 实际配置
    params = P.load_params()  # 参数
    n_samples = fs * 15  # 15 秒前端
    e1 = O2.plus(O2.sos(base_secs, n_samples, n_ch), O2.sos(band_secs, n_samples, n_ch),
                 {"mult": n_ch * n_bands * (n_ref + n_task), "add": n_ch * n_bands * (n_ref + n_task),
                  "cmp": 0, "special": 0, "mem": 0},
                 {"mult": 0, "add": 0, "cmp": 2 * n_ch * n_bands, "special": 3 * n_ch * n_bands, "mem": 0})  # E1
    rows = []  # 输出
    for task in ("T1", "T2"):  # 两任务
        dim = n_ch * n_bands  # E1 维数
        a = O2.plus(e1, OT.head_ops(dim))  # A
        c = O2.plus(e1, OT.n3_ops(params), OT.lin_dec_ops(dim, 144))  # C
        note_a = f"E1 {dim}维+1；{n_bands}频带×4节；EEG {n_ch}ch；15s/{fs}Hz；E1参考{n_ref}+任务{n_task}样本"
        note_c = f"E1 {dim}维 + N3 144维；{n_bands}频带×4节；EEG {n_ch}ch；15s/{fs}Hz；E1参考{n_ref}+任务{n_task}样本"
        rows.append(["A-E1-LDA", task, int(a["mult"]), n_bands, dim, note_a])  # A 行
        rows.append(["C-E1-N3-DEC-LDA", task, int(c["mult"]), n_bands, dim + 144, note_c])  # C 行
    out = ROOT / "交接输出/2026-11-05_最终九路线/传统乘法计数_三频带.csv"  # 输出
    out.parent.mkdir(parents=True, exist_ok=True)  # 目录
    with open(out, "w", encoding="utf-8-sig", newline="") as f:  # 写出
        w = csv.writer(f)  # 写
        w.writerow(["route", "task", "mult_per_trial", "bands", "feature_dim", "说明"])  # 表头
        w.writerows(rows)  # 内容
    old_a = int(OT.route_ops("A-E1-LDA", params)["mult"])  # 旧 A
    old_c = int(OT.route_ops("C-E1-N3-DEC-LDA", params)["mult"])  # 旧 C
    new_a, new_c = rows[0][2], rows[1][2]  # 新值（A T1、C T1）
    text = (f"三频带按实际 gen_fold58 的每频带 4 节重算 A={new_a:,}、C={new_c:,}，较四频带旧值 "
            f"A={old_a:,}、C={old_c:,} 分别增加 {new_a - old_a:,}（+{(new_a - old_a) / old_a * 100:.2f}%）和 "
            f"{new_c - old_c:,}（+{(new_c - old_c) / old_c * 100:.2f}%）；频带少 1 个，但每频带节数由 2 增至 4，净增。")  # 一句话
    (out.parent / "传统乘法计数_三频带_说明.txt").write_text(text + "\n", encoding="utf-8")  # 说明
    print(text)  # 输出


if __name__ == "__main__":  # 入口
    main()  # 运行