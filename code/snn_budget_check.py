"""SNN-01 第 8 节：真实训练前的算力预算登记。只用随机合成脉冲数组计时，不读取任何真实数据。
做法：
1. 每个结构单进程计时（先预热一次，排除即时编译与首次调用开销），再在 12 个进程同时运行时计时，得到并行减速倍数；
2. 按 run_snn.run_folds 的调度规则（12 个工作进程、窗口 12 折、S-C 在同折 S-A 与 S-B 完成后提交、先进先出）模拟总时长；
3. 按第 8 节的顺序取第一个总时长落在约 2 天以内的档位，结果写入 JSON。
用法：python snn_budget_check.py --out <输出目录>"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):  # 与正式运行相同：每个进程单线程
    os.environ[_v] = "1"  # 设置
import sys, time, json, argparse, platform  # 标准库
import concurrent.futures as cf, multiprocessing as mp  # 多进程
import numpy as np  # 数组

HERE = os.path.dirname(os.path.abspath(__file__))  # 代码目录（不写死路径）
sys.path.insert(0, HERE)  # 导入本项目包

DIMS = {"eeg": (1000, 30), "nirs": (100, 72), "eog": (1000, 2), "eeg_ref": (300, 30), "nirs_ref": (30, 72)}  # 输入（时间步, 路数），与数据池一致（EEG 30 电极、眼电 2 路、fNIRS 72 行）；编码后为 2×路数
DENSITY = 0.012  # 合成输入脉冲密度（只影响稀疏前向的一小部分开销）
LADDER = [(300, 25), (150, 15)]  # 第 8 节本机档位
LIMIT_H = 48.0  # “约 2 天”
WORKERS, WINDOW = 12, 12  # 与 run_snn 默认相同
N_IN = {"T1": 1260, "T2": 20}  # 内层训练试次（名义值，未扣拒绝，偏保守）
N_FIN = {"T1": 1680, "T2": 40}  # 最终训练试次（名义值）
K_IN = {"T1": 4, "T2": 2}  # 内层组数
OVERHEAD_S = 3.0  # 每次拟合的固定开销估计（编码、检查点评估、记录；秒，保守）
STRUCTS = ["S-A", "S-B", "S-C", "S-EOG", "S-EEG-REF", "S-NIRS-REF"]  # 训练的结构


def _job(args):
    """在工作进程中：预热一次后，计时一次 fit 的每轮耗时（秒/轮）。"""
    st, n, epochs = args  # 结构、试次数、轮数
    import torch; torch.set_num_threads(1)  # 单线程
    from dlpipe import config as DCF  # 第二阶段训练设置
    from snnpipe import config as SC, train as ST  # 第三阶段
    dlp, snn = DCF.load_dl_params(), SC.load_params()  # 冻结参数
    if st == "S-C":  # 双模态：用两个分支各自的第一个候选
        cand = SC.candidates(snn, "S-C", (SC.candidates(snn, "S-A")[0], SC.candidates(snn, "S-B")[0]))[0]  # 继承设置
    else:
        cand = SC.candidates(snn, st)[0]  # 第一个候选或对照固定设置
    sett = SC.branch_settings(st, cand)  # 分支设置
    rng = np.random.default_rng(0)  # 固定随机数
    arrays = {br: (rng.random((n, DIMS[key][0], 2 * DIMS[key][1])) < DENSITY).astype(np.uint8)
              for br, (key, *_r) in SC.BRANCHES[st].items()}  # 合成脉冲
    y = rng.integers(0, 2, n)  # 合成标签
    n_in = {k: v.shape[2] for k, v in arrays.items()}  # 输入维度
    ST.fit(st, sett, n_in, {k: v[:64] for k, v in arrays.items()}, y[:64], 1, 1, dlp["training"])  # 预热（编译、首次调用）
    t0 = time.perf_counter()  # 计时
    ST.fit(st, sett, n_in, arrays, y, 1, epochs, dlp["training"])  # 计时的拟合
    return (time.perf_counter() - t0) / epochs  # 秒/轮


def measure(epochs=3):
    """单进程与 12 进程并行的每轮耗时。"""
    ctx = mp.get_context("spawn")  # 与正式运行相同
    single, par = {}, {}  # 结果
    with cf.ProcessPoolExecutor(1, mp_context=ctx) as ex:  # 单进程
        for st in STRUCTS:
            n = 1260 if st in ("S-A", "S-B", "S-C") else 1680  # 主模型按内层规模，对照按最终规模
            single[st] = (n, list(ex.map(_job, [(st, n, epochs)]))[0])  # 记录
            print(f"  单进程 {st}（{n} 试次）：{single[st][1]:.3f} 秒/轮", flush=True)  # 进度
    for st in STRUCTS:  # 12 进程同时运行同一结构
        n = single[st][0]  # 同规模
        with cf.ProcessPoolExecutor(WORKERS, mp_context=ctx) as ex:
            r = list(ex.map(_job, [(st, n, epochs)] * WORKERS))  # 并行
        par[st] = float(np.mean(r))  # 平均
        print(f"  {WORKERS} 进程 {st}：{par[st]:.3f} 秒/轮", flush=True)  # 进度
    return single, par  # 返回


def unit_work(task, st, E, per_trial):
    """一个（任务、外层折、结构）单元的单进程工作量（秒）：与 snnpipe.evaluate.run_fold 的拟合次数一致。"""
    if st in ("S-A", "S-B"):  # 8 个候选 × 内层组 + 1 次最终拟合
        fits = [(N_IN[task], E)] * (8 * K_IN[task]) + [(N_FIN[task], E)]
    elif st == "S-C":  # 内层组 + 1 次最终拟合
        fits = [(N_IN[task], E)] * K_IN[task] + [(N_FIN[task], E)]
    else:  # 对照：只做最终拟合，E_max/2 轮
        fits = [(N_FIN[task], E // 2)]
    return sum(n * e * per_trial[st] + OVERHEAD_S for n, e in fits)  # 合计


def simulate(E, per_trial, slow, subjects=29):
    """按 run_folds 的调度规则做事件模拟；同时运行 n 个单元时，各单元按其结构的 12 进程减速倍数线性插值减速。返回小时。"""
    folds = [("T1", s) for s in range(1, subjects + 1)] + [("T2", s) for s in range(1, subjects + 1)]  # 外层折顺序
    first = ["S-A", "S-B", "S-EOG", "S-EEG-REF", "S-NIRS-REF"]  # 打开折时提交的单元（同 run_folds）
    queue, pend, run, done, opened, t = list(folds), [], {}, {}, [], 0.0  # 状态

    def open_next():
        f = queue.pop(0); opened.append(f); done[f] = set()  # 打开
        pend.extend((f, s) for s in first)  # 提交

    while queue and len(opened) < WINDOW: open_next()  # 初始窗口
    while pend or run:
        while pend and len(run) < WORKERS:  # 进程池先进先出
            f, s = pend.pop(0); run[(f, s)] = [unit_work(f[0], s, E, per_trial), s]  # 开始
        n = len(run)  # 同时运行数
        rate = {k: 1.0 / (1 + (slow[v[1]] - 1) * (n - 1) / (WORKERS - 1)) for k, v in run.items()}  # 单进程秒 / 墙钟秒
        k0 = min(run, key=lambda k: run[k][0] / rate[k]); dt = run[k0][0] / rate[k0]  # 下一个完成的单元
        t += dt  # 推进
        for k in run: run[k][0] -= dt * rate[k]  # 扣除
        for k in [k for k in run if run[k][0] <= 1e-6]:  # 完成
            f, s = k; del run[k]; done[f].add(s)  # 记录
            if s in ("S-A", "S-B") and {"S-A", "S-B"} <= done[f]: pend.append((f, "S-C"))  # 提交 S-C
            if len(done[f]) == len(STRUCTS):  # 折完成
                opened.remove(f)
                if queue: open_next()  # 下一折
    return t / 3600  # 小时


def main():
    ap = argparse.ArgumentParser(description="SNN-01 第 8 节算力预算登记（只用合成数据）")  # 参数
    ap.add_argument("--out", required=True, help="输出目录")  # 输出
    a = ap.parse_args()  # 解析
    os.makedirs(a.out, exist_ok=True)  # 目录
    print("计时（合成数据）……", flush=True)  # 进度
    single, par = measure()  # 计时
    per_trial = {st: single[st][1] / single[st][0] for st in STRUCTS}  # 每试次每轮（单进程）
    slow = {st: max(par[st] / single[st][1], 1.0) for st in STRUCTS}  # 12 进程减速倍数
    est = {f"{E}/{C}": round(simulate(E, per_trial, slow), 2) for E, C in LADDER}  # 各档估计
    chosen = next(((E, C) for E, C in LADDER if est[f"{E}/{C}"] <= LIMIT_H), None)  # 第一个落在约 2 天以内的档位
    rec = {"rule": "SNN-01 v1.2 第 8 节：依次取第一个本机总时长约 2 天以内的档位；都超出则云端按 300/25",
           "data": "随机合成脉冲数组，不涉及真实数据", "input_density": DENSITY, "workers": WORKERS, "window": WINDOW,
           "nominal_trials": {"inner": N_IN, "final": N_FIN}, "fit_overhead_seconds": OVERHEAD_S,
           "single_process_seconds_per_epoch": {st: {"trials": single[st][0], "seconds": round(single[st][1], 4)} for st in STRUCTS},
           "parallel12_seconds_per_epoch": {st: round(par[st], 4) for st in STRUCTS},
           "slowdown12": {st: round(slow[st], 3) for st in STRUCTS},
           "estimated_wall_hours": est, "limit_hours": LIMIT_H,
           "chosen": {"max_epochs": chosen[0], "checkpoint_every": chosen[1]} if chosen else "cloud_300_25",
           "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count(), "python": platform.python_version()},
           "at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "caveats": "名义试次数未扣拒绝（偏保守）；未计停电暂停与搬动电脑的间断；真实数据的隐藏层发放率可能不同，只影响稀疏前向部分"}  # 记录
    with open(os.path.join(a.out, "budget_timing.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)  # 写出
    print(json.dumps({"estimated_wall_hours": est, "chosen": rec["chosen"]}, ensure_ascii=False), flush=True)  # 结果


if __name__ == "__main__":
    main()
