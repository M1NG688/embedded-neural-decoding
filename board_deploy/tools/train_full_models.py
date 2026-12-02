"""训练上板用的全员模型：每条选定路线用全部 29 名被试 × 60 个试次训练一个模型（2026-10-28 用户确认）。

路线选择（T1、T2 帕累托最优 → 等权平均最高 → 并列取更简单）：
  传统：A-E1-LDA、B-N1-LDA、C-E1-N3-DEC-LDA；深度：R1-A、R2-B、R1-C-DEC（= R1-A 与 R1-B 概率平均，需另训 R1-B）。
深度模型超参数：T1 各外层折所选候选的众数，轮数取中位数，不再调参、不接触测试数据。
这些模型没有留出数据，准确率以离线交叉验证结果为准；这里只报告训练集成绩作为训练是否正常的检查。
"""
import argparse  # 命令行
import collections  # 众数
import json  # 读写
import os  # 路径
import statistics  # 中位数
import sys  # 导入项目代码
import time  # 计时
import numpy as np  # 数值计算

HERE = os.path.dirname(os.path.abspath(__file__))  # tools 目录
DEPLOY = os.path.dirname(HERE)  # board_deploy
ROOT = os.path.dirname(DEPLOY)  # 项目根目录
sys.path.insert(0, os.path.join(ROOT, "code"))  # 导入 mlpipe、dlpipe
sys.path.insert(0, HERE)  # 导入同目录工具
from export_models import load_local_config  # 本机配置

ML_ROUTES = ["A-E1-LDA", "B-N1-LDA", "C-E1-N3-DEC-LDA"]  # 传统路线
DL_TRAIN = ["R1-A", "R1-B", "R2-B"]  # 需要训练的深度结构（R1-C-DEC 由 R1-A、R1-B 组合）


def train_ba(y, score, thr):
    """训练集平衡准确率（只作训练是否正常的检查）。"""
    pred = score > thr  # 判别
    return 0.5 * (np.mean(pred[y == 1]) + np.mean(~pred[y == 0]))  # 两类召回率平均


def main():
    ap = argparse.ArgumentParser(description="训练上板全员模型")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "上板全员模型_20261028"))  # 输出目录
    a = ap.parse_args()
    import torch  # 深度模型
    from mlpipe import params as P, data_io, structures as S, evaluate as EV  # 第一阶段
    from mlpipe.featuretable import take_rows  # 取行
    from dlpipe import inputs as IN, config as CF, nets, train as TR, evaluate as DEV  # 第二阶段
    cfgl = load_local_config()  # 本机配置
    params = P.load_params(); chmap = data_io.load_channel_map()  # 冻结参数与通道映射
    raw_root = cfgl["data_root"] or params["data"]["raw_root"]  # 原始数据
    with open(os.path.join(cfgl["dl_run"], "effective_config.json"), encoding="utf-8") as f:
        eff = json.load(f)  # 第二阶段生效设置（含参数哈希）
    dlp, a1 = eff["dlp"], eff["a1"]  # 两份设置
    os.makedirs(a.out, exist_ok=True)  # 输出目录
    t0 = time.time()  # 计时
    data = {s: IN.build_dl_subject(data_io.load_subject(raw_root, s, params), params, chmap) for s in params["data"]["subjects"]}  # 29 人的特征表与网络输入
    pool = DEV.Pool(data)  # 拼接
    print(f"数据读取完成：{len(pool.t['label'])} 个试次，用时 {time.time() - t0:.0f} 秒", flush=True)
    summary = {"rule": "T1/T2 帕累托最优 → 等权平均最高 → 并列取更简单；深度模型取 T1 各折候选众数与轮数中位数",
               "n_trials_total": int(len(pool.t["label"])), "params_sha256": params["_sha256"], "models": {}}  # 汇总

    # 传统路线
    structs = {s["id"]: s for s in S.load_structures()[0]}  # 冻结的结构清单
    for rid in ML_ROUTES:
        st = structs[rid]  # 结构定义
        m = EV.Fitted(st, params).fit(pool.t)  # 全部试次拟合（内部按接受条件筛选）
        pr = m.predict(pool.t)  # 训练集分数
        acc = pr["accepted"]  # 被接受的试次
        ba = train_ba(pool.t["label"][acc], pr["score"][acc], 0.0)  # 训练集成绩
        rec = {"route": rid, "fusion": st["fusion"], "branches": st["branches"], "heads": m.export(),
               "train_counts": m.train_counts_, "n_accepted": int(acc.sum()), "train_BA": float(ba)}  # 记录
        with open(os.path.join(a.out, f"{rid}.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)  # 保存
        summary["models"][rid] = {"n_accepted": rec["n_accepted"], "train_BA": rec["train_BA"]}  # 汇总
        print(f"[完成] {rid}：{rec['n_accepted']} 个试次，训练集 BA {ba:.3f}", flush=True)

    # 深度路线
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备
    tcfg, ncfg = dlp["training"], CF.net_cfg(dlp, a1)  # 训练与网络设置
    all_rows = np.arange(len(pool.t["label"]))  # 全部试次
    probs = {}  # 训练集概率（组合 R1-C-DEC 用）
    for st in DL_TRAIN:
        ms = [json.load(open(os.path.join(cfgl["dl_run"], "folds", f"T1_s{s:02d}", f"{st}_model.json"), encoding="utf-8"))
              for s in params["data"]["subjects"]]  # T1 各外层折的模型记录
        mode_idx = collections.Counter(m["chosen_candidate"]["index"] for m in ms).most_common(1)[0][0]  # 候选众数
        cand = [m["chosen_candidate"] for m in ms if m["chosen_candidate"]["index"] == mode_idx][0]  # 该候选
        epochs = int(statistics.median(m["chosen_epochs"] for m in ms))  # 轮数中位数
        Xtr, ytr, (Xall,), std_rec, counts = DEV.prepare(pool, st, all_rows, [all_rows], params, device)  # 标准化只用被接受的训练试次拟合
        seed = CF.fit_seed(st, "T1", 0, cand["index"], 0)  # 种子：外层号 0 表示全员模型（正式运行用 1–29）
        t1 = time.time()
        model, frec, _ = TR.fit(st, cand, ncfg, Xtr, ytr, seed, epochs, tcfg, device)  # 训练到选定轮数
        p = TR.predict_proba(model, Xall)  # 全部试次概率
        acc = EV.accept_mask(pool.t, CF.need(st), params)  # 接受条件
        probs[st] = (p, acc)  # 记下
        ba = train_ba(pool.t["label"][acc], p[acc], 0.5)  # 训练集成绩
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(a.out, f"{st}_weights.pt"))  # 权重
        rec = {"struct": st, "chosen_candidate": cand, "candidate_votes": dict(collections.Counter(m["chosen_candidate"]["index"] for m in ms)),
               "epochs": epochs, "epochs_by_fold": [m["chosen_epochs"] for m in ms], "seed": seed, "standardization": std_rec,
               "train_counts": counts, "n_accepted": int(acc.sum()), "train_BA": float(ba), "seconds": time.time() - t1,
               "device": device.type, "deployed_parameters": nets.deployed_params(model)}  # 记录
        with open(os.path.join(a.out, f"{st}_model.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)
        summary["models"][st] = {k: rec[k] for k in ("chosen_candidate", "epochs", "seed", "n_accepted", "train_BA", "seconds")}
        print(f"[完成] {st}：候选 {cand['index']}，{epochs} 轮，训练集 BA {ba:.3f}，用时 {rec['seconds']:.0f} 秒", flush=True)
    (pa, aa), (pb, ab) = probs["R1-A"], probs["R1-B"]  # 组合 R1-C-DEC
    acc = aa & ab  # 两路都满足
    ba = train_ba(pool.t["label"][acc], 0.5 * (pa[acc] + pb[acc]), 0.5)  # 训练集成绩
    summary["models"]["R1-C-DEC"] = {"composed_of": ["R1-A", "R1-B"], "rule": "两路心算概率等权平均", "n_accepted": int(acc.sum()), "train_BA": float(ba)}
    print(f"[完成] R1-C-DEC（R1-A 与 R1-B 概率平均）：训练集 BA {ba:.3f}", flush=True)
    summary["seconds_total"] = time.time() - t0  # 总用时
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)  # 汇总
    print(f"全部完成，输出：{a.out}", flush=True)


if __name__ == "__main__":
    main()
