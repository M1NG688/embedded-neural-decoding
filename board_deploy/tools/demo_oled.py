"""OLED 演示：按真实速度（或加速）把一名被试的原始数据发给装了演示固件的开发板，屏幕显示当前试次、预测、对错与累计正确率。
真实标签编码在试次编号的百万位（标签 × 1000000 + 原编号），只用于屏幕显示对错；板上计算不使用标签。
演示不作为任何正式结果。

用法：python tools/demo_oled.py --port COM3 --gen build/gen_route_A-E1-LDA --subject 1 --route A-E1-LDA --task T1 [--speed 1] [--from-trial 1]
"""
import argparse  # 命令行
import json  # 读清单
import os  # 路径
import struct  # 打包
import sys  # 导入
import time  # 计时

HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOY = os.path.dirname(HERE)
ROOT = os.path.dirname(DEPLOY)
sys.path.insert(0, os.path.join(ROOT, "code")); sys.path.insert(0, HERE)
from export_models import load_local_config  # 本机配置
from replay import (Link, onset, ROUTE_NEED, NEED_E1, NEED_EEGNET, NEED_NIRS, T_SESSION, T_TRIAL, T_EEG, T_NIRS,
                    EEG_PER_TICK, eeg_send_time, nirs_send_time, T2_TEST_SESSION)  # 与回放相同的协议与时刻


def main():
    ap = argparse.ArgumentParser(description="OLED 演示")
    ap.add_argument("--port", required=True); ap.add_argument("--gen", required=True)
    ap.add_argument("--subject", type=int, default=1); ap.add_argument("--route", default="A-E1-LDA")
    ap.add_argument("--task", choices=["T1", "T2"], default="T1", help="T1 跨被试（60 次），T2 被试内（第 6 段 20 次）")
    ap.add_argument("--speed", type=float, default=1.0, help="播放倍速：1 为真实速度")
    ap.add_argument("--from-trial", type=int, default=1, help="从第几个试次开始按倍速播放（之前的数据尽快发送，滤波状态照常累积）")
    a = ap.parse_args()
    from mlpipe import params as P, data_io
    import numpy as np
    man = json.load(open(os.path.join(a.gen, "manifest.json"), encoding="utf-8"))
    name = f"{a.task}_s{a.subject:02d}/{a.route}"
    mid = next((m["index"] for m in man["models"] if m["name"] == name), None)
    if mid is None:
        raise SystemExit(f"导出目录中没有 {name}")
    need = ROUTE_NEED[a.route]
    cfgl = load_local_config(); params = P.load_params()
    sessions = data_io.load_subject(cfgl["data_root"] or params["data"]["raw_root"], a.subject, params)
    if a.task == "T2":
        sessions = [s for s in sessions if s.original_session == T2_TEST_SESSION]
    link = Link(a.port, 921600)
    time.sleep(1.5); link.s.reset_input_buffer()
    link.send(0x01); link.poll(5.0)
    print("开发板：", getattr(link, "hello", None), flush=True)
    count = 0  # 已播放的试次数（用于 --from-trial）
    for sess in sessions:
        y = data_io.session_labels(sess, params)  # 心算 = 1
        eeg = np.ascontiguousarray(sess.eeg, dtype="<f4"); nirs = np.ascontiguousarray(sess.nirs, dtype="<f4")
        trials = []
        for k in range(len(sess.eeg_onset_ms)):
            te, tn = float(sess.eeg_onset_ms[k]), float(sess.nirs_onset_ms[k])
            n0, nd, m0 = onset(te, 200), onset(te, 100), onset(tn, 10)
            firsts = []
            if need & (NEED_E1 | NEED_EEGNET):
                firsts += [(n0 - 1000) / 200.0, 2 * (nd - 500) / 200.0]
            if need & NEED_NIRS:
                firsts.append((m0 - 50) / 10.0)
            tid = int(y[k]) * 1000000 + a.subject * 10000 + sess.original_session * 100 + (k + 1)  # 标签编码在百万位
            count += 1
            trials.append([min(firsts) - 1.0, struct.pack("<Idd", tid, te, tn) + struct.pack("<HH", 1, mid), count])
        ev = []
        if need & (NEED_E1 | NEED_EEGNET):
            ev += [(eeg_send_time(e0, min(EEG_PER_TICK, len(eeg) - e0)), 1, "E", e0, min(EEG_PER_TICK, len(eeg) - e0)) for e0 in range(0, len(eeg), EEG_PER_TICK)]
        if need & NEED_NIRS:
            ev += [(nirs_send_time(i), 0, "N", i, 1) for i in range(len(nirs))]
        ev.sort(key=lambda e: (e[0], e[1]))
        start_t = next((t[0] for t in trials if t[2] >= a.from_trial), None)  # 开始按倍速播放的数据时刻
        link.send(T_SESSION, bytes([need])); link.wait_room()
        t0, d0 = None, None  # 开始倍速播放时的时钟与数据时刻
        for t_ev, _, kind, i0, n in ev:
            for tr in trials:
                if tr[0] is not None and tr[0] <= t_ev:
                    link.wait_room(); link.send(T_TRIAL, tr[1]); tr[0] = None
            if start_t is not None and t_ev >= start_t:  # 倍速播放
                if t0 is None:
                    t0, d0 = time.perf_counter(), t_ev
                lag = (t_ev - d0) / a.speed - (time.perf_counter() - t0)
                if lag > 0:
                    time.sleep(lag)
            data = eeg[i0:i0 + n] if kind == "E" else nirs[i0:i0 + n]
            link.wait_room(); link.send(T_EEG if kind == "E" else T_NIRS, struct.pack("<IH", i0, n) + data.tobytes())
            link.poll(0); link.raise_errors()
            for r in link.results:  # 终端同步显示
                lab = r["trial"] // 1000000
                pred = (r["value"] > (0.0 if "LDA" in a.route else 0.5)) if r["accepted"] else None
                print(f"  试次 {r['trial'] % 100:2d}：{'未接受' if pred is None else ('心算' if pred else '休息')}"
                      f"（真实 {'心算' if lab else '休息'}）{'' if pred is None else ('✓' if pred == bool(lab) else '✗')}", flush=True)
            link.results = []
        link.drain()
        print(f"第 {sess.original_session} 段播放完毕", flush=True)


if __name__ == "__main__":
    main()
