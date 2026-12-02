"""v3.2 发送计划的单元测试（无板，可控时钟）：两路同轴映射、试次预告、预装与计时原点、同刻顺序、fast 与 realtime 一致。
用法：python tests/test_replay_schedule.py   （全部通过时退出码 0）
"""
import os  # 路径
import struct  # 解包
import sys  # 导入、退出码

import numpy as np  # 数值

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "code"))
from replay import (build_schedule, check_schedule, session_delta, stream_session, trial_samples, nirs_send_time, eeg_send_time,
                    NEED_E1, NEED_EEGNET, NEED_N1, NEED_N3, NEED_NIRSNET, ROUTE_NEED, T_TRIAL, T_EEG, T_NIRS)  # 被测函数

ALL = NEED_E1 | NEED_EEGNET | NEED_N1 | NEED_N3 | NEED_NIRSNET
fails = []


def check(name, cond, detail=None):
    print(("通过 " if cond else "失败 ") + name + (f"：{detail}" if detail is not None and not cond else ""))
    if not cond:
        fails.append(name)


class Clock:
    """可控时钟：sleep 推进时间，send 也消耗一点时间（模拟传输）。"""
    def __init__(self):
        self.t = 1000.0
    def __call__(self):
        return self.t
    def sleep(self, d):
        self.t += d


class FakeLink:
    """记录发送的帧；wait_room/poll/drain 不阻塞。"""
    def __init__(self, clock, cost=0.0):
        self.clock, self.cost, self.frames, self.drains = clock, cost, [], []
    def wait_room(self):
        pass
    def send(self, typ, payload=b""):
        self.clock.t += self.cost
        self.frames.append((typ, payload, self.clock.t))
        return self.clock.t
    def poll(self, timeout=0):
        pass
    def raise_errors(self):
        pass
    def drain(self):
        self.drains.append((len(self.frames), self.clock.t))


def run(ev, n_eeg, n_nirs, mode, cost=0.0):
    c = Clock(); L = FakeLink(c, cost)
    eeg = np.zeros((n_eeg, 2), "<f4"); nirs = np.zeros((n_nirs, 3), "<f4")
    payloads = [struct.pack("<I", k) for k in range(100)]
    t0, sent = stream_session(L, ev, payloads, eeg, nirs, mode, clock=c, sleep=c.sleep)
    return t0, sent, L


# 1. 手算例：delta = 50 s，fNIRS i=600 → 10 s；te=10 s、tn=60 s → EEG 最后所需 3999 → 19.995 s，fNIRS 最后所需 699 → 19.9 s
check("手算 fNIRS 映射", abs(nirs_send_time(600, 1, 50.0) - 10.0) < 1e-12)
w = trial_samples(10000.0, 60000.0, ALL)
check("手算 EEG 最后所需样本", w["e_last"] == 3999, w)
check("手算 fNIRS 最后所需样本", w["n_last"] == 699, w)
ev, info = build_schedule(8000, 1500, [(10000.0, 60000.0)], ALL, 50.0)
i0 = info[0]
check("手算 EEG 末样本映射时刻", abs(i0["t_e_last"] - 19.995) < 1e-9, i0.get("t_e_last"))
check("手算 fNIRS 末样本映射时刻", abs(i0["t_n_last"] - 19.9) < 1e-9, i0.get("t_n_last"))
check("单样本 fNIRS 块内等待为 0", abs(i0["block_wait_n"]) < 1e-9, i0["block_wait_n"])
check("EEG 块内等待（末样本是块尾）为 0", abs(i0["block_wait_e"]) < 1e-9, i0["block_wait_e"])
# 预告：EEG 参考起点 1000/200 = 5 s；fNIRS 参考起点 550/10 − 50 = 5 s → 预告 4 s
check("预告取两路较早参考起点 − 1 秒", abs(i0["announce"] - 4.0) < 1e-9, i0["announce"])
bad, most = check_schedule(ev, info, 8000, 1500)
check("手算例自检通过", not bad, bad)

# 2. delta 取中位数、残差带符号；事件相配核对
d, r = session_delta([30000, 60000, 90000], [81200, 111280, 141250])
check("delta 为中位数", abs(d - 51.25) < 1e-9, d)
check("残差带符号", abs(r[0] + 0.05) < 1e-9 and abs(r[1] - 0.03) < 1e-9, r)
for name, te, tn in (("事件数不等", [1, 2], [1]), ("非有限", [1, np.nan], [1, 2]), ("不递增", [2, 1], [1, 2])):
    try:
        session_delta(te, tn); ok = False
    except ValueError:
        ok = True
    check(f"事件核对拒绝：{name}", ok)

# 3. 正 / 零 / 负 delta、非整采样 onset、A/B/C 与深度路线开关
for delta in (51.2, 0.0, -7.3):
    for te in (30000.0, 30002.5, 30004.99):  # 非整采样 onset
        tn = te + delta * 1000.0
        n_eeg, n_nirs = 200 * 120, int(10 * (120 + max(delta, 0) + 5))
        for rname, need in list(ROUTE_NEED.items()) + [("ALL", ALL)]:
            ev, info = build_schedule(n_eeg, n_nirs, [(te, tn), (te + 40000.0, tn + 40000.0)], need, delta)
            bad, most = check_schedule(ev, info, n_eeg, n_nirs)
            kinds = {e[2] for e in ev}
            ok_kind = (("E" in kinds) == bool(need & (NEED_E1 | NEED_EEGNET))) and (("N" in kinds) == bool(need & (NEED_N1 | NEED_N3 | NEED_NIRSNET)))
            check(f"delta={delta} te={te} {rname}：自检通过且只含所需模态", not bad and ok_kind, (bad, kinds))
            neg = [e for e in ev if e[0] < 0]
            check(f"delta={delta} te={te} {rname}：预装只在 delta>0 且含 fNIRS 时出现",
                  bool(neg) == (delta > 0 and bool(need & (NEED_N1 | NEED_N3 | NEED_NIRSNET))), len(neg))

# 4. 首 / 中 / 尾块：EEG 末块不足 20 个样本，发送时刻是末样本时刻
ev, _ = build_schedule(205, 0, [], NEED_E1, 0.0)
E = [e for e in ev if e[2] == "E"]
check("EEG 首块时刻", abs(E[0][0] - 19 / 200) < 1e-12)
check("EEG 中块时刻", abs(E[5][0] - eeg_send_time(100, 20)) < 1e-12)
check("EEG 尾块 5 个样本、时刻为末样本", E[-1][3] == 200 and E[-1][4] == 5 and abs(E[-1][0] - 204 / 200) < 1e-12, E[-1])

# 5. 同刻顺序：预告 → fNIRS → EEG；同一模态严格按样本顺序
ev, info = build_schedule(4000, 400, [(10000.0, 10000.0)], ALL, 0.0)
same = [e for e in ev if abs(e[0] - 0.095) < 1e-12 or abs(e[0] - 0.1) < 1e-12]
order_ok = all(not (a[0] == b[0] and a[1] > b[1]) for a, b in zip(ev, ev[1:]))
check("同刻先后：预告 → fNIRS → EEG", order_ok)
for k in ("E", "N"):
    idx = [e[3] for e in ev if e[2] == k]
    check(f"{k} 样本顺序严格递增", idx == sorted(idx) and len(set(idx)) == len(idx))

# 6. 预告晚于数据时自检能发现（构造：把预告挪到最后）
ev, info = build_schedule(8000, 1500, [(10000.0, 60000.0)], ALL, 50.0)
info[0]["pos_announce"] = len(ev)
bad, _ = check_schedule(ev, info, 8000, 1500)
check("自检发现预告晚于所需数据", any("预告" in b for b in bad), bad)
# 超出数据范围
ev, info = build_schedule(3000, 1500, [(10000.0, 60000.0)], ALL, 50.0)
bad, _ = check_schedule(ev, info, 3000, 1500)
check("自检发现所需样本超出数据", any("超出" in b for b in bad), bad)
# 同时待处理试次超过 3 个
tr = [(10000.0 + 1000 * k, 10000.0 + 1000 * k) for k in range(5)]
ev, info = build_schedule(20000, 1000, tr, ALL, 0.0)
bad, most = check_schedule(ev, info, 20000, 1000)
check("自检发现同时待处理试次超过 3", most == 5 and any("槽" in b for b in bad), (most, bad))

# 7. 预装与计时原点；fast 与 realtime 发送同一序列；realtime 按映射时刻发送
ev, info = build_schedule(200 * 30, 10 * 90, [(10000.0, 60000.0)], ALL, 50.0)
n_pre = sum(1 for e in ev if e[0] < 0)
tf, sf, Lf = run(ev, 200 * 30, 10 * 90, "fast")
tr_, sr, Lr = run(ev, 200 * 30, 10 * 90, "realtime")
check("fast 与 realtime 帧序列相同", [(f[0], f[1]) for f in Lf.frames] == [(f[0], f[1]) for f in Lr.frames])
check("预装帧数为 500（fNIRS 0～499 映射为负）", n_pre == 500, n_pre)
check("预装后先等待确认再设原点", Lr.drains and Lr.drains[0][0] == n_pre and abs(Lr.drains[0][1] - tr_) < 1e-12, (Lr.drains, tr_))
check("预装帧保留原编号与顺序", [struct.unpack("<I", Lr.frames[k][1][:4])[0] for k in range(n_pre)] == list(range(n_pre)))
dev = max(abs((sr[p] - tr_) - ev[p][0]) for p in range(n_pre, len(ev)))
check("realtime 每帧在映射时刻发送（可控时钟）", dev < 1e-9, dev)
# 有传输耗时时，迟到量为正且被记录（不被 clamp）
tc, sc, _ = run(ev, 200 * 30, 10 * 90, "realtime", cost=0.2)
late = max((sc[p] - tc) - ev[p][0] for p in range(n_pre, len(ev)))
check("传输积压表现为正迟到量", late > 0.1, late)

print(f"共 {len(fails)} 项失败" if fails else "全部通过")
sys.exit(1 if fails else 0)
