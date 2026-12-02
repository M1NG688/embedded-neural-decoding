"""第二步：把原始 EEG / fNIRS 数据流回放给开发板，板上完成滤波、特征和模型计算，结果与离线标准答案逐试次比对。

配对规则（防止数据泄露）：被试 s 的数据只交给“留出被试 s”的模型。
  T1（跨被试）：T1_s 折的模型，用于被试 s 的全部 60 个试次；
  T2（被试内）：T2_s 折的模型，只用于冻结测试段（原始段 6）。
判定规则见 replay_eval.py（事前容差、缺失/重复/多出/状态/非有限/接受/判别全部纳入）；任何失败都以非零退出。
只测一条路线时（--routes），板上只打开该路线需要的处理，也只发送该路线需要的模态（BOARD-CODE-01 R1）。

时间口径（BOARD-CODE-01 R3）：
  板上：特征、输入整理、推理、数据齐全→结果就绪（见 core/bci_signal.h）；
  电脑端 host_e2e：发出完成该试次所需的最后一帧 → 收到该结果，含传输与排队。只在 realtime 模式下有意义；
  任务时延（v3）：直接报告"任务起点 → 收到答案"（onset_to_answer，单调时钟，只在 realtime 模式），并披露块内等待；不能把板上计时称为完整时延。
  时间轴（v3.2）：EEG 与 fNIRS 原始记录起点不同。每段用事件标记估计一个固定平移 delta，两路按同一 EEG 时间轴发送（见 build_schedule）。

用法：
  python tools/replay.py --board esp32s3_n8r8 --port COM3 --gen build/gen_s2 --subjects 1
  python tools/replay.py --board esp32s3_n8r8 --port COM3 --gen build/gen_s2_fold58 --mode realtime --routes R1-A
"""
import argparse  # 命令行
import csv  # 逐试次记录
import datetime  # 时间戳
import hashlib  # 原始数据哈希
import json  # 读写
import math  # 向上取整
import os  # 路径
import struct  # 打包
import sys  # 导入、退出码
import time  # 计时
import traceback  # 通信异常上下文（只在失败时写一次）
import numpy as np  # 数值

HERE = os.path.dirname(os.path.abspath(__file__))  # tools 目录
DEPLOY = os.path.dirname(HERE)  # board_deploy
ROOT = os.path.dirname(DEPLOY)  # 项目根目录
sys.path.insert(0, os.path.join(ROOT, "code")); sys.path.insert(0, HERE)  # 导入项目代码与同目录工具
import bci_deploy as BD  # 开发板配置、CRC、固件身份
from export_models import load_local_config  # 本机配置
from replay_eval import evaluate, TOL_LIN, TOL_P  # 判定

T_SESSION, T_TRIAL, T_EEG, T_NIRS, T_STATS = 0x10, 0x11, 0x12, 0x13, 0x14  # 电脑 → 板
R_RESULT, R_ACK, R_STATS, R_ERROR, R_HELLO = 0x90, 0x92, 0x94, 0xFF, 0x81  # 板 → 电脑
NEED_E1, NEED_EEGNET, NEED_N1, NEED_N3, NEED_NIRSNET = 1, 2, 4, 8, 16  # 与 core/bci_signal.h 的 BCI_NEED_* 相同（v3：fNIRS 输出拆开）
NEED_NIRS = NEED_N1 | NEED_N3 | NEED_NIRSNET  # 任一 fNIRS 输出
ROUTE_NEED = {"A-E1-LDA": NEED_E1, "B-N1-LDA": NEED_N1, "C-E1-N3-DEC-LDA": NEED_E1 | NEED_N3,
              "R1-A": NEED_EEGNET, "R2-B": NEED_NIRSNET, "R1-C-DEC": NEED_EEGNET | NEED_NIRSNET}  # 各路线需要的处理
ALL_ROUTES = list(ROUTE_NEED)
T2_TEST_SESSION = 6  # 冻结的被试内测试段（原始段号）
EEG_PER_TICK, TICK_S = 20, 0.1  # 每帧 20 个 EEG 样本（0.1 秒）与 1 个 fNIRS 样本
MAX_INFLIGHT = 3  # 未确认的数据帧上限（约 9 KB，小于板上 16 KB 接收缓冲）
WAIT_POLL_S = 0.002  # realtime 等待期间读串口的粒度（秒）；只影响读回及时性，不改发送时刻


def eeg_send_time(e0, n):
    """EEG 块的发送时刻（数据时间，秒）：块内最后一个样本的时刻，不提前发送（v3 时延口径）。"""
    return (e0 + n - 1) / 200.0


def nirs_send_time(i, n=1, delta=0.0):
    """fNIRS 块的发送时刻：块内最后一个样本映射到 EEG 时间轴的时刻（v3.2：减去本段平移 delta 秒）。"""
    return (i + n - 1) / 10.0 - delta


PRIO_TRIAL, PRIO_NIRS, PRIO_EEG = 0, 1, 2  # 同一时刻的先后：试次预告 → fNIRS → EEG（与 v3 相同）
MAX_TRIALS = 3  # 板上待处理试次槽（core/bci_stream.c）


def session_delta(te_ms, tn_ms):
    """v3.2 一段一个平移：先核对两模态事件一一相配、有限、严格递增，再取 delta = median((tn−te)/1000) 秒。
    返回 delta 与各试次带符号残差（秒）。不逐试次改偏移、不插值、不改样本值。"""
    te = np.asarray(te_ms, dtype=float); tn = np.asarray(tn_ms, dtype=float)
    if te.ndim != 1 or te.shape != tn.shape or len(te) == 0:
        raise ValueError(f"两模态事件数不相配：EEG {te.shape}，fNIRS {tn.shape}")
    if not (np.all(np.isfinite(te)) and np.all(np.isfinite(tn))):
        raise ValueError("事件时间含非有限值")
    if np.any(np.diff(te) <= 0) or np.any(np.diff(tn) <= 0):
        raise ValueError("事件时间不是严格递增")
    d = (tn - te) / 1000.0  # 各试次两时钟之差（秒）
    delta = float(np.median(d))
    return delta, d - delta


def trial_samples(te, tn, need):
    """试次所需样本的首末索引（与板上、离线相同的取窗；不用的模态为 None）。"""
    n0, nd, m0 = onset(te, 200), onset(te, 100), onset(tn, 10)
    w = dict(e_first=None, e_last=None, n_first=None, n_last=None)
    if need & (NEED_E1 | NEED_EEGNET):
        w["e_first"] = min(n0 - 1000, 2 * (nd - 500)); w["e_last"] = max(n0 + 2000, 2 * (nd + 1000)) - 1
    if need & NEED_NIRS:
        w["n_first"] = m0 - 50; w["n_last"] = m0 + 100 - 1
    return w


def build_schedule(n_eeg, n_nirs, trials, need, delta):
    """v3.2 一段的发送计划（fast 与 realtime 共用）。所有时刻都在 EEG 时间轴上（秒）：
    EEG 样本 j → j/200；fNIRS 样本 i → i/10 − delta；每块在块内最后一个样本的映射时刻发送；
    试次预告 = 两路所需最早参考样本的映射时刻中较早者 − 1 秒。时刻为负的事件属于预装阶段。
    trials：[(te_ms, tn_ms), …]（各自原始时钟）。返回 (按时刻排序的事件, 每试次信息)。
    事件：(时刻, 先后, 种类, 起点或试次号, 个数)，种类 'T' 预告、'E' EEG 块、'N' fNIRS 块。"""
    ev, info = [], []
    if need & (NEED_E1 | NEED_EEGNET):
        ev += [(eeg_send_time(e0, min(EEG_PER_TICK, n_eeg - e0)), PRIO_EEG, "E", e0, min(EEG_PER_TICK, n_eeg - e0))
               for e0 in range(0, n_eeg, EEG_PER_TICK)]
    if need & NEED_NIRS:
        ev += [(nirs_send_time(i, 1, delta), PRIO_NIRS, "N", i, 1) for i in range(n_nirs)]
    for k, (te, tn) in enumerate(trials):
        w = trial_samples(te, tn, need)
        firsts = []
        if w["e_first"] is not None:
            firsts.append(w["e_first"] / 200.0)  # EEG 参考窗起点（EEG 轴）
        if w["n_first"] is not None:
            firsts.append(w["n_first"] / 10.0 - delta)  # fNIRS 参考窗起点（同样映射到 EEG 轴）
        w["announce"] = min(firsts) - 1.0
        ev.append((w["announce"], PRIO_TRIAL, "T", k, 0))
        info.append(w)
    ev.sort(key=lambda e: (e[0], e[1], e[3]))  # 时刻 → 同刻先后 → 同一模态内样本顺序
    pos = {(e[2], e[3]): p for p, e in enumerate(ev)}  # 事件在发送顺序中的位置
    for k, w in enumerate(info):
        w["pos_announce"] = pos[("T", k)]
        last_pos, waits = [], {}
        if w["e_first"] is not None:
            b0, b1 = (w["e_first"] // EEG_PER_TICK) * EEG_PER_TICK, (w["e_last"] // EEG_PER_TICK) * EEG_PER_TICK  # 所在块起点
            w["pos_e_first"], w["pos_e_last"] = pos.get(("E", b0)), pos.get(("E", b1))
            last_pos.append(w["pos_e_last"])
            if w["pos_e_last"] is not None:
                w["block_wait_e"] = ev[w["pos_e_last"]][0] - w["e_last"] / 200.0  # 块内等待（EEG）
                w["t_e_last"] = w["e_last"] / 200.0
        if w["n_first"] is not None:
            w["pos_n_first"], w["pos_n_last"] = pos.get(("N", w["n_first"])), pos.get(("N", w["n_last"]))
            last_pos.append(w["pos_n_last"])
            if w["pos_n_last"] is not None:
                w["block_wait_n"] = ev[w["pos_n_last"]][0] - (w["n_last"] / 10.0 - delta)  # 块内等待（fNIRS，同轴）
                w["t_n_last"] = w["n_last"] / 10.0 - delta
        w["pos_done"] = None if any(p is None for p in last_pos) else max(last_pos)  # 该试次最后所需的一帧
    return ev, info


def check_schedule(ev, info, n_eeg, n_nirs, max_trials=MAX_TRIALS):
    """发送计划的自检：所需样本都在数据内、预告先于两路所需的第一个块、块内等待不为负、同时待处理的试次不超过槽数。
    返回问题清单（空表示通过）与同时待处理试次的最大数。"""
    bad = []
    for k, w in enumerate(info):
        if w["e_first"] is not None and not (0 <= w["e_first"] and w["e_last"] < n_eeg):
            bad.append(f"试次 {k + 1}：EEG 所需样本 {w['e_first']}～{w['e_last']} 超出数据 0～{n_eeg - 1}")
        if w["n_first"] is not None and not (0 <= w["n_first"] and w["n_last"] < n_nirs):
            bad.append(f"试次 {k + 1}：fNIRS 所需样本 {w['n_first']}～{w['n_last']} 超出数据 0～{n_nirs - 1}")
        for m in ("e", "n"):
            p = w.get(f"pos_{m}_first")
            if w[f"{m}_first"] is not None and p is not None and not w["pos_announce"] < p:
                bad.append(f"试次 {k + 1}：预告没有早于 {'EEG' if m == 'e' else 'fNIRS'} 第一个所需块")
            bw = w.get(f"block_wait_{m}")
            if bw is not None and bw < -1e-9:
                bad.append(f"试次 {k + 1}：{'EEG' if m == 'e' else 'fNIRS'} 块内等待为负 {bw:.6f} 秒")
    marks = sorted([(w["pos_announce"], 1) for w in info] + [(w["pos_done"], -1) for w in info if w["pos_done"] is not None])
    live = most = 0
    for _, d in marks:  # 预告进入、最后所需帧发出后离开（同一位置先离开后进入不会发生：预告与数据块位置不同）
        live += d; most = max(most, live)
    if most > max_trials:
        bad.append(f"同时待处理的试次最多 {most} 个，超过板上 {max_trials} 个槽")
    return bad, most


def wait_until_with_poll(link, deadline, clock, sleep, step=WAIT_POLL_S, progress=None):
    """在 deadline 之前分小片等待，每片读一次串口；不改变发送时刻的定义。
    clock/sleep 可注入，便于假时钟测试；progress 记录当前事件位置，供通信异常时保存上下文。"""
    while True:
        remain = deadline - clock()
        if remain <= 0:
            return
        link.poll(0)  # 非阻塞读：把等待期间到达的结果/ACK 及时解析
        link.raise_errors()  # 板端错误仍然立即抛出（与原来在下一个事件抛出等价，只是更早）
        sleep(min(remain, step))  # 小片休眠，避免忙等；假时钟下仍精确落到 deadline


def stream_session(link, ev, payloads, eeg, nirs, mode, clock=time.perf_counter, sleep=time.sleep, wait_poll_s=WAIT_POLL_S, progress=None):
    """按计划发送一段（v3.2）。预装阶段（时刻 < 0）先按顺序送完并等全部确认，再把数据时间 0 定为 t_start；
    fast 与 realtime 发送同一事件序列，区别只在是否等待真实时间。返回 t_start 与每个事件的 write 返回时刻（单调时钟）。
    v3.3 主机端小修：realtime 等待期间以 2 ms 粒度读串口，发送时刻仍取计划时刻，不提前、不推迟。"""
    sent = [None] * len(ev)
    if progress is not None:
        progress.update({"sent": sent, "t_start": None})  # 异常时取同一份 sent 列表；预装阶段 t_start 明确为 null

    def send(p):
        t, _, kind, a, n = ev[p]
        if progress is not None:
            progress.update({"index": p, "time": t, "kind": kind, "a": a, "n": n})  # 只用于异常上下文
        link.wait_room()
        if kind == "T":
            sent[p] = link.send(T_TRIAL, payloads[a])
        elif kind == "E":
            sent[p] = link.send(T_EEG, struct.pack("<IH", a, n) + eeg[a:a + n].tobytes())
        else:
            sent[p] = link.send(T_NIRS, struct.pack("<IH", a, n) + nirs[a:a + n].tobytes())
        link.poll(0)
        link.raise_errors()

    p = 0
    while p < len(ev) and ev[p][0] < 0:  # 预装：EEG 开始前的 fNIRS 历史样本（保留原编号与顺序）及其间的预告
        send(p); p += 1
    link.drain()  # 预装全部确认后才设计时原点
    t_start = clock()
    if progress is not None:
        progress["t_start"] = t_start  # 预装完成、设定原点后才发布
    for q in range(p, len(ev)):
        if mode == "realtime":  # 按真实采样速度：等到本事件的映射时刻
            lag = ev[q][0] - (clock() - t_start)
            if lag > 0:
                wait_until_with_poll(link, clock() + lag, clock, sleep, wait_poll_s, progress)  # 等待期间持续读回
        send(q)
    return t_start, sent


def onset_to_answer_ms(t_recv, t_start, onset_ms):
    """任务起点 → 收到答案（毫秒）：t_start 是数据时间 0 对应的单调时钟读数。"""
    return (t_recv - t_start) * 1000.0 - onset_ms


class Link:
    """数据流协议的电脑端：持续接收缓冲，按帧分发。"""

    def __init__(self, port, baud):
        import serial  # pyserial
        self.s = serial.Serial(port, baud, timeout=0)  # 非阻塞读
        self.buf, self.seq, self.inflight = b"", 0, 0  # 接收缓冲、序号、未确认帧数
        self.results, self.errors = [], []  # 收到的结果（含收到时刻）、错误

    def send(self, typ, payload=b""):
        self.seq = (self.seq + 1) & 0xFF
        body = struct.pack("<BBI", typ, self.seq, len(payload)) + payload  # 类型、序号、长度、负载
        frame = b"BC" + body + struct.pack("<H", BD.Link.crc(body))  # 帧头 + 帧体 + 校验
        for k in range(0, len(frame), 512):  # 分块发送（与 bci_deploy 相同）
            chunk = frame[k:k + 512]
            n = self.s.write(chunk)  # pyserial 返回实际写入字节数；假串口也可返回短写
            if n is not None and n != len(chunk):
                self.last_write = {"type": typ, "seq": self.seq, "want": len(chunk), "got": int(n)}
                raise IOError(f"串口短写：帧类型 {typ:#x} 序号 {self.seq} 期望 {len(chunk)} 字节，实际 {n} 字节")
            if len(frame) > 4096:
                time.sleep(0.003)
        if typ in (T_SESSION, T_TRIAL, T_EEG, T_NIRS):
            self.inflight += 1  # 等待确认（本工具不重发：数据流帧丢失直接判失败，避免重复喂样本）
        return time.perf_counter()  # write 返回时刻（单调时钟；不等于数据已全部经过线缆）

    def snapshot(self):
        """通信异常时的只读上下文：错误、未确认帧、接收缓冲首尾字节、最近一次短写。"""
        return {"errors": list(self.errors), "inflight": self.inflight, "seq": self.seq,
                "buf_len": len(self.buf), "buf_head_hex": self.buf[:64].hex(), "buf_tail_hex": self.buf[-64:].hex(),
                "last_write": getattr(self, "last_write", None), "last_bad_frame": getattr(self, "last_bad_frame", None)}

    def poll(self, timeout=0.0):
        """读入并解析已到达的帧；timeout 秒内至少等到一帧（0 表示不等）。"""
        t0 = time.time()
        while True:
            self.buf += self.s.read(65536)
            got = False
            while True:
                i = self.buf.find(b"BC")  # 帧头
                if i < 0 or len(self.buf) < i + 8:
                    break
                typ, seq, n = struct.unpack("<BBI", self.buf[i + 2:i + 8])
                if n > 1 << 20:  # 不可能的长度：跳过这个假帧头
                    self.buf = self.buf[i + 2:]; continue
                if len(self.buf) < i + 10 + n:
                    break
                body = self.buf[i + 2:i + 8 + n]
                (crc,) = struct.unpack("<H", self.buf[i + 8 + n:i + 10 + n])
                self.buf = self.buf[i + 10 + n:]
                if crc != BD.Link.crc(body):
                    self.last_bad_frame = {"type": typ, "seq": seq, "len": n, "crc_rx": crc, "crc_calc": BD.Link.crc(body)}
                    self.errors.append("回复帧校验失败"); continue
                self.dispatch(typ, body[6:]); got = True
            if got or time.time() - t0 >= timeout:
                return
            time.sleep(0.001)

    def dispatch(self, typ, pay):
        if typ == R_RESULT:  # 结果（32 字节，见 core/bci_proto.c send_result）
            tid, mid, acc, st, val, pre, inf, fea, tail, nve, nvn = struct.unpack("<IHBbfIIIIHH", pay[:32])
            self.results.append(dict(trial=tid, model=mid, accepted=acc, status=st, value=float(val), prep_us=pre, infer_us=inf,
                                     feat_us=fea, tail_us=tail, n_valid_eeg=nve, n_valid_nirs=nvn, t_recv=time.perf_counter()))  # 单调时钟
        elif typ == R_ACK:  # 确认
            self.inflight -= 1
            t, st, ne, nn = struct.unpack("<BbII", pay[:10])
            if st != 0:
                self.errors.append(f"类型 {t:#x} 的帧被拒绝，状态 {st}（已收 EEG {ne}、fNIRS {nn}）")
        elif typ == R_ERROR:  # 错误
            self.inflight = max(0, self.inflight - 1)
            self.errors.append(f"开发板报错 {struct.unpack('<i', pay[:4])[0]}：{pay[4:].decode(errors='replace')}")
        elif typ == R_STATS:
            self.stats = dict(zip(["eeg_us", "nirs_us", "feat_us", "model_us"], struct.unpack("<QQQQ", pay[:32])))
            self.stats.update(zip(["eeg_samples", "nirs_samples", "trials", "results"], struct.unpack("<IIII", pay[32:48])))
            if len(pay) >= 60:  # v3：数据流当前占用、块数、峰值
                self.stats.update(zip(["live_bytes", "live_blocks", "peak_bytes"], struct.unpack("<III", pay[48:60])))
        elif typ == R_HELLO:
            self.hello = json.loads(pay.decode())

    def wait_room(self):
        """未确认的帧太多时等待，防止板上接收缓冲溢出。"""
        t0 = time.time()
        while self.inflight >= MAX_INFLIGHT:
            self.poll(0.05)
            self.raise_errors()
            if time.time() - t0 > 60:
                raise TimeoutError("开发板 60 秒没有确认数据帧")

    def drain(self, timeout=60.0):
        """等全部数据帧确认完；超时直接报错（不静默继续）。"""
        t0 = time.time()
        while self.inflight > 0:
            self.poll(0.05)
            self.raise_errors()
            if time.time() - t0 > timeout:
                raise TimeoutError(f"开发板 {timeout:.0f} 秒内没有确认全部数据帧（剩 {self.inflight} 帧）")

    def raise_errors(self):
        if self.errors:
            raise RuntimeError("；".join(self.errors))


def onset(t_ms, fs):
    return int(math.ceil(t_ms * fs / 1000.0 - 1e-9))  # 与板上、离线相同


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_raw_files(raw_root, s, params, record):
    """核对该被试原始文件与第一阶段正式运行记录的哈希一致（BOARD-CODE-01 R5）。"""
    d = params["data"]
    for mod, tpl in (("EEG", d["eeg_path_template"]), ("NIRS", d["nirs_path_template"])):
        for name in ("cnt.mat", "mrk.mat"):
            key = f"subject{s:02d}_{mod}_{name}"
            got = sha256(os.path.join(raw_root, tpl.format(subject=s), name))
            if record.get(key) != got:
                raise SystemExit(f"原始数据 {key} 的哈希与正式运行记录不一致，已停止")


def save_failure(rep_dir, stamp, board, mode, subject, session, exc, link, t_start, progress, ev, sent, frame_csv=None):
    """通信异常时保存已收到结果与失败上下文（只写一次，缓冲写，不参与判定；失败段仍判失败）。"""
    try:
        base = os.path.join(rep_dir, f"replay_{board}_{mode}_{stamp}_失败")
        ctx = {"board": board, "mode": mode, "subject": subject, "session": session,
               "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc(),
               "t_start": t_start, "progress": progress,
               "event": None, "sent_prefix": [],
               "link": link.snapshot() if hasattr(link, "snapshot") else None,
               "frame_log": frame_csv}
        if progress and progress.get("index") is not None and ev and 0 <= progress["index"] < len(ev):
            p = progress["index"]
            ctx["event"] = {"index": p, "time": ev[p][0], "kind": ev[p][2], "a": ev[p][3], "n": ev[p][4]}
            ctx["sent_prefix"] = [{"index": i, "write": sent[i]} for i in range(min(p + 1, len(sent))) if sent[i] is not None][-5:]
        with open(base + "_上下文.json", "w", encoding="utf-8") as f:
            json.dump(ctx, f, ensure_ascii=False, indent=1)
        lines = []
        for r in link.results:
            row = dict(r)  # 保留原始 t_recv（单调时钟读数）
            if t_start is not None:
                row["t_recv_s"] = r["t_recv"] - t_start  # 另给相对数据时间 0 的可用时间
            lines.append(json.dumps(row, ensure_ascii=False))
        with open(base + "_已收结果.jsonl", "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        print(f"通信异常：已保存 {len(lines)} 条已收结果与失败上下文：{base}_*", flush=True)
    except Exception as exc2:  # 保存证据本身失败不能掩盖原始异常
        print(f"通信异常证据保存失败：{type(exc2).__name__}: {exc2}", file=sys.stderr, flush=True)


def stream_with_evidence(link, need, ev, payloads, eeg, nirs, mode, rep_dir, stamp, board, subject, session, frame_csv=None, clock=time.perf_counter, sleep=time.sleep):
    """实际发送流程：发段头 → 按计划发送/等待期读回 → 排空；任一通信异常先留证再原样抛出。
    测试可注入假链路/时钟走到这里，验证失败上下文的保存路径就是生产路径。
    t_start/sent 由 stream_session 持续发布到 progress，异常时从同一上下文取，避免中途异常只剩 None/[]。"""
    progress = {}  # 发送事件、sent 列表与 t_start 的共享诊断上下文
    try:
        link.send(T_SESSION, bytes([need])); link.wait_room()  # 新的一段（带处理开关）
        t_start, sent = stream_session(link, ev, payloads, eeg, nirs, mode, clock=clock, sleep=sleep, progress=progress)  # 等待期间持续读回
        link.drain()
        return t_start, sent
    except BaseException as exc:  # 通信异常：保存已收结果/上下文，再按原规则以非零退出
        save_failure(rep_dir, stamp, board, mode, subject, session, exc, link,
                     progress.get("t_start"), progress, ev, progress.get("sent") or [], frame_csv)
        raise


def main():
    ap = argparse.ArgumentParser(description="第二步：原始数据流上板回放与核对")
    ap.add_argument("--board", required=True); ap.add_argument("--port", required=True)
    ap.add_argument("--gen", required=True, help="fold 模式导出目录（标准答案与板上模型号）")
    ap.add_argument("--subjects", default="", help="逗号分隔；默认取导出目录中有模型的全部被试")
    ap.add_argument("--routes", default="", help="只运行这些路线（逗号分隔），默认全部 6 条")
    ap.add_argument("--mode", choices=["fast", "realtime"], default="fast", help="fast：尽快发送；realtime：按真实采样速度")
    ap.add_argument("--sessions", default="", help="只回放这些原始段号（逗号分隔，取自 2、4、6），默认三段全回放")
    a = ap.parse_args()
    from mlpipe import params as P, data_io  # 原始数据读取
    prof = BD.board_profile(a.board)
    gen = os.path.abspath(a.gen)
    man = BD.load_json(os.path.join(gen, "manifest.json"))
    if man["mode"] != "fold":
        raise SystemExit("回放核对需要 fold 模式的导出目录（每个被试配留出该被试的模型）")
    routes = [r.strip() for r in a.routes.split(",") if r.strip()] or ALL_ROUTES
    bad = [r for r in routes if r not in ROUTE_NEED]
    if bad:
        raise SystemExit(f"未知路线：{bad}")
    need = 0
    for r in routes:
        need |= ROUTE_NEED[r]  # 本次需要的处理
    models = {m["name"]: m for m in man["models"]}  # 名称 → 清单项
    kinds = {n: m["kind"] for n, m in models.items()}
    folds = sorted({n.split("/")[0] for n in models})
    subjects = [int(x) for x in a.subjects.split(",") if x] or sorted({int(f.split("_s")[1]) for f in folds})
    for s in subjects:  # 请求的每个（被试, 路线, 场景）都必须有模型，不静默跳过
        for task in ("T1", "T2"):
            for r in routes:
                if f"{task}_s{s:02d}/{r}" not in models:
                    raise SystemExit(f"导出目录中没有 {task}_s{s:02d}/{r}；请导出全部所需的折，或缩小 --subjects / --routes")
    gold = {}  # 模型名 → {试次身份: 标准答案}
    for n, m in models.items():
        g = np.load(os.path.join(gen, "golden", m["golden"]))
        gold[n] = {tuple(int(v) for v in k): float(e) for k, e in zip(g["keys"], g["expected"])}
        if n.startswith("T2_") and any(k[1] != T2_TEST_SESSION for k in gold[n]):
            raise SystemExit(f"{n} 的标准答案不全在冻结测试段 {T2_TEST_SESSION}，已停止")
    cfgl = load_local_config(); params = P.load_params(); chmap = data_io.load_channel_map()
    raw_root = cfgl["data_root"] or params["data"]["raw_root"]
    raw_record = BD.load_json(os.path.join(cfgl["ml_run"], "data_files_sha256.json"))  # 第一阶段正式运行时的原始数据哈希
    link = Link(a.port, prof["serial_baud"])
    time.sleep(1.5); link.s.reset_input_buffer()
    link.send(0x01); link.poll(5.0)  # HELLO
    if not getattr(link, "hello", None) or not link.hello.get("stream"):
        raise SystemExit(f"开发板没有回复或数据流不可用：{getattr(link, 'hello', None)}")
    a.gen = gen
    BD.check_build(a, link.hello)  # 固件身份与当前源码、导出目录一致
    board_names = [m[0] for m in link.hello["models"]]  # 名单可能只列出一部分
    if link.hello.get("n_models") != len(man["models"]):
        raise SystemExit(f"板上模型数 {link.hello.get('n_models')} 与导出清单 {len(man['models'])} 不一致")
    for n, m in models.items():
        if m["index"] < len(board_names) and board_names[m["index"]] != n:
            raise SystemExit(f"板上模型与导出清单不一致：{board_names[m['index']]} ≠ {n}")
    print("开发板：" + json.dumps({k: v for k, v in link.hello.items() if k != "models"}, ensure_ascii=False), flush=True)
    rep_dir = os.path.join(DEPLOY, "reports"); os.makedirs(rep_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = os.path.join(rep_dir, f"replay_{a.board}_{a.mode}_{stamp}_逐试次.csv")
    print(f"开始回放：被试 {subjects}，路线 {routes}（处理开关 {need}），模式 {a.mode}。"
          f"事前容差：传统 {TOL_LIN}（相对），深度 {TOL_P}（概率）。", flush=True)
    expected, offline, received = [], {}, []  # 应运行的组合、离线答案、收到的结果
    e2e = {}  # (试次身份) → 发出最后所需帧的时刻（单调时钟）
    onset_ms, waits = {}, {"E": [], "N": []}  # 各试次任务起点；分模态块内等待（EEG 时间轴，秒）
    seg_info = []  # v3.2：每段的平移、残差、预装与发送迟到
    frame_csv = os.path.join(rep_dir, f"replay_{a.board}_{a.mode}_{stamp}_帧记录.csv") if a.mode == "realtime" else None
    if frame_csv:
        with open(frame_csv, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(["被试", "原始段号", "种类", "起点", "个数", "计划时刻_s", "write返回_s", "迟到_s"])
    name_of = {m["index"]: n for n, m in models.items()}
    t_all = time.time()
    for s in subjects:
        check_raw_files(raw_root, s, params, raw_record)  # 原始数据身份
        sessions = data_io.load_subject(raw_root, s, params)  # 冻结的目标段（原始段 2、4、6）
        t1 = [f"T1_s{s:02d}/{r}" for r in routes]  # 该被试的 T1 模型
        t2 = [f"T2_s{s:02d}/{r}" for r in routes]  # 该被试的 T2 模型
        if a.sessions:  # 只回放指定的原始段（例如时延测量只用含 T1 与 T2 的段 6）
            sessions = [x for x in sessions if x.original_session in {int(v) for v in a.sessions.split(",")}]
        for sess in sessions:
            data_io.validate_session(sess, params, chmap)  # 与离线相同的输入核对
            use = t1 + (t2 if sess.original_session == T2_TEST_SESSION else [])  # 本段每个试次要运行的模型
            mids = [models[n]["index"] for n in use]
            eeg = np.ascontiguousarray(sess.eeg, dtype="<f4"); nirs = np.ascontiguousarray(sess.nirs, dtype="<f4")  # 原始数据（单精度）
            delta, resid = session_delta(sess.eeg_onset_ms, sess.nirs_onset_ms)  # 本段平移（秒）与各试次残差
            pairs, payloads, keys = [], [], []
            for k in range(len(sess.eeg_onset_ms)):
                key = (s, sess.original_session, k + 1)
                for n in use:
                    expected.append((key, n))
                    if key in gold[n]:
                        offline[(key, n)] = gold[n][key]
                te, tn = float(sess.eeg_onset_ms[k]), float(sess.nirs_onset_ms[k])  # 各自原始时钟，原样发给板子
                tid = s * 10000 + sess.original_session * 100 + (k + 1)  # 试次编号
                onset_ms[key] = te  # 任务起点（EEG 时间轴，毫秒）
                pairs.append((te, tn)); keys.append(key)
                payloads.append(struct.pack("<Idd", tid, te, tn) + struct.pack("<H", len(mids)) + struct.pack(f"<{len(mids)}H", *mids))
            ev, info = build_schedule(len(eeg), len(nirs), pairs, need, delta)
            bad, most = check_schedule(ev, info, len(eeg), len(nirs))
            if bad:
                raise SystemExit(f"被试 {s} 第 {sess.original_session} 段发送计划自检不通过：" + "；".join(bad[:5]))
            t_start, sent = stream_with_evidence(link, need, ev, payloads, eeg, nirs, a.mode, rep_dir, stamp, a.board, s, sess.original_session, frame_csv)  # 实际发送流程；异常时先留证再抛出
            for k, w in enumerate(info):
                e2e[keys[k]] = sent[w["pos_done"]]  # 该试次最后所需的一帧的 write 返回时刻
                if "block_wait_e" in w:
                    waits["E"].append(w["block_wait_e"])
                if "block_wait_n" in w:
                    waits["N"].append(w["block_wait_n"])
            n_pre = sum(1 for e in ev if e[0] < 0)
            late = [sent[p] - t_start - ev[p][0] for p in range(n_pre, len(ev))]  # 实际 write 返回 − 计划时刻（秒）
            seg_info.append(dict(subject=s, session=sess.original_session, delta_s=delta, n_trials=len(pairs),
                                 resid_s=[float(x) for x in resid], resid_abs_max_s=float(np.max(np.abs(resid))),
                                 resid_slope_s_per_s=float(np.polyfit(np.asarray(pairs)[:, 0] / 1000.0, resid, 1)[0]) if len(pairs) > 1 else None,
                                 n_events=len(ev), n_preload=n_pre, max_pending_trials=most,
                                 late_s_median=float(np.median(late)) if late else None, late_s_max=float(np.max(late)) if late else None))
            if frame_csv:  # realtime：逐帧记录计划时刻、write 返回时刻与迟到量（预装帧的时刻相对 t_start 为负）
                with open(frame_csv, "a", encoding="utf-8-sig", newline="") as f:
                    wr = csv.writer(f)
                    for p, e in enumerate(ev):
                        wr.writerow([s, sess.original_session, e[2], e[3], e[4], f"{e[0]:.4f}", f"{sent[p] - t_start:.4f}",
                                     f"{sent[p] - t_start - e[0]:.4f}" if p >= n_pre else ""])
            for r in link.results:  # 本段收到的结果
                tid = r["trial"]
                key = (tid // 10000, (tid // 100) % 100, tid % 100)
                if key not in e2e:
                    raise RuntimeError(f"结果帧 trial={tid} 找不到对应的最后所需帧，拒绝计算时延")
                if r["t_recv"] < e2e[key]:
                    raise RuntimeError(f"结果帧 trial={tid} 的解析时刻早于最后所需帧 write 返回时刻，时延定义不成立")
                r["host_e2e_ms"] = (r["t_recv"] - e2e[key]) * 1000  # 起点=最后所需帧 write 返回；不做事后减 100 ms
                r["t_recv_s"] = r["t_recv"] - t_start  # 收到时刻（相对数据时间 0）
                r["onset_to_answer_ms"] = onset_to_answer_ms(r["t_recv"], t_start, onset_ms[key]) if a.mode == "realtime" and key in onset_ms else None  # 任务起点 → 答案
                received.append((key, name_of.get(r["model"], f"未知模型{r['model']}"), r))
            with open(os.path.join(rep_dir, f"replay_{a.board}_{a.mode}_{stamp}_原始结果.jsonl"), "a", encoding="utf-8") as fr:
                for r in link.results:  # 每段结束即保存原始结果，中途中断也不丢
                    fr.write(json.dumps({k: v for k, v in r.items() if k != "t_recv"}, ensure_ascii=False) + "\n")
            link.results = []
            print(f"  被试 {s} 第 {sess.original_session} 段完成（{len(eeg) / 200:.0f} 秒数据，平移 {delta:.3f} 秒，预装 {n_pre} 帧，"
                  f"用时 {time.perf_counter() - t_start:.0f} 秒，累计收到 {len(received)} 个结果，总用时 {(time.time() - t_all) / 60:.1f} 分钟）", flush=True)
    link.send(T_STATS); link.poll(5.0)
    rows, stats, ok_all = evaluate(expected, offline, kinds, received)  # 判定
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["模型", "被试", "原始段号", "段内序号", "判定", "板上接受", "离线接受", "板上输出", "离线标准答案", "误差",
                    "输入整理_ms", "推理_ms", "特征_ms", "数据齐全到结果就绪_ms", "电脑端端到端_ms", "有效电极", "有效fNIRS通道"])
        for r in rows:
            b = r.get("result") or {}
            w.writerow([r["model"], *r["key"], r["verdict"], b.get("accepted", ""), int(r.get("offline_accepted", False)),
                        f"{b['value']:.7g}" if b.get("accepted") else "", f"{r['offline']:.7g}" if r.get("offline") is not None else "",
                        f"{r['err']:.2e}" if "err" in r else "", *(f"{b[k] / 1000:.3f}" if k in b else "" for k in ("prep_us", "infer_us", "feat_us", "tail_us")),
                        f"{b['host_e2e_ms']:.1f}" if b.get("host_e2e_ms") is not None else "", b.get("n_valid_eeg", ""), b.get("n_valid_nirs", "")])
    out = []
    for n, st in stats.items():
        tm = [r["result"] for r in rows if r["model"] == n and r.get("result") and r["result"]["accepted"]]
        med = lambda k: float(np.median([x[k] for x in tm])) / 1000 if tm else None  # 中位数（毫秒）
        e2 = [x["host_e2e_ms"] for x in tm if x.get("host_e2e_ms") is not None]
        oa = [x["onset_to_answer_ms"] for x in tm if x.get("onset_to_answer_ms") is not None]
        out.append(dict(model=n, **st, prep_ms_median=med("prep_us"), infer_ms_median=med("infer_us"), feat_ms_median=med("feat_us"),
                        tail_ms_median=med("tail_us"), host_e2e_ms_median=float(np.median(e2)) if e2 and a.mode == "realtime" else None,
                        onset_to_answer_ms_median=float(np.median(oa)) if oa else None,
                        onset_to_answer_ms_p95=float(np.percentile(oa, 95)) if oa else None))
    path = os.path.join(rep_dir, f"replay_{a.board}_{a.mode}_{stamp}.json")
    json.dump(dict(board=a.board, board_info={k: v for k, v in link.hello.items() if k != "models"}, gen=gen, mode=a.mode, subjects=subjects,
                   routes=routes, need=need, tolerance=dict(LIN=TOL_LIN, NET=TOL_P), node_stats=getattr(link, "stats", None),
                   results=out, pass_=ok_all,
                   replay_version="v3.2", sessions=seg_info, frame_log=os.path.basename(frame_csv) if frame_csv else None,
                   block_wait_eeg_s=dict(min=min(waits["E"]), max=max(waits["E"])) if waits["E"] else None,
                   block_wait_nirs_s=dict(min=min(waits["N"]), max=max(waits["N"])) if waits["N"] else None,
                   note="时间轴（v3.2）：每段一个平移 delta = median(tn−te)，fNIRS 样本 i 映射到 EEG 时间 i/10−delta，"
                        "这是用事件标记估计的固定起点对齐，不是硬件时钟同步；te、tn 仍按各自原始时钟发给板子。"
                        "EEG 开始前的 fNIRS 历史样本先预装并等全部确认，再以 EEG 时间 0 设 t_start。fast 与 realtime 发送同一事件序列。"
                        "时延口径：onset_to_answer 为任务起点到电脑收到答案的单调时钟差（含 10 秒任务窗），只在 realtime 模式下报告；"
                        "每块在块内最后一个样本的映射时刻发送，块内等待分模态记录；"
                        "发送时刻取 write 返回时刻，不等于数据已全部经过线缆。板上计时不是完整任务时延。判别翻转可作部署准确率报告，但本轮不算一致验收通过。"),
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in out:
        print(f"[{'通过' if r['pass'] else '失败'}] {r['model']}：{r['n']} 个组合，核对数值 {r['checked']}，缺失 {r['missing']}，重复 {r['duplicate']}，"
              f"多出 {r['extra']}，状态错 {r['status_error']}，接受不一致 {r['accept_mismatch']}，非有限 {r['nonfinite']}，超容差 {r['over_tol']}，"
              f"判别翻转 {r['flip']}，最大误差 {r['max_err']:.2e}，推理中位数 {r['infer_ms_median']} ms")
    print(("全部通过" if ok_all else "存在失败项") + f"。逐试次：{out_csv}；汇总：{path}")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
