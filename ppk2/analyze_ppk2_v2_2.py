"""PPK2 收尾实验离线分析 v2，原始文件只读。

v2 由 Claude（员工 6 号主管）在 GPT v1（SHA 4a20218a…f877）基础上修订，待独立审核。
修订要点见同目录《修订说明_v2.md》。
"""
import argparse  # 命令行入口
import hashlib  # 输入证据摘要
import json  # 元数据与结构化结果
import re  # 串口协议行
from pathlib import Path  # 输入输出路径
from statistics import mean, median  # 方案指定汇总
from zipfile import ZipFile  # PPK2 容器

import numpy as np  # 流式数字边沿与积分

VERSION = "v2.2-c-prefix-20261119"
C_ATTEMPT4_PPK_SHA = "70a3c15b95430e16249c2670f4c05fecfe5a759f0d6031cb53e7619bf9f4409b"
C_ATTEMPT4_TTL_SHA = "99bc1364386f8fc3c1241b08c8278ab49778feb48999479290300d69ed268b6e"
DT = np.dtype([("current", "<f4"), ("digital", ">u2")])  # PPK2 v2 原始编码：小端电流 µA、大端数字位
FS, CLOCK = 100_000, 240_000_000  # 本轮采集与 CPU 口径
DEFAULT_SUPPLY_V = 5.0  # PPK2 Source meter 5000 mV
STEADY_HEAD_S, STEADY_TAIL_S = 0.5, 1.0  # C 稳态功率：去掉长窗首 0.5 s、尾 1.0 s
D0_LOW, D0_HIGH = 1, 2  # 每通道 2 位：1=低、2=高（旧 pilot 录制实测只出现 1/2）
VOLT_KEYS = ("vdd", "voltage", "sourcevoltage", "supplyvoltage", "sourcemv", "vddmv")
NINE_ROUTES = ("A-E1-LDA", "R1-A", "B-N1-LDA", "R2-B", "C-E1-N3-DEC-LDA", "R1-C-DEC",
               "S3-A", "S3-B", "S3-C-DEC")
# 能耗账本第 4 行表头（0 起列号）。项目版写“总能量”，微信副本写“毛能量”，数值逐项相同（小助理 11-19 核对）。
HEADER_PREFIXES = {
    4: ("全试次时延",),
    5: ("全试次总能量", "全试次毛能量"),
    6: ("总能量积分窗时长", "毛能量积分窗时长"),
    7: ("空闲基线功率",),
    10: ("脑电预处理累计耗时",),
    12: ("近红外预处理累计耗时",),
    14: ("特征／输入准备累计耗时",),
    16: ("推理节点累计耗时",),
}
KERNELS = {"IDXPLUS": "K-IDX+", "DENSE": "K-DENSE", "ANN": "K-ANN", "NOP": "K-NOP", "IDLE": "IDLE"}

LABELS = {
    "gross_J_per_repeat": "段毛能量 ÷ repeats（含整板基线）",
    "idle_subtracted_J_per_repeat": "（段能量 − 同组同段号 IDLE 功率 × 段时长）÷ repeats",
    "method_A_J": "算法甲：差分能量（含整板基线）= 本内核每重复毛能量 − 同组同段号 K-NOP 每重复毛能量；"
                  "不是内核净能耗，K-NOP 不能扣掉整板基线",
    "method_B_J": "算法乙：换算估计 = 段平均功率 × avg_cycles ÷ 240MHz；不是独立的单次仪器实测",
    "kernel_time_s": "total_cycles ÷ 240MHz，只覆盖 run_once 计时区间",
    "duty": "kernel_time_s ÷ 高窗时长",
    "power_within_5pct_vs_comparator": "描述性：功率中位数之比在 ±5% 内；不能写成“能耗差完全由时间造成”",
    "cross_size": "true 表示比较对象尺寸不同（32×32 K-IDX+ 对 64×17 K-ANN）",
    "steady_power_W": "C：长窗去掉首 0.5 s、尾 1.0 s 后的平均功率；S5 整窗含唤醒后启动时间",
    "saving_fraction_vs_old_idle": "C：相对九路线旧空闲基线（E_work + T_wait × old_idle_W）的节省比例",
    "s3_burst_count": "C：S3 长窗内电流峰个数，仅作唤醒次数旁证",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def evidence(path):
    with path.open("rb") as stream:  # 分块计算原件摘要
        return {"path": str(path.resolve()), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def supply_voltage(meta, assumed):
    """metadata 有电压字段就校验；没有就如实记录为指定值。"""
    found = {}

    def walk(node, prefix=""):
        if isinstance(node, dict):
            for key, value in node.items():
                name = re.sub(r"[^a-z]", "", str(key).lower())
                if any(word in name for word in VOLT_KEYS) and isinstance(value, (int, float)):
                    found[f"{prefix}/{key}"] = float(value)
                walk(value, f"{prefix}/{key}")

    walk(meta)
    if not found:
        return dict(value_V=assumed, source="assumed", note="PPK2 metadata 无电压字段；按指定电源电压计算")
    for key, value in found.items():
        volts = value / 1000 if value > 100 else value  # mV 或 V
        require(abs(volts - assumed) <= 0.01 * assumed, f"metadata 电压 {key}={value} 与指定 {assumed} V 不符")
    return dict(value_V=assumed, source="metadata_checked", fields=found)


def ppk_windows(path, supply_v=DEFAULT_SUPPLY_V, *, attempt4_boundary=False):
    """跨块保留 GPIO 电平和电流积分，返回完整高电平半开窗、样本数与电压记录。"""
    windows, start, offset, charge = [], None, 0, 0.0
    with ZipFile(path) as z:  # 只读录制
        meta = json.loads(z.read("metadata.json"))
        require(meta["formatVersion"] == 2 and meta["metadata"]["samplesPerSecond"] == FS,
                f"要求 PPK2 v2 / {FS} S/s")
        supply = supply_voltage(meta, supply_v)
        volts = supply["value_V"]
        with z.open("session.raw") as stream:
            previous = False
            while raw := stream.read(6_000_000):
                x = np.frombuffer(raw, dtype=DT)
                require(np.isfinite(x["current"]).all(), "电流含非有限值")
                states = x["digital"] & 3  # D0 通道
                require(np.isin(states, (D0_LOW, D0_HIGH)).all(), "D0 编码出现 1/2 以外的值")
                high = states == D0_HIGH
                edges = np.flatnonzero(high != np.r_[previous, high[:-1]])
                prefix = np.r_[0., np.cumsum(x["current"], dtype=np.float64)]
                for i in edges:
                    at, q = offset + int(i), charge + float(prefix[i])
                    if high[i]:
                        start = (at, q)
                    elif start is not None:
                        lo, q0 = start
                        sec = (at - lo) / FS
                        energy = (q - q0) * volts * 1e-6 / FS
                        windows.append(dict(start_sample=lo, end_sample=at, duration_s=sec,
                                            segment_J=energy, power_W=energy / sec))
                        start = None
                previous = bool(high[-1])
                offset += len(x)
                charge += float(prefix[-1])
    if attempt4_boundary:
        # 只接受第 4 次原件的已查明边界；尾段不积分为状态。
        require(offset == 38510592 and start is not None and start[0] == 31553644,
                "C 第四次尾段边界不符")
    else:
        require(offset and start is None and (not windows or windows[0]["start_sample"] > 0),
                "录制为空或首尾 GPIO 高窗被截断")
    return windows, offset, supply


def interval_sums(path, intervals, keep=()):
    """第二遍流式读取：返回各半开区间的电流和（µA·样本），并保留 keep 中区间的原始样本。"""
    sums = [0.0] * len(intervals)
    kept = {i: [] for i in keep}
    offset = 0
    with ZipFile(path) as z, z.open("session.raw") as stream:
        while raw := stream.read(6_000_000):
            cur = np.frombuffer(raw, dtype=DT)["current"]
            end = offset + len(cur)
            for i, (a, b) in enumerate(intervals):
                lo, hi = max(a, offset), min(b, end)
                if lo < hi:
                    part = cur[lo - offset:hi - offset]
                    sums[i] += float(np.sum(part, dtype=np.float64))
                    if i in kept:
                        kept[i].append(part.astype(np.float64))
            offset = end
    return sums, {i: (np.concatenate(v) if v else np.array([])) for i, v in kept.items()}


def serial_blocks(path):
    """命令回显、SEG 和 DONE 按原始顺序逐条绑定。"""
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    dims = [line.split(",")[1:] for line in lines if line.startswith("DIM,")]
    require(len(dims) == 1 and dims[0] in [["128","128"],["32","32"],["64","17"]], "DIM 缺失或重复")
    dim = "x".join(dims[0])
    tests = [line for line in lines if line.startswith("SELFTEST,")]
    require(len(tests) == 1 and ",PASS,1," in tests[0] and "READY" in lines, "固件自检或 READY 缺失")
    blocks, block = [], None
    for line in lines:
        if any(s in line for s in ("ALLOC_FAIL", "ALLOC_WRONG_REGION", "SKIP_PSRAM_NOT_FOUND")):
            raise ValueError(f"固件失败: {line}")
        if match := re.fullmatch(r"\[([\d:.]+)\] >> RUN,(\w+),(\d+),(\d+),(SRAM|PSRAM),(\d+)", line):
            require(block is None, "上一命令未 DONE")
            stamp, short, t, rate, storage, events = match.groups()
            block = dict(host_time=stamp, kernel=KERNELS[short], T=int(t), rate_permille=int(rate),
                         storage=storage, events=int(events), segments=[], echoed=False)
        elif line.startswith("CMD,"):
            require(block is not None and not block["echoed"], "CMD 缺少对应命令")
            parts = line.split(",")
            require(parts[2:] == [str(block[k]) for k in ("kernel","T","rate_permille","storage","events")],
                    "CMD 与发送条件不一致")
            block["echoed"] = True
        elif line.startswith("SEG,"):
            require(block is not None and block["echoed"], "SEG 缺少 CMD")
            parts = line.split(",")
            require(int(parts[1]) == len(block["segments"]) + 1 and parts[2] == block["kernel"],
                    "SEG 顺序或内核不符")
            fields = dict(item.split("=",1) for item in parts[3:])
            n, total, avg = int(fields["repeats"]), int(fields["total_cycles"]), float(fields["avg_cycles"])
            require(n > 0 and total >= 0 and abs(total / n - avg) <= max(.001, abs(avg)*1.2e-7)
                    and (avg > 0 or block["kernel"] == "IDLE"), "SEG repeats 或周期字段不一致")
            block["segments"].append(dict(segment=int(parts[1]), repeats=n, total_cycles=total, avg_cycles=avg))
        elif line == "DONE":
            require(block is not None and len(block["segments"]) == 7, "每个命令必须恰有 7 段")
            blocks.append(block)
            block = None
    require(block is None and blocks, "串口日志为空或命令未结束")
    return dim, blocks


def stats(values):
    if not values:
        return None
    return dict(median=median(values), minimum=min(values), maximum=max(values),
                n=len(values), negative_count=sum(v < 0 for v in values))


def analysis_a(pairs, supply_v=DEFAULT_SUPPLY_V):
    output, constructs = [], {}
    for ppk, serial in pairs:
        dim, blocks = serial_blocks(serial)
        require(dim not in constructs, "每个维度只允许一组原件")
        windows, _, supply = ppk_windows(ppk, supply_v)
        require(len(windows) == 7 * len(blocks), f"{dim} D0 高窗数和 SEG 数不一致")
        groups, current = [], {}
        for j, block in enumerate(blocks):
            kernel = block["kernel"]
            require(kernel not in current, f"{dim} 同组内核重复")
            rows = []
            for segment, win in zip(block["segments"], windows[7*j:7*j+7]):
                duration = win["duration_s"]
                require(2 - 1/FS <= duration <= 3 and segment["total_cycles"]/CLOCK <= duration+1/FS,
                        f"{dim} 第 {j+1} 条命令高窗时长和/或周期异常")
                row = {**segment, **win, "gross_J_per_repeat":win["segment_J"]/segment["repeats"]}
                row["kernel_time_s"] = segment["total_cycles"] / CLOCK
                row["duty"] = row["kernel_time_s"] / duration
                row["method_B_J"] = win["power_W"] * segment["avg_cycles"] / CLOCK
                rows.append(row)
            current[kernel] = {**block, "segments":rows}
            if kernel == "IDLE":
                conditions = [b for k,b in current.items() if k != "IDLE"]
                require(conditions, "IDLE 没有对应的条件组")
                keys = {(b["T"], b["rate_permille"], b["storage"], b["events"]) for b in conditions}
                require(len(keys)==1, "组内条件不一致")
                groups.append(current)
                current = {}
        require(not current, "末组缺 IDLE")
        seen = []
        for group in groups:
            required = {"128x128":{"K-IDX+","K-DENSE","K-ANN","IDLE"},
                        "32x32":{"K-IDX+","K-DENSE","K-NOP","IDLE"},
                        "64x17":{"K-ANN","K-NOP","IDLE"}}[dim]
            require(required <= set(group) <= required | {"K-NOP"}, f"{dim} 组内核集合不符")
            b = next(v for k,v in group.items() if k!="IDLE")
            seen.append(tuple(b[k] for k in ("T","rate_permille","storage","events")))
        expected = {"128x128":[(t,r,m,0) for t,r,m in [(1,700,"SRAM"),(1,1000,"SRAM"),
                               (2,200,"SRAM"),(2,700,"SRAM"),(4,100,"SRAM"),(4,400,"SRAM"),
                               (1,700,"PSRAM"),(1,1000,"PSRAM")]],
                    "32x32":[(2,59,"SRAM",4),(2,172,"SRAM",11)],
                    "64x17":[(1,0,"SRAM",0)]}[dim]
        require(seen == expected, f"{dim} 冻结条件或次序不符")
        constructs[dim] = groups
        output.append(dict(dim=dim, ppk=evidence(ppk), serial=evidence(serial), supply=supply,
                           nop_groups=sum("K-NOP" in g for g in groups), groups=groups))
    for dim, groups in constructs.items():
        for group in groups:
            nop = group.get("K-NOP")
            for k, block in group.items():
                for row in block["segments"]:
                    i = row["segment"] - 1  # 每组同段序号配对
                    idle = group["IDLE"]["segments"][i]
                    row["idle_subtracted_J_per_repeat"] = (row["segment_J"] - idle["power_W"] *
                                                          row["duration_s"]) / row["repeats"]
                    row["method_A_J"] = (row["gross_J_per_repeat"] -
                                         nop["segments"][i]["gross_J_per_repeat"]) if nop and k not in ("IDLE","K-NOP") else None
                block["method_A_status"] = ("baseline_control" if k in ("IDLE","K-NOP") else
                                            "available" if nop else "missing_same_group_K_NOP")
                fields = ("gross_J_per_repeat","idle_subtracted_J_per_repeat","method_A_J","method_B_J",
                          "power_W","avg_cycles","kernel_time_s","duty")
                block["summary"] = {f:stats([s[f] for s in block["segments"] if s[f] is not None]) for f in fields}
    for dim, groups in constructs.items():
        for group in groups:
            idx = group.get("K-IDX+")
            if idx:
                for name, comparator in (("dense",group.get("K-DENSE")),
                                         ("ann_once",group.get("K-ANN") or
                                          (constructs.get("64x17",[{}])[0].get("K-ANN") if dim=="32x32" else None))):
                    if not comparator:
                        continue
                    ratios = {}
                    for f in ("gross_J_per_repeat","method_A_J","method_B_J","power_W"):
                        a,b = (x["summary"][f] for x in (idx,comparator))
                        ratios[f] = a["median"]/b["median"] if a and b and b["median"]>0 else None
                    ratios["power_within_5pct_vs_comparator"] = abs(ratios["power_W"]-1)<=.05 if ratios["power_W"] is not None else None
                    ratios["cross_size"] = dim == "32x32" and name == "ann_once"
                    idx[f"vs_{name}"] = ratios
            compare = [b["summary"]["power_W"]["median"] for k,b in group.items()
                       if k in ("K-IDX+","K-DENSE","K-ANN")]
            group["comparison_power_max_relative_gap"] = max(compare)/min(compare)-1 if min(compare)>0 else None
    return dict(experiment="A", version=VERSION, fs_Hz=FS, cpu_Hz=CLOCK, labels=LABELS,
                comparison="ratio of medians; relative power denominator is comparator",
                nop="paired SEG ordinal in the same condition and capture; missing remains null",
                status="pending_review", recordings=output)


def c_states(windows):
    """每组先读 1–5 个短标记，再读取同组的长高电平。"""
    states, pending = [], []
    for w in windows:
        length = w["duration_s"]
        if .002 <= length <= .010:  # 5 ms 标记的识别容差，并非功耗判据
            pending.append(w)
            continue
        state = len(states) % 5 + 1
        require(19 <= length <= 22 and len(pending) == state and len(states) < 15,
                "C 的标记计数、长窗或顺序不符")
        pattern = pending + [w]
        require(all(.002 <= (b["start_sample"]-a["end_sample"])/FS <= .020
                    for a,b in zip(pattern,pattern[1:])), "C 组内短脉冲间距不符")
        states.append(dict(round=len(states)//5+1, state=f"S{state}",
                           marker_pulses=state, **w))
        pending = []
    require(len(states)==15 and not pending, "C 须为完整 3 轮 × 5 状态")
    return states


def count_bursts(x, min_gap_s=0.020):
    """S3 旁证：按 10% 与 99.9% 分位的中点作阈值，计数间隔 ≥20 ms 的上穿。"""
    if len(x) < 2:
        return dict(count=0, threshold_uA=None, note="样本不足")
    lo, hi = float(np.percentile(x, 10)), float(np.percentile(x, 99.9))
    if hi <= 1.5 * max(lo, 1e-9):
        return dict(count=0, threshold_uA=None, note="未见明显电流峰")
    threshold = (lo + hi) / 2
    above = x > threshold
    rises = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    count, last, gap = 0, None, round(min_gap_s * FS)
    for r in rises:
        if last is None or r - last >= gap:
            count += 1
        last = r
    return dict(count=count, threshold_uA=threshold, p10_uA=lo, p999_uA=hi)


def workbook_rows(path):
    """只读权威工作簿的缓存值，保留任务时延与积分窗两个边界。"""
    from openpyxl import load_workbook  # C 才需要 Excel 读取依赖

    with path.open("rb") as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            rows = list(book["能耗账本"].values)
        finally:
            book.close()
    headers = rows[3]
    for index, words in HEADER_PREFIXES.items():
        require(str(headers[index]).startswith(words),
                f"工作簿列布局不符：第 {index+1} 列应以 {'/'.join(words)} 开头，实际为 {headers[index]!r}")
    output = []
    for idx, row in enumerate(rows[4:],5):
        if row[0] not in ("T1","T2"):
            continue
        task, _, _, route, latency, full_e, window, idle = row[:8]
        timing = [row[j] for j in (10,12,14,16)]
        energy = [row[j] for j in (11,13,15,17)]
        require(all(isinstance(v,(int,float)) and np.isfinite(v)
                    for v in [latency,full_e,window,idle,*timing,*energy]), f"账本第 {idx} 行缺数值")
        work_s = sum(timing)/1000
        require(min(timing)>=0 and 0<=work_s<=min(latency,window) and idle>0, "账本工作时间或功率异常")
        output.append(dict(scenario=task,route=route,source_row=idx,task_latency_s=latency,
                           energy_window_s=window,recorded_total_J=full_e,old_idle_W=idle,
                           node_times_ms=timing,node_net_mJ=energy,work_s=work_s,
                           E_work_J=sum(energy)/1000+idle*work_s))
    by_task = [[x["route"] for x in output if x["scenario"]==t] for t in ("T1","T2")]
    require(len(output)==18 and all(sorted(r)==sorted(NINE_ROUTES) for r in by_task),
            "要求固定九条路线 × 两场景，各恰好一行")
    return output


def c_estimates(rows, powers, steady_powers):
    """两套时间边界与两种基准并列；G 列（积分窗）为主口径，E 列为敏感性分析。"""
    states = ("S1","S2","S3","S4")
    out = []
    for row in rows:
        for basis in ("energy_window_s","task_latency_s"):
            wait = row[basis] - row["work_s"]
            old = row["E_work_J"] + wait*row["old_idle_W"]
            e = {k:row["E_work_J"] + wait*powers[k] for k in states}
            es = {k:row["E_work_J"] + wait*steady_powers[k] for k in states}
            require(e["S1"]>0 and es["S1"]>0 and old>0, "节省比例分母不为正")
            out.append({**row, "time_basis":basis,
                        "basis_role":"primary" if basis=="energy_window_s" else "sensitivity",
                        "T_wait_s":wait,
                        "E_trial_J":e, "E_trial_steady_J":es, "E_trial_old_idle_baseline_J":old,
                        "saving_fraction_vs_S1":{k:1-v/e["S1"] for k,v in e.items()},
                        "saving_fraction_vs_old_idle":{k:1-v/old for k,v in e.items()},
                        "saving_fraction_steady_vs_S1":{k:1-v/es["S1"] for k,v in es.items()},
                        "saving_fraction_steady_vs_old_idle":{k:1-v/old for k,v in es.items()},
                        "recorded_minus_rebuilt_old_baseline_J":row["recorded_total_J"]-old})
    return out


def analysis_c(ppk, workbook, serial=None, supply_v=DEFAULT_SUPPLY_V, *, exclude_attempt4_boundary=False):
    ppk_source = evidence(ppk)
    ttl_source = evidence(serial) if serial else None
    if exclude_attempt4_boundary:
        require(ppk_source["sha256"] == C_ATTEMPT4_PPK_SHA and
                ttl_source and ttl_source["sha256"] == C_ATTEMPT4_TTL_SHA,
                "边界豁免仅适用于经登记的 C 第四次原始录制及同轮 TTL")
    windows, samples, supply = ppk_windows(ppk, supply_v, attempt4_boundary=exclude_attempt4_boundary)
    dropped = trailing = None
    if exclude_attempt4_boundary:
        # 只排除该次已登记的起始高窗；其余窗口保留原始样本坐标。
        require(len(windows) == 61 and windows[0]["start_sample"] == 0 and
                windows[0]["end_sample"] == 870207 and windows[1]["start_sample"] == 870236 and
                windows[-1]["end_sample"] == 30985750,
                "C 第四次起始高窗或与首标记的分隔不符")
        prefix = windows[0]
        dropped = {key: prefix[key] for key in ("start_sample", "end_sample", "duration_s")}
        dropped["gap_to_first_marker_samples"] = windows[1]["start_sample"] - prefix["end_sample"]
        dropped["reason"] = "C attempt 4: pre-power floating D0 per acquisition receipt"
        trailing = dict(start_sample=31553644, end_sample=samples,
                        duration_s=(samples-31553644)/FS,
                        gap_after_last_state_samples=31553644-windows[-1]["end_sample"],
                        reason="Unclosed high after final complete S5; electrical cause unverified")
        windows = windows[1:]
    states = c_states(windows)
    if serial:
        lines = serial.read_text(encoding="utf-8-sig").splitlines()
        ttl = [tuple(map(int,m.groups())) for line in lines if (m:=re.fullmatch(
            r"STATE,(\d+),(\d+),(\d+),(\d+)",line.strip()))]
        require([(s,r) for s,r,_,_ in ttl] == [(int(w["state"][1:]),w["round"]) for w in states],
                "C TTL 状态/轮次日志不匹配")
        require("ALL_DONE" in [line.strip() for line in lines], "C TTL 缺 ALL_DONE")
        for row, (state, _, ms, wakes) in zip(states,ttl):
            row.update(ttl_duration_ms=ms, ttl_wakes=wakes, ttl_duration_basis="planned" if state==5 else "reported")
    head, tail = round(STEADY_HEAD_S*FS), round(STEADY_TAIL_S*FS)
    steady = [(w["start_sample"]+head, w["end_sample"]-tail) for w in states]
    require(all(b > a for a, b in steady), "长窗短于稳态截取长度")
    s3 = [i for i, w in enumerate(states) if w["state"] == "S3"]
    full = [(states[i]["start_sample"], states[i]["end_sample"]) for i in s3]
    sums, kept = interval_sums(ppk, steady + full, keep=range(len(steady), len(steady) + len(full)))
    volts = supply["value_V"]
    for w, (a, b), q in zip(states, steady, sums):
        w["steady_window"] = dict(start_sample=a, end_sample=b, duration_s=(b-a)/FS)
        w["steady_power_W"] = q * volts * 1e-6 / (b - a)
    for n, i in enumerate(s3):
        states[i]["s3_burst_count"] = count_bursts(kept[len(steady) + n])
    power = {}
    for k in range(1,6):
        name=f"S{k}"
        vals=[w["power_W"] for w in states if w["state"]==name]
        stv=[w["steady_power_W"] for w in states if w["state"]==name]
        power[name]=dict(mean_W=mean(vals),min_W=min(vals),max_W=max(vals),
                         steady_mean_W=mean(stv),steady_min_W=min(stv),steady_max_W=max(stv))
    return dict(experiment="C", version=VERSION, status="pending_review", supply=supply, fs_Hz=FS,
                labels=LABELS, steady_trim_s=dict(head=STEADY_HEAD_S, tail=STEADY_TAIL_S),
                ppk=ppk_source,workbook=evidence(workbook),serial=ttl_source,
                dropped_leading_window=dropped,
                excluded_trailing_high=trailing,
                windows=states, power=power,
                estimates=c_estimates(workbook_rows(workbook),
                                      {k:v["mean_W"] for k,v in power.items()},
                                      {k:v["steady_mean_W"] for k,v in power.items()}),
                scope="hypothetical; UART receive, wake correctness, and integration overhead unverified; "
                      "S3 is an upper bound of waiting-period saving; S5 reference only (power lower bound, "
                      "full window includes boot after wake)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    parse = sub.add_parser("inspect")
    parse.add_argument("--ppk",type=Path)
    parse.add_argument("--serial",type=Path,action="append",default=[])
    aa = sub.add_parser("a")
    aa.add_argument("--pair",nargs=2,type=Path,action="append",required=True,metavar=("PPK2","TTL_LOG"))
    cc = sub.add_parser("c")
    cc.add_argument("--ppk",type=Path,required=True)
    cc.add_argument("--workbook",type=Path,required=True)
    cc.add_argument("--serial",type=Path)
    cc.add_argument("--exclude-attempt4-boundary",action="store_true",
                    help="仅对已登记哈希的 C 第四次录制排除首尾异常高段")
    for p in (parse,aa,cc):
        p.add_argument("--output",type=Path,required=True)
        p.add_argument("--supply-v",type=float,default=DEFAULT_SUPPLY_V,help="PPK2 Source meter 电压（V），默认 5.0")
    args = parser.parse_args()
    if args.mode=="a":
        result=analysis_a(args.pair, args.supply_v)
    elif args.mode=="c":
        result=analysis_c(args.ppk,args.workbook,args.serial,args.supply_v,
                          exclude_attempt4_boundary=args.exclude_attempt4_boundary)
    else:
        require(args.ppk or args.serial, "inspect 需要原件")
        result=dict(status="parse_only_not_paired",version=VERSION,serial=[])
        for path in args.serial:
            dim, blocks=serial_blocks(path)
            result["serial"].append(dict(source=evidence(path),dim=dim,commands=len(blocks),
                                         segments=sum(len(b["segments"]) for b in blocks),
                                         kernels=sorted({b["kernel"] for b in blocks})))
        if args.ppk:
            windows,n,supply=ppk_windows(args.ppk,args.supply_v)
            result["ppk"]=dict(source=evidence(args.ppk),samples=n,d0_windows=len(windows),supply=supply,
                               first_window=windows[0] if windows else None)
    with args.output.open("x",encoding="utf-8") as stream:  # 排他新建分析结果
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,OSError,IndexError) as err:
        raise SystemExit(f"分析中止: {err}") from err
