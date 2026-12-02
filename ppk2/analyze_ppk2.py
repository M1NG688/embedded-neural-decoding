"""PPK2 收尾实验离线分析，原始文件只读。"""
import argparse  # 命令行入口
import hashlib  # 输入证据摘要
import json  # 元数据与结构化结果
import re  # 串口协议行
from pathlib import Path  # 输入输出路径
from statistics import mean, median  # 方案指定汇总
from zipfile import ZipFile  # PPK2 容器

import numpy as np  # 流式数字边沿与积分

DT = np.dtype([("current", "<f4"), ("digital", ">u2")])  # PPK2 v2 原始编码
VOLTAGE, FS, CLOCK = 5.0, 100_000, 240_000_000  # 本轮采集与 CPU 口径
KERNELS = {"IDXPLUS": "K-IDX+", "DENSE": "K-DENSE", "ANN": "K-ANN", "NOP": "K-NOP", "IDLE": "IDLE"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def evidence(path):
    with path.open("rb") as stream:  # 分块计算原件摘要
        return {"path": str(path.resolve()), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def ppk_windows(path):
    """跨块保留 GPIO 电平和电流积分，返回完整高电平半开窗。"""
    windows, start, offset, charge = [], None, 0, 0.0
    with ZipFile(path) as z:  # 只读录制
        meta = json.loads(z.read("metadata.json"))
        require(meta["formatVersion"] == 2 and meta["metadata"]["samplesPerSecond"] == FS,
                "要求 PPK2 v2 / 100 kS/s")
        with z.open("session.raw") as stream:
            previous = False
            while raw := stream.read(6_000_000):
                x = np.frombuffer(raw, dtype=DT)
                require(np.isfinite(x["current"]).all(), "电流含非有限值")
                states = x["digital"] & 3  # GPIO4 接 D0，低/高编码由旧 pilot 校验
                high = states == 2
                edges = np.flatnonzero(high != np.r_[previous, high[:-1]])
                prefix = np.r_[0., np.cumsum(x["current"], dtype=np.float64)]
                for i in edges:
                    at, q = offset + int(i), charge + float(prefix[i])
                    if high[i]:
                        start = (at, q)
                    elif start is not None:
                        lo, q0 = start
                        sec = (at - lo) / FS
                        energy = (q - q0) * VOLTAGE * 1e-6 / FS
                        windows.append(dict(start_sample=lo, end_sample=at, duration_s=sec,
                                            segment_J=energy, power_W=energy / sec))
                        start = None
                previous = bool(high[-1])
                offset += len(x)
                charge += float(prefix[-1])
    require(offset and start is None and (not windows or windows[0]["start_sample"] > 0),
            "录制为空或首尾 GPIO 高窗被截断")
    return windows, offset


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
    return dict(median=median(values), minimum=min(values), maximum=max(values)) if values else None


def analysis_a(pairs):
    output, constructs = [], {}
    for ppk, serial in pairs:
        dim, blocks = serial_blocks(serial)
        require(dim not in constructs, "每个维度只允许一组原件")
        windows, _ = ppk_windows(ppk)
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
        output.append(dict(dim=dim, ppk=evidence(ppk), serial=evidence(serial), groups=groups))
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
                          "power_W","avg_cycles")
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
                    idx[f"vs_{name}"] = ratios
            compare = [b["summary"]["power_W"]["median"] for k,b in group.items()
                       if k in ("K-IDX+","K-DENSE","K-ANN")]
            group["comparison_power_max_relative_gap"] = max(compare)/min(compare)-1 if min(compare)>0 else None
    return dict(experiment="A", voltage_V=VOLTAGE, fs_Hz=FS, cpu_Hz=CLOCK,
                comparison="ratio of medians; relative power denominator is comparator",
                nop="paired SEG ordinal in the same condition and capture; missing remains null",
                status="pending_Claude_review", recordings=output)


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
    for index, word in {4:"全试次时延",5:"全试次总能量",6:"总能量积分窗时长",
                        7:"空闲基线功率",10:"脑电预处理累计耗时",12:"近红外预处理累计耗时",
                        14:"特征／输入准备累计耗时",16:"推理节点累计耗时"}.items():
        require(headers[index].startswith(word), "工作簿列布局不符")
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
    by_task = [{x["route"] for x in output if x["scenario"]==t} for t in ("T1","T2")]
    require(len(output)==18 and len(by_task[0])==9 and by_task[0]==by_task[1], "要求同一九路线 × 两场景")
    return output


def c_estimates(rows, powers):
    """两套时间边界均标明，供 Claude 复核选用。"""
    out = []
    for row in rows:
        for basis in ("task_latency_s","energy_window_s"):
            wait = row[basis] - row["work_s"]
            e = {k:row["E_work_J"] + wait*powers[k] for k in ("S1","S2","S3","S4")}
            require(e["S1"]>0, "S1 分母不为正")
            out.append({**row, "time_basis":basis,"T_wait_s":wait,"E_trial_J":e,
                        "saving_fraction_vs_S1":{k:1-v/e["S1"] for k,v in e.items()},
                        "recorded_minus_rebuilt_old_baseline_J":row["recorded_total_J"]-
                         (row["E_work_J"]+wait*row["old_idle_W"])})
    return out


def analysis_c(ppk, workbook, serial=None):
    states = c_states(ppk_windows(ppk)[0])
    if serial:
        lines = serial.read_text(encoding="utf-8-sig").splitlines()
        ttl = [tuple(map(int,m.groups())) for line in lines if (m:=re.fullmatch(
            r"STATE,(\d+),(\d+),(\d+),(\d+)",line.strip()))]
        require([(s,r) for s,r,_,_ in ttl] == [(int(w["state"][1:]),w["round"]) for w in states],
                "C TTL 状态/轮次日志不匹配")
        require("ALL_DONE" in [line.strip() for line in lines], "C TTL 缺 ALL_DONE")
        for row, (state, _, ms, wakes) in zip(states,ttl):
            row.update(ttl_duration_ms=ms, ttl_wakes=wakes, ttl_duration_basis="planned" if state==5 else "reported")
    power = {}
    for k in range(1,6):
        name=f"S{k}"
        vals=[w["power_W"] for w in states if w["state"]==name]
        power[name]=dict(mean_W=mean(vals),min_W=min(vals),max_W=max(vals))
    return dict(experiment="C", status="pending_Claude_review", voltage_V=VOLTAGE, fs_Hz=FS,
                ppk=evidence(ppk),workbook=evidence(workbook),serial=evidence(serial) if serial else None,
                windows=states, power=power, estimates=c_estimates(workbook_rows(workbook),
                    {k:v["mean_W"] for k,v in power.items()}),
                scope="hypothetical; UART receive, wake correctness, and integration overhead unverified; S5 reference only")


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
    for p in (parse,aa,cc):
        p.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.mode=="a":
        result=analysis_a(args.pair)
    elif args.mode=="c":
        result=analysis_c(args.ppk,args.workbook,args.serial)
    else:
        require(args.ppk or args.serial, "inspect 需要原件")
        result=dict(status="parse_only_not_paired",serial=[])
        for path in args.serial:
            dim, blocks=serial_blocks(path)
            result["serial"].append(dict(source=evidence(path),dim=dim,commands=len(blocks),
                                         segments=sum(len(b["segments"]) for b in blocks),
                                         kernels=sorted({b["kernel"] for b in blocks})))
        if args.ppk:
            windows,n=ppk_windows(args.ppk)
            result["ppk"]=dict(source=evidence(args.ppk),samples=n,d0_windows=len(windows),
                               first_window=windows[0] if windows else None)
    with args.output.open("x",encoding="utf-8") as stream:  # 排他新建分析结果
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,OSError,IndexError) as err:
        raise SystemExit(f"分析中止: {err}") from err
