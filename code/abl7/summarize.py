"""ABL7 汇总（只读 units 与正式 trials，不重训）。"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
OUT = ROOT / "results/ABL7_S3消融_20261107"
UNITS = OUT / "units"
SNN = ROOT / "results/SNN3_formal_20261104/folds"
FONT = "微软雅黑"
VARIANTS = [("V0", "N3 主臂"), ("V1", "PLIF 对照"), ("V2", "N3 仅 0/1"), ("V3", "N3 无 ON/OFF"),
            ("V4", "漏积分不发放"), ("V5", "ReLU"), ("V6", "平方+对数功率")]
BRANCHES = [("S3-A", "S3-A 脑电"), ("S3-B", "S3-B 近红外"), ("S3-C-DEC", "S3-C-DEC 融合")]
TASKS = [("T1", "T1 跨被试"), ("T2", "T2 被试内")]


def thin():
    s = Side(style="thin", color="BFBFBF"); return Border(left=s, right=s, top=s, bottom=s)


def load_units():
    d = {}
    for f in UNITS.glob("*.json"):
        x = json.load(open(f, encoding="utf-8"))
        d[(x["arm"], x["task"], x["variant"], x["outer_fold"])] = x
    return d


def trials_ba(arm, task, variant, outer):
    suf = "-PLIF" if variant == "V1" else ""
    if arm == "S3-C-DEC":
        p = SNN / f"{task}_s{outer:02d}/S3-C-DEC_trials.csv"
    else:
        p = SNN / f"{task}_s{outer:02d}/{arm}{suf}_trials.csv"
    d = pd.read_csv(p, encoding="utf-8-sig"); d = d[d.outer_fold == outer]
    return float(__import__("mlpipe.evaluate", fromlist=["all_trial_ba"]).all_trial_ba(
        d.label.to_numpy(), d.p_MA.to_numpy() - .5, d.accepted.to_numpy().astype(bool)))


def branch_values(units, arm, task, variant):
    vals = {}
    for o in range(1, 30):
        if variant in ("V0", "V1"):
            vals[o] = trials_ba(arm, task, variant, o)
        else:
            x = units.get((arm, task, variant, o))
            if x: vals[o] = x["ba"]
    return vals


def fusion_values(units, task, variant):
    vals = {}
    if variant in ("V0", "V1"):
        for o in range(1, 30):
            if variant == "V0":
                vals[o] = trials_ba("S3-C-DEC", task, variant, o)
            else:
                pa = pd.read_csv(SNN / f"{task}_s{o:02d}/S3-A-PLIF_trials.csv", encoding="utf-8-sig")
                pb = pd.read_csv(SNN / f"{task}_s{o:02d}/S3-B-PLIF_trials.csv", encoding="utf-8-sig")
                a = pa[pa.outer_fold == o]; b = pb[pb.outer_fold == o]
                # 两份 trials 行序一致；融合取等权概率
                p = .5 * (a.p_MA.to_numpy() + b.p_MA.to_numpy())
                acc = a.accepted.to_numpy().astype(bool) & b.accepted.to_numpy().astype(bool)
                import mlpipe.evaluate as EV
                vals[o] = float(EV.all_trial_ba(a.label.to_numpy(), p - .5, acc))
    return vals


def stats_ci(vals):
    x = np.array([v for v in vals.values()], float); n = len(x)
    if n == 0: return None
    m = float(x.mean()); h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / math.sqrt(n) if n > 1 else 0
    return m, m - h, m + h


def ops_est(branch, task, variant, setting):
    M, G, K = int(setting["M"]), int(setting["G"]), int(setting["K"])
    C, T = (30, 1000) if branch == "S3-A" else (72, 100)
    n = 2 * M if variant in ("V1", "V3", "V6") else 4 * M
    mult = C * M * T + 2 * M * K * T + n * G * 2
    add = (C - 1) * M * T + 2 * M * K * T + n * (T - G) + n * G * 2
    cmp = n * T if variant in ("V0", "V1", "V2", "V3") else 0
    return int(mult), int(add), int(cmp)


def official_ops(branch, task, variant):
    if variant not in ("V0", "V1"): return None
    suf = "-PLIF" if variant == "V1" else ""
    p = SNN / f"{task}_s01/{branch}{suf}_model.json"; m = json.load(open(p, encoding="utf-8"))
    x = m.get("test_ops_mean") or {}
    return x.get("mult"), x.get("add"), x.get("cmp")


def official_fusion_ops(task, variant):
    if variant not in ("V0", "V1"): return None
    if variant == "V0":
        d = pd.read_csv(SNN / f"{task}_s01/S3-C-DEC_trials.csv", encoding="utf-8-sig")
        return d.ops_mult.mean(), d.ops_add.mean(), d.ops_cmp.mean()
    a = json.load(open(SNN / f"{task}_s01/S3-A-PLIF_model.json", encoding="utf-8"))["test_ops_mean"]
    b = json.load(open(SNN / f"{task}_s01/S3-B-PLIF_model.json", encoding="utf-8"))["test_ops_mean"]
    return a["mult"] + b["mult"], a["add"] + b["add"], a["cmp"] + b["cmp"]


def build_rows(units):
    rows = []
    for branch, bname in BRANCHES:
        for task, tname in TASKS:
            base = branch_values(units, branch, task, "V0") if branch != "S3-C-DEC" else fusion_values(units, task, "V0")
            for vi, (v, vname) in enumerate(VARIANTS):
                vals = branch_values(units, branch, task, v) if branch != "S3-C-DEC" else fusion_values(units, task, v)
                st = stats_ci(vals) if vals else None
                if st is None:
                    rows.append({"branch": bname, "task": tname, "variant": v, "vname": vname, "ba": None, "lo": None, "hi": None,
                                 "d": None, "dlo": None, "dhi": None, "better": None, "same": None, "worse": None,
                                 "mult": None, "add": None, "cmp": None, "official": None, "note": "无逐试次概率，融合不可计算"})
                    continue
                m, lo, hi = st
                d = dlo = dhi = None; better = same = worse = None
                common = sorted(set(vals) & set(base))
                if common:
                    dif = np.array([(vals[o] - base[o]) * 100 for o in common])
                    dm = float(dif.mean()); dh = stats.t.ppf(.975, len(dif) - 1) * dif.std(ddof=1) / math.sqrt(len(dif)) if len(dif) > 1 else 0
                    d, dlo, dhi = dm, dm - dh, dm + dh
                    better = int((dif > 1e-12).sum()); worse = int((dif < -1e-12).sum()); same = len(dif) - better - worse
                mult = add = cmpv = None; off = None
                setting = None
                if branch in ("S3-A", "S3-B"):
                    for o in range(1, 30):
                        x = units.get((branch, task, v, o))
                        if x: setting = x["setting"]; break
                    if setting is None and v in ("V0", "V1"):
                        suf = "-PLIF" if v == "V1" else ""
                        setting = json.load(open(SNN / f"{task}_s01/{branch}{suf}_model.json", encoding="utf-8"))["chosen_candidate"]
                    if setting:
                        mult, add, cmpv = ops_est(branch, task, v, setting)
                    if v in ("V0", "V1"):
                        q = official_ops(branch, task, v)
                        if q: off = f"{q[0]:,.0f} / {q[1]:,.0f} / {q[2]:,.0f}"
                elif branch == "S3-C-DEC" and v in ("V0", "V1"):
                    suf_a = "-PLIF" if v == "V1" else ""; suf_b = suf_a
                    sa = json.load(open(SNN / f"{task}_s01/S3-A{suf_a}_model.json", encoding="utf-8"))["chosen_candidate"]
                    sb = json.load(open(SNN / f"{task}_s01/S3-B{suf_b}_model.json", encoding="utf-8"))["chosen_candidate"]
                    oa = ops_est("S3-A", task, v, sa); ob = ops_est("S3-B", task, v, sb)
                    mult, add, cmpv = oa[0] + ob[0], oa[1] + ob[1], oa[2] + ob[2]
                    q = official_fusion_ops(task, v)
                    if q: off = f"{q[0]:,.0f} / {q[1]:,.0f} / {q[2]:,.0f}"
                rows.append({"branch": bname, "task": tname, "variant": v, "vname": vname, "ba": m, "lo": lo, "hi": hi,
                             "d": d, "dlo": dlo, "dhi": dhi, "better": better, "same": same, "worse": worse,
                             "mult": mult, "add": add, "cmp": cmpv, "official": off, "note": ""})
    return rows


def write_xlsx(rows):
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "消融结果"; ws.sheet_view.showGridLines = False
    ws["A1"] = "第7项 S3 消融：分支 × 场景 × 变体（外层 BA）"; ws["A1"].font = Font(name=FONT, size=16, bold=True)
    ws["A2"] = "V0/V1 为正式结果；V2–V6 为重训。ΔBA 为相对 V0 的逐折配对差；CI 不跨 0 的格子着色。"
    ws["A2"].font = Font(name=FONT, size=10)
    heads = ["分支", "场景", "变体", "BA %", "95% CI 下限", "95% CI 上限", "ΔBA pp", "ΔCI 下限", "ΔCI 上限",
             "变好", "持平", "变差", "乘法/试次（结构估计）", "加法/试次（结构估计）", "比较/试次（结构估计）",
             "正式实测（仅 V0/V1，口径不同）", "备注"]
    for j, h in enumerate(heads, 1):
        c = ws.cell(4, j, h); c.font = Font(name=FONT, size=11, bold=True); c.fill = PatternFill("solid", fgColor="D9E2F3")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True); c.border = thin()
    green = PatternFill("solid", fgColor="C6EFCE"); red = PatternFill("solid", fgColor="FFC7CE"); amber = PatternFill("solid", fgColor="FFEB9C")
    r = 5
    for x in rows:
        vals = [x["branch"], x["task"], f"{x['variant']} {x['vname']}",
                None if x["ba"] is None else x["ba"] * 100, None if x["lo"] is None else x["lo"] * 100,
                None if x["hi"] is None else x["hi"] * 100, x["d"], x["dlo"], x["dhi"],
                x["better"], x["same"], x["worse"], x["mult"], x["add"], x["cmp"], x["official"], x["note"]]
        for j, v in enumerate(vals, 1):
            c = ws.cell(r, j, v); c.font = Font(name=FONT, size=10); c.border = thin()
            c.alignment = Alignment(horizontal="left" if j in (1, 2, 3, 17) else "center", vertical="center", wrap_text=(j == 17))
            if j in (4, 5, 6, 7, 8, 9) and v is not None: c.number_format = "0.00"
        if x["ba"] is None: ws.cell(r, 4).fill = amber
        if x["d"] is not None and x["dlo"] is not None and x["dhi"] is not None:
            if x["dlo"] > 0: ws.cell(r, 7).fill = green
            elif x["dhi"] < 0: ws.cell(r, 7).fill = red
        r += 1
    for j, w in enumerate([10, 12, 20, 9, 11, 11, 9, 10, 10, 6, 6, 6, 14, 14, 12, 22, 30], 1): ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A5"; ws.print_title_rows = "4:4"; ws.page_setup.orientation = "landscape"; ws.page_setup.fitToWidth = 1
    # 说明
    ms = wb.create_sheet("说明"); ms.sheet_view.showGridLines = False
    ms["A1"] = "说明"; ms["A1"].font = Font(name=FONT, size=16, bold=True)
    lines = ["V0：N3 主臂，复用正式结果；V1：PLIF 对照，复用正式结果；V2–V6：本次重训。",
             "V2：N3 上界 1，保留 ON/OFF；V3：无 ON/OFF，保留 0–2；V4：漏积分不发放，ON/OFF，relu(H) 后分段均值+log1p；V5：relu(g·[u,-u])；V6：u² 分段均值+log(·+ε)。",
             "V4–V6 无脉冲，跳过发放率标定与发放率惩罚；V2/V3 与主臂同标定。",
             "V1 的 warm 在正式 run_plif 中固定为 0；V2–V6 用主臂候选（S3-A T2 为 warm=1），V1/V2 在 T2 存在 warm 混杂。",
             "V2–V6 只保存了折级 BA，没有逐试次概率；S3-C-DEC 的 V2–V6 融合无法在不重训的前提下计算，表中标“不可计算”。",
             "结构估计公式（所有变体同一口径）：mult = C·M·T + 2M·K·T + n·G·2；add = (C−1)·M·T + 2M·K·T + n·(T−G) + n·G·2；cmp = n·T（仅 V0/V1/V2/V3）。",
             "n = 4M（V0/V2/V4/V5），n = 2M（V1/V3/V6）；C/T 为输入通道/时间点；M/G/K 为该折候选。",
             "S3-C-DEC 的结构估计为 S3-A 与 S3-B 两项相加（未另加融合层运算）。",
             "“正式实测（仅 V0/V1，口径不同）”列是正式 model JSON 的 test_ops_mean，含稀疏/逐试次计数，不能与结构估计直接比较。"]
    for i, x in enumerate(lines, 3):
        ms.cell(i, 1, x).font = Font(name=FONT, size=11); ms.merge_cells(start_row=i, start_column=1, end_row=i, end_column=6); ms.row_dimensions[i].height = 30
    wb.save(OUT / "第7项_S3消融.xlsx")


def make_plot(rows):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(3, 2, figsize=(11, 12), sharey=True)
    for i, (branch, bname) in enumerate(BRANCHES):
        for j, (task, tname) in enumerate(TASKS):
            ax = axes[i, j]; xs, ys, es = [], [], []
            for v, vname in VARIANTS:
                x = next((z for z in rows if z["branch"] == bname and z["task"] == tname and z["variant"] == v), None)
                if not x or x["ba"] is None: continue
                xs.append(v); ys.append(x["ba"] * 100); es.append((x["hi"] - x["lo"]) / 2 * 100)
            if xs:
                ax.errorbar(xs, ys, yerr=es, fmt="o", capsize=3, color="#4F81BD")
                for xx, yy in zip(xs, ys): ax.text(xx, yy + 1.2, f"{yy:.1f}", ha="center", fontsize=7)
            else:
                ax.text(.5, .5, "无逐试次概率\n融合不可计算", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{bname} · {tname}"); ax.grid(alpha=.25); ax.set_ylim(40, 105)
            if j == 0: ax.set_ylabel("段6/外层 BA %")
    fig.tight_layout(); fig.savefig(OUT / "第7项_S3消融图.png", dpi=200); fig.savefig(OUT / "第7项_S3消融图.svg"); plt.close(fig)


def main():
    units = load_units(); rows = build_rows(units)
    write_xlsx(rows); make_plot(rows)
    json.dump(rows, open(OUT / "汇总结果.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("written", OUT / "第7项_S3消融.xlsx", len(rows))


if __name__ == "__main__":
    main()