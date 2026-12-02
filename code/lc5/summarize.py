"""L1-ITEM5-LC：汇总单元 → 学习曲线 xlsx/图/回执数据。"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
OUT = ROOT / "results/LC5_学习曲线_20261107"
UNITS = OUT / "units"
FONT = "微软雅黑"
CURVES = {1: ("跨被试减人", [7, 14, 21, 28], lambda v: v * 60),
          2: ("被试内减试次", [16, 24, 32, 40], lambda v: v),
          3: ("混合校准", [0, 8, 20, 40], lambda v: 1680 + v)}
ROUTES = [("trad", "传统 LDA"), ("deep", "深度 EEGNet"), ("snn", "SNN S3-A")]
COLORS = {"trad": "#2E75B6", "deep": "#548235", "snn": "#C55A11"}


def thin():
    s = Side(style="thin", color="BFBFBF"); return Border(left=s, right=s, top=s, bottom=s)


def load_units():
    data = {}
    for f in sorted(UNITS.glob("*.json")):
        if f.name.endswith("_ctrl.json"):  # 7人原轮数对照，不是主曲线点
            continue
        d = json.load(open(f, encoding="utf-8"))
        # c3 k0 复用 c1 28；试跑可能留有单独单元，不进入主表
        if d["curve"] == 3 and d["level"] == 0:
            continue
        key = (d["route"], d["curve"], d["level"], d["repeat"], d["outer_subject"])
        data[key] = d
    return data


def values_for(data, route, curve, level, repeats=(1, 2), control=False):
    vals = {}
    for outer in range(1, 30):
        xs = []
        for rep in repeats:
            k = (route, curve, level, rep, outer)
            if k in data:
                xs.append(float(data[k]["seg6_BA"]))
        if xs: vals[outer] = float(np.mean(xs))
    return vals


def ci(vals):
    x = np.asarray(list(vals.values()), float); n = len(x)
    if n < 2: return float(x.mean()) if n else float("nan"), float("nan"), float("nan")
    h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def repeat_sd(data, route, curve, level, reps=(1, 2)):
    sds = []
    for outer in range(1, 30):
        xs = [data[(route, curve, level, r, outer)]["seg6_BA"] for r in reps if (route, curve, level, r, outer) in data]
        if len(xs) >= 2: sds.append(float(np.std(xs, ddof=1)))
    return float(np.mean(sds)) if sds else None


def write_xlsx(data, path):
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "曲线数据"; ws.sheet_view.showGridLines = False
    ws["A1"] = "第5项：训练数据量学习曲线"; ws["A1"].font = Font(name=FONT, size=16, bold=True)
    ws["A2"] = "所有曲线点只在目标被试段6的20个试次上评估；重复3未跑，曲线3 k=0复用曲线1 28人。"
    ws["A2"].font = Font(name=FONT, size=10)
    heads = ["曲线", "档位", "训练试次", "路线", "n 被试", "段6 BA %", "95% CI 下限", "95% CI 上限", "重复间标准差"]
    for j, h in enumerate(heads, 1):
        c = ws.cell(4, j, h); c.font = Font(name=FONT, size=12, bold=True); c.fill = PatternFill("solid", fgColor="D9E2F3")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True); c.border = thin()
    r = 5
    for cv, (cname, levels, xtr) in CURVES.items():
        for level in levels:
            for route, rname in ROUTES:
                vals = values_for(data, route, cv, level)
                if not vals: continue
                m, lo, hi = ci(vals); sd = repeat_sd(data, route, cv, level)
                row = [cname, level, xtr(level), rname, len(vals), m * 100, lo * 100, hi * 100, "" if sd is None else sd * 100]
                for j, v in enumerate(row, 1):
                    c = ws.cell(r, j, v); c.font = Font(name=FONT, size=11); c.border = thin()
                    c.alignment = Alignment(horizontal="left" if j in (1, 4) else "center", vertical="center")
                    if j in (6, 7, 8, 9) and isinstance(v, float): c.number_format = "0.00"
                r += 1
    for j, w in enumerate([16, 10, 12, 16, 9, 11, 12, 12, 14], 1): ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A5"; ws.print_title_rows = "4:4"; ws.page_setup.orientation = "landscape"; ws.page_setup.fitToWidth = 1
    # 交叉点
    cs = wb.create_sheet("交叉点"); cs.sheet_view.showGridLines = False
    cs["A1"] = "每条曲线上，深度/SNN 与传统 LDA 的段6 BA 差（配对，pp）"; cs["A1"].font = Font(name=FONT, size=16, bold=True)
    hs = ["曲线", "档位", "训练试次", "比较", "平均差 pp", "95% CI 下限", "95% CI 上限", "n"]
    for j, h in enumerate(hs, 1):
        c = cs.cell(3, j, h); c.font = Font(name=FONT, size=12, bold=True); c.fill = PatternFill("solid", fgColor="D9E2F3"); c.border = thin()
    r = 4
    for cv, (cname, levels, xtr) in CURVES.items():
        for level in levels:
            base = values_for(data, "trad", cv, level)
            for route, rname in (("deep", "深度−传统"), ("snn", "SNN−传统")):
                vals = values_for(data, route, cv, level)
                common = sorted(set(base) & set(vals))
                if not common: continue
                d = np.array([vals[s] - base[s] for s in common]) * 100
                m = float(d.mean()); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
                row = [cname, level, xtr(level), rname, m, m - h, m + h, len(d)]
                for j, v in enumerate(row, 1):
                    c = cs.cell(r, j, v); c.font = Font(name=FONT, size=11); c.border = thin(); c.number_format = "0.00" if j >= 5 and j <= 7 else "General"
                r += 1
    for j, w in enumerate([16, 10, 12, 16, 12, 12, 12, 6], 1): cs.column_dimensions[get_column_letter(j)].width = w
    # 对照
    ts = wb.create_sheet("对照"); ts.sheet_view.showGridLines = False
    ts["A1"] = "T1 7 人点：更新次数相等 vs 原轮数不变（单折试跑）"; ts["A1"].font = Font(name=FONT, size=16, bold=True)
    hs = ["路线", "外层被试", "更新次数相等（BA）", "原轮数（BA）", "差值（pp）"]
    for j, h in enumerate(hs, 1):
        c = ts.cell(3, j, h); c.font = Font(name=FONT, size=12, bold=True); c.fill = PatternFill("solid", fgColor="D9E2F3"); c.border = thin()
    r = 4
    for route, rname in (("deep", "深度 EEGNet"), ("snn", "SNN S3-A")):
        for outer in range(1, 30):
            a = data.get((route, 1, 7, 1, outer)); b = data.get((route, 1, 7, 1, outer))
            # ctrl key 不是同一 key；从文件直接读
            f = UNITS / f"curve1_level7_rep1_s{outer:02d}_{route}_ctrl.json"
            if not f.exists(): continue
            ctrl = json.load(open(f, encoding="utf-8"))
            x = data.get((route, 1, 7, 1, outer))
            if not x: continue
            for j, v in enumerate([rname, outer, x["seg6_BA"] * 100, ctrl["seg6_BA"] * 100, (ctrl["seg6_BA"] - x["seg6_BA"]) * 100], 1):
                c = ts.cell(r, j, v); c.font = Font(name=FONT, size=11); c.border = thin(); c.number_format = "0.00" if j >= 3 else "General"
            r += 1
    if r == 4:
        ts.cell(4, 1, "未找到 7 人原轮数对照单元").font = Font(name=FONT, size=11)
    for j, w in enumerate([16, 10, 18, 16, 12], 1): ts.column_dimensions[get_column_letter(j)].width = w
    # 方法说明
    ms = wb.create_sheet("方法说明"); ms.sheet_view.showGridLines = False
    ms["A1"] = "方法说明"; ms["A1"].font = Font(name=FONT, size=16, bold=True)
    lines = ["三条曲线只在目标被试段6（20试次）评估；段6不进入训练。",
             "曲线①从其余28人抽 n 人，用其段2/4/6全部试次；曲线②目标被试段2/4按对抽 k 对；曲线③其余28人全部+目标 k 对。",
             "按对抽样保持两类平衡；种子固定于抽样清单。",
             "训练量按更新次数相等：epochs=ceil(原轮数×原训练试次/子集训练试次)，batch 不变。",
             "结构/超参数取正式结果该折选中值；S3-A 用 final_fit.seed；未重新调参。",
             "本次偏离：中间档只跑重复1/2，重复3未跑；曲线③ k=0 复用曲线① 28人训练单元，不重跑。",
             "满数据点重跑与正式段6 BA差：传统 0、深度 0、SNN 0（全量；对照 T1_T2同测试段_汇总.csv 的 T1仅段6 / T2段6）。"]
    for i, x in enumerate(lines, 3):
        ms.cell(i, 1, x).font = Font(name=FONT, size=11); ms.merge_cells(start_row=i, start_column=1, end_row=i, end_column=8); ms.row_dimensions[i].height = 26
    ms.column_dimensions["A"].width = 20
    wb.save(path)


def make_plot(data, png, svg):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (cv, (cname, levels, xtr)) in zip(axes, CURVES.items()):
        for route, rname in ROUTES:
            xs, ys, es = [], [], []
            for level in levels:
                vals = values_for(data, route, cv, level)
                if not vals: continue
                m, lo, hi = ci(vals)
                xs.append(xtr(level)); ys.append(m * 100); es.append((hi - lo) / 2 * 100)
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=rname, color=COLORS[route])
        ax.set_title(cname); ax.set_xlabel("训练试次数"); ax.grid(alpha=.25)
        if ax is axes[0]: ax.set_ylabel("段6 BA %")
    axes[0].legend(fontsize=9); fig.tight_layout(); fig.savefig(png, dpi=220); fig.savefig(svg); plt.close(fig)


def main():
    data = load_units()
    # c3 k0 复用 c1 28：生成虚拟键，供 values_for 使用
    for route, _ in ROUTES:
        for outer in range(1, 30):
            for rep in (1,):
                src = (route, 1, 28, rep, outer)
                if src in data:
                    data[(route, 3, 0, rep, outer)] = dict(data[src])
    write_xlsx(data, OUT / "第5项_学习曲线.xlsx")
    make_plot(data, OUT / "第5项_学习曲线图.png", OUT / "第5项_学习曲线图.svg")
    print("written", OUT / "第5项_学习曲线.xlsx")


if __name__ == "__main__":
    main()