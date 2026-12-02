"""L1-ITEM4-S3：汇总已完成的内层单元，生成方案对照、参数分布和方案图。"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.chart import BarChart, Reference
from openpyxl.utils import get_column_letter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from item4_fusion_runner import evaluate_fold, CK, OUT
FONT = "微软雅黑"
ROUTES = [("traditional", "传统融合"), ("deep", "深度融合"), ("snn", "SNN 融合")]
RULES = [("M0", "等权平均（M0）"), ("M1", "对数几率相加（M1）"), ("M2", "加权平均（M2）"),
         ("M3", "温度校准后等权（M3）"), ("M4", "温度校准后加权（M4）")]
TASKS = [("T1", "跨被试"), ("T2", "被试内")]


def thin():
    s = Side(style="thin", color="BFBFBF")
    return Border(left=s, right=s, top=s, bottom=s)


def ci(vals):
    x = np.asarray(vals, float); n = len(x)
    if n < 2: return float(x.mean()), float("nan"), float("nan")
    h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def collect(tasks):
    data = []
    for route, rname in ROUTES:
        for task, tname in tasks:
            for outer in range(1, 30):
                try:
                    r = evaluate_fold(route, route if route != "traditional" else "trad", task, outer)
                except Exception as exc:
                    continue
                r["route_name"] = rname; r["task_name"] = tname
                data.append(r)
    return data


def write_xlsx(data, path):
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "方案对照"
    ws.sheet_view.showGridLines = False
    ws["A1"] = "融合方案对照（内层选参，外层测试）"; ws["A1"].font = Font(name=FONT, size=16, bold=True)
    ws["A2"] = "每行一条路线×场景×方案；M0 为现有等权平均。差值以被试为单位配对。"; ws["A2"].font = Font(name=FONT, size=11)
    heads = ["路线", "场景", "方案", "n", "外层测试 BA %", "95% CI 下限", "95% CI 上限", "相对 M0 ΔBA pp",
             "ΔBA CI 下限", "ΔBA CI 上限", "变好", "持平", "变差", "相对较强单分支 ΔBA pp",
             "强分支 ΔCI 下限", "强分支 ΔCI 上限", "选出的 w", "选出的 T_A", "选出的 T_B"]
    for j, h in enumerate(heads, 1):
        c = ws.cell(4, j, h); c.font = Font(name=FONT, size=12, bold=True); c.fill = PatternFill("solid", fgColor="D9E2F3")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True); c.border = thin()
    r = 5
    for route, rname in ROUTES:
        for task, tname in TASKS:
            folds = [x for x in data if x["route_name"] == rname and x["task_name"] == tname]
            if not folds: continue
            for ri, (rule, label) in enumerate(RULES):
                vals = [x["ba"][rule]["ba"] for x in folds]
                m0 = [x["ba"]["M0"]["ba"] for x in folds]
                d = np.asarray(vals) - np.asarray(m0)
                dm, dl, dh = ci(d)
                strong = np.maximum([x["ba"]["M0_saved_dec_ba"] for x in folds], 0)
                # stronger single branch per fold
                sb = []
                for x in folds:
                    sb.append(max(x["ba"]["branchA_ba"], x["ba"]["branchB_ba"]))
                ds = np.asarray(vals) - np.asarray(sb)
                sm, sl, sh = ci(ds)
                ba, bl, bh = ci(vals)
                bet = int((d > 1e-12).sum()); same = int((np.abs(d) <= 1e-12).sum()); worse = int((d < -1e-12).sum())
                w = folds[0]["ba"][rule].get("w"); ta = folds[0]["ba"][rule].get("tA"); tb = folds[0]["ba"][rule].get("tB")
                row = [rname, tname, label, len(vals), ba * 100, bl * 100, bh * 100, dm * 100, dl * 100, dh * 100, bet, same, worse,
                       sm * 100, sl * 100, sh * 100, "" if w is None else w, "" if ta is None else ta, "" if tb is None else tb]
                for j, v in enumerate(row, 1):
                    c = ws.cell(r, j, v); c.font = Font(name=FONT, size=11); c.border = thin()
                    c.alignment = Alignment(horizontal="center" if j not in (1, 2, 3) else "left", vertical="center", wrap_text=True)
                    if j in (5, 6, 7, 8, 9, 10, 14, 15, 16): c.number_format = "0.00"
                    if j in (17, 18, 19) and isinstance(v, float): c.number_format = "0.000"
                if rule == "M0": 
                    for j in range(1, 20): ws.cell(r, j).fill = PatternFill("solid", fgColor="E2EFDA")
                r += 1
    widths = [14, 10, 24, 6, 13, 12, 12, 14, 12, 12, 7, 7, 7, 18, 13, 13, 9, 10, 10]
    for j, ww in enumerate(widths, 1): ws.column_dimensions[get_column_letter(j)].width = ww
    ws.freeze_panes = "A5"; ws.print_title_rows = "4:4"; ws.page_setup.orientation = "landscape"; ws.page_setup.fitToWidth = 1
    # 参数分布
    ps = wb.create_sheet("所选参数分布"); ps.sheet_view.showGridLines = False
    ps["A1"] = "每折选出的 w 与温度"; ps["A1"].font = Font(name=FONT, size=16, bold=True)
    ps["A2"] = "w 在 0–1 网格选验证 BA 最高；温度最小化内层验证负对数似然。"; ps["A2"].font = Font(name=FONT, size=11)
    hh = ["路线", "场景", "外层折", "w(M2)", "w(M4)", "T_A(M3/M4)", "T_B(M3/M4)"]
    for j, h in enumerate(hh, 1):
        c = ps.cell(4, j, h); c.font = Font(name=FONT, size=12, bold=True); c.fill = PatternFill("solid", fgColor="D9E2F3"); c.border = thin()
    rr = 5
    for route, rname in ROUTES:
        for task, tname in TASKS:
            folds = sorted([x for x in data if x["route_name"] == rname and x["task_name"] == tname], key=lambda z: z["outer"])
            for x in folds:
                row = [rname, tname, x["outer"], x["ba"]["M2"]["w"], x["ba"]["M4"]["w"], x["ba"]["M3"]["tA"], x["ba"]["M3"]["tB"]]
                for j, v in enumerate(row, 1):
                    c = ps.cell(rr, j, v); c.font = Font(name=FONT, size=10); c.border = thin()
                    if j in (4, 5, 6, 7): c.number_format = "0.000"
                rr += 1
    for j, ww in enumerate([15, 10, 8, 10, 10, 12, 12], 1): ps.column_dimensions[get_column_letter(j)].width = ww
    # 参数汇总
    ss = wb.create_sheet("参数汇总"); ss.sheet_view.showGridLines = False
    ss["A1"] = "参数分布汇总"; ss["A1"].font = Font(name=FONT, size=16, bold=True)
    hs = ["路线", "场景", "参数", "n", "均值", "最小", "最大", "中位数"]
    for j, h in enumerate(hs, 1):
        c = ss.cell(3, j, h); c.font = Font(name=FONT, size=12, bold=True); c.fill = PatternFill("solid", fgColor="D9E2F3"); c.border = thin()
    rr = 4
    for route, rname in ROUTES:
        for task, tname in TASKS:
            folds = [x for x in data if x["route_name"] == rname and x["task_name"] == tname]
            if not folds: continue
            for key, label in (("w", "w"), ("tA", "T_A"), ("tB", "T_B")):
                vals = [x["ba"]["M2"]["w"] if key == "w" else x["ba"]["M3"][key] for x in folds]
                vals = [v for v in vals if v is not None]
                if not vals: continue
                arr = np.asarray(vals, float)
                row = [rname, tname, label, len(arr), arr.mean(), arr.min(), arr.max(), float(np.median(arr))]
                for j, v in enumerate(row, 1):
                    c = ss.cell(rr, j, v); c.font = Font(name=FONT, size=11); c.border = thin(); c.number_format = "0.000" if j >= 5 else "General"
                rr += 1
    for j, ww in enumerate([15, 10, 8, 6, 10, 10, 10, 10], 1): ss.column_dimensions[get_column_letter(j)].width = ww
    wb.save(path)


def plot(data, path_png, path_svg):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for ax, (route, rname) in zip(axes.ravel(), ROUTES):
        pass
    # 3 routes × 2 tasks: one panel per route, grouped by task
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    colors = ["#7F7F7F", "#C00000", "#2E75B6", "#548235", "#C55A11"]
    for ax, (route, rname) in zip(axes, ROUTES):
        width = .15; xs = np.arange(2)
        for k, (rule, label) in enumerate(RULES):
            means, lo, hi = [], [], []
            for task, tname in TASKS:
                vals = [x["ba"][rule]["ba"] for x in data if x["route_name"] == rname and x["task_name"] == tname]
                m, l, h = ci(vals) if vals else (np.nan, np.nan, np.nan)
                means.append(m * 100); lo.append((m - l) * 100); hi.append((h - m) * 100)
            ax.bar(xs + (k - 2) * width, means, width, yerr=[lo, hi], capsize=2, label=label, color=colors[k])
        ax.set_xticks(xs); ax.set_xticklabels([t[1] for t in TASKS]); ax.set_title(rname); ax.grid(axis="y", alpha=.25)
        ax.set_ylabel("外层测试 BA %" if ax is axes[0] else "")
    axes[0].legend(fontsize=8, ncol=2, loc="lower right")
    fig.tight_layout(); fig.savefig(path_png, dpi=220); fig.savefig(path_svg); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tasks", default="T1,T2"); ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tasks = [(t, "跨被试" if t == "T1" else "被试内") for t in a.tasks.split(",")]
    data = collect(tasks)
    if not data:
        print("没有完整可汇总的外层折"); return
    write_xlsx(data, out / "融合方案对照.xlsx")
    plot(data, out / "方案对照图.png", out / "方案对照图.svg")
    print(f"汇总 {len(data)} 个外层折")


if __name__ == "__main__":
    main()