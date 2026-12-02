"""L1-ITEM4-OVL：逐试次四格、互补率、同错率、phi、Yule Q、救回率与相关。"""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
SRC = ROOT / "交接输出/2026-11-06_第一层分析/第4项/逐试次_分支概率与原判决.csv"
OUT = ROOT / "results/OVL4_犯错重叠_20261107"
FONT = "微软雅黑"
ROUTES = ["融合·传统", "融合·深度", "融合·SNN"]


def thin():
    s = Side(style="thin", color="BFBFBF"); return Border(left=s, right=s, top=s, bottom=s)


def mean_ci(x):
    x = np.asarray(list(x), float); n = len(x)
    if n == 0: return (np.nan, np.nan, np.nan)
    m = float(x.mean())
    h = float(stats.t.ppf(.975, n - 1) * x.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return m, m - h, m + h


def phi_q(aa, ae, ne, nn):
    # 2x2: aa=都对, ae=脑电对/近红外错, ne=脑电错/近红外对, nn=都错
    den = math.sqrt((aa + ae) * (ne + nn) * (aa + ne) * (ae + nn))
    if min(aa, ae, ne, nn) == 0:
        aa, ae, ne, nn = aa + .5, ae + .5, ne + .5, nn + .5
        den = math.sqrt((aa + ae) * (ne + nn) * (aa + ne) * (ae + nn))
    phi = (aa * nn - ae * ne) / den if den > 0 else 0.0
    den2 = aa * nn + ae * ne
    q = (aa * nn - ae * ne) / den2 if den2 > 0 else 0.0
    return float(phi), float(q)


def subject_metrics(df):
    rows = []
    for (sc, route, sub), d in df.groupby(["场景", "融合路线", "被试"]):
        e = d["脑电判对"].to_numpy().astype(bool); n = d["近红外判对"].to_numpy().astype(bool); f = d["实际融合判对"].to_numpy().astype(bool)
        aa = int((e & n).sum()); ae = int((e & ~n).sum()); ne = int((~e & n).sum()); nn = int((~e & ~n).sum()); N = len(d)
        comp = (ae + ne) / N; sw = nn / N
        exp = ((ne + nn) / N) * ((ae + nn) / N); excess = sw - exp
        phi, q = phi_q(aa, ae, ne, nn)
        rescue_e = float(f[e & ~n].mean()) if (e & ~n).any() else np.nan
        rescue_n = float(f[~e & n].mean()) if (~e & n).any() else np.nan
        rows.append({"场景": sc, "融合路线": route, "被试": sub, "N": N,
                     "都对": aa / N, "仅脑电对": ae / N, "仅近红外对": ne / N, "都错": nn / N,
                     "互补率": comp, "同错率": sw, "同错期望": exp, "实际−期望": excess,
                     "phi": phi, "YuleQ": q, "救回_脑电对": rescue_e, "救回_近红外对": rescue_n,
                     "融合BA": float(f.mean()), "脑电BA": float(e.mean()), "ΔBA": float(f.mean() - e.mean())})
    return pd.DataFrame(rows)


def aggregate(metrics, label):
    out = []
    for (sc, route), d in metrics.groupby(["场景", "融合路线"]):
        rec = {"分析口径": label, "场景": sc, "路线": route, "n": len(d), "N均值": float(d["N"].mean())}
        for k in ["都对", "仅脑电对", "仅近红外对", "都错", "互补率", "同错率", "同错期望", "实际−期望", "phi", "YuleQ", "救回_脑电对", "救回_近红外对", "融合BA", "脑电BA", "ΔBA"]:
            m, lo, hi = mean_ci(d[k].dropna())
            rec[k] = m; rec[k + "_lo"] = lo; rec[k + "_hi"] = hi
        out.append(rec)
    return pd.DataFrame(out)


def pairwise(metrics):
    rows = []
    for sc, d in metrics.groupby("场景"):
        for metric in ["互补率", "实际−期望", "phi"]:
            for i, a in enumerate(ROUTES):
                for b in ROUTES[i + 1:]:
                    da = d[d["融合路线"] == a].set_index("被试")[metric]
                    db = d[d["融合路线"] == b].set_index("被试")[metric]
                    common = da.index.intersection(db.index); diff = (da.loc[common] - db.loc[common]).to_numpy()
                    m = float(diff.mean()); h = float(stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else np.nan
                    p = float(stats.ttest_rel(da.loc[common], db.loc[common]).pvalue) if len(diff) > 1 else np.nan
                    rows.append({"场景": sc, "指标": metric, "路线A": a, "路线B": b, "差值": m, "CI下限": m - h, "CI上限": m + h, "n": len(diff), "p": p})
    return pd.DataFrame(rows)


def correlations(metrics):
    rows = []
    for (sc, route), d in metrics.groupby(["场景", "融合路线"]):
        for var in ["互补率", "phi"]:
            q = d[[var, "ΔBA"]].dropna()
            rho, p = stats.spearmanr(q[var], q["ΔBA"]) if len(q) >= 3 else (np.nan, np.nan)
            rows.append({"场景": sc, "路线": route, "自变量": var, "Spearman rho": rho, "p": p, "n": len(q), "备注": "探索性，未校正"})
    return pd.DataFrame(rows)


def write_xlsx(total, pair, corr, metrics):
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "指标总表"; ws.sheet_view.showGridLines = False
    ws["A1"] = "第4项补充：两个分支是否在同一批试次上犯错"; ws["A1"].font = Font(name=FONT, size=16, bold=True)
    ws["A2"] = "主口径：跨被试全 60 试次、被试内段6的20试次；敏感性：跨被试只用段6。先逐被试，再取29人均值与95% t区间（df=28）。"
    ws["A2"].font = Font(name=FONT, size=10)
    heads = ["分析口径", "场景", "路线", "n", "N均值", "都对%", "仅脑电对%", "仅近红外对%", "都错%",
             "都对CI下", "都对CI上", "仅脑电对CI下", "仅脑电对CI上", "仅近红外对CI下", "仅近红外对CI上", "都错CI下", "都错CI上",
             "互补率%", "互补CI下", "互补CI上", "同错率%", "同错CI下", "同错CI上", "同错期望%",
             "实际−期望pp", "超出CI下", "超出CI上", "φ", "φCI下", "φCI上", "Yule Q",
             "脑电对/近红外错救回%", "救回CI下", "救回CI上", "近红外对/脑电错救回%", "救回CI下2", "救回CI上2",
             "融合BA%", "脑电BA%", "ΔBA pp"]
    for j, h in enumerate(heads, 1):
        c = ws.cell(4, j, h); c.font = Font(name=FONT, size=10, bold=True); c.fill = PatternFill("solid", fgColor="D9E2F3")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True); c.border = thin()
    green = PatternFill("solid", fgColor="C6EFCE"); red = PatternFill("solid", fgColor="FFC7CE")
    r = 5
    for _, x in total.iterrows():
        vals = [x["分析口径"], x["场景"], x["路线"], x["n"], x["N均值"]] + [x[k] * 100 for k in ["都对", "仅脑电对", "仅近红外对", "都错"]] + [x[k] * 100 for k in ["都对_lo", "都对_hi", "仅脑电对_lo", "仅脑电对_hi", "仅近红外对_lo", "仅近红外对_hi", "都错_lo", "都错_hi"]] + [x["互补率"] * 100, x["互补率_lo"] * 100, x["互补率_hi"] * 100] + [x["同错率"] * 100, x["同错率_lo"] * 100, x["同错率_hi"] * 100, x["同错期望"] * 100, x["实际−期望"] * 100, x["实际−期望_lo"] * 100, x["实际−期望_hi"] * 100, x["phi"], x["phi_lo"], x["phi_hi"], x["YuleQ"]] + ([x["救回_脑电对"] * 100, x["救回_脑电对_lo"] * 100, x["救回_脑电对_hi"] * 100, x["救回_近红外对"] * 100, x["救回_近红外对_lo"] * 100, x["救回_近红外对_hi"] * 100] if not pd.isna(x["救回_脑电对"]) else [np.nan] * 6) + [x["融合BA"] * 100, x["脑电BA"] * 100, x["ΔBA"] * 100]
        for j, v in enumerate(vals, 1):
            c = ws.cell(r, j, v); c.font = Font(name=FONT, size=9); c.border = thin()
            c.alignment = Alignment(horizontal="left" if j <= 3 else "center", vertical="center")
            if j >= 6 and isinstance(v, (int, float)): c.number_format = "0.00"
        # 实际−期望 的 CI 不跨 0
        if not (x["实际−期望_lo"] <= 0 <= x["实际−期望_hi"]):
            ws.cell(r, 25).fill = green if x["实际−期望"] > 0 else red
        r += 1
    for j in range(1, len(heads) + 1): ws.column_dimensions[get_column_letter(j)].width = 9
    for j, w in [(1, 12), (2, 8), (3, 11), (4, 5), (5, 7)]: ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A5"; ws.print_title_rows = "4:4"; ws.page_setup.orientation = "landscape"; ws.page_setup.fitToWidth = 1
    # 配对比较
    ps = wb.create_sheet("配对比较"); ps.sheet_view.showGridLines = False
    ps["A1"] = "三条融合路线的配对比较（同一被试配对差；95% t 区间）"; ps["A1"].font = Font(name=FONT, size=15, bold=True)
    ph = ["场景", "指标", "路线A", "路线B", "差值", "CI下限", "CI上限", "n", "配对 t p"]
    for j, h in enumerate(ph, 1):
        c = ps.cell(3, j, h); c.font = Font(name=FONT, size=11, bold=True); c.fill = PatternFill("solid", fgColor="D9E2F3"); c.border = thin()
    r = 4
    for _, x in pair.iterrows():
        for j, v in enumerate([x["场景"], x["指标"], x["路线A"], x["路线B"], x["差值"], x["CI下限"], x["CI上限"], x["n"], x["p"]], 1):
            c = ps.cell(r, j, v); c.font = Font(name=FONT, size=10); c.border = thin(); c.number_format = "0.000" if j in (5, 6, 7, 9) else "General"
        if x["CI下限"] > 0: ps.cell(r, 5).fill = green
        elif x["CI上限"] < 0: ps.cell(r, 5).fill = red
        r += 1
    for j, w in enumerate([9, 12, 12, 12, 10, 10, 10, 5, 10], 1): ps.column_dimensions[get_column_letter(j)].width = w
    # 相关
    cs = wb.create_sheet("相关"); cs.sheet_view.showGridLines = False
    cs["A1"] = "逐被试 Spearman：互补率/φ 与“融合 − 脑电”ΔBA 的关系（探索性，未校正）"; cs["A1"].font = Font(name=FONT, size=15, bold=True)
    ch = ["场景", "路线", "自变量", "Spearman rho", "p", "n", "备注"]
    for j, h in enumerate(ch, 1):
        c = cs.cell(3, j, h); c.font = Font(name=FONT, size=11, bold=True); c.fill = PatternFill("solid", fgColor="D9E2F3"); c.border = thin()
    r = 4
    for _, x in corr.iterrows():
        for j, v in enumerate([x["场景"], x["路线"], x["自变量"], x["Spearman rho"], x["p"], x["n"], x["备注"]], 1):
            c = cs.cell(r, j, v); c.font = Font(name=FONT, size=10); c.border = thin(); c.number_format = "0.000" if j in (4, 5) else "General"
        r += 1
    for j, w in enumerate([9, 11, 12, 12, 10, 5, 20], 1): cs.column_dimensions[get_column_letter(j)].width = w
    # 方法
    ms = wb.create_sheet("方法说明"); ms.sheet_view.showGridLines = False
    ms["A1"] = "方法说明"; ms["A1"].font = Font(name=FONT, size=15, bold=True)
    lines = ["主分析只用脑电判对、近红外判对、实际融合判对三列；未用概率列。",
             "跨被试主口径为全部 60 试次；被试内为段6的 20 试次。敏感性分析：跨被试只取原始段6的 20 试次。",
             "四格：都对、仅脑电对、仅近红外对、都错；互补率=仅一个分支对的比例；同错率=都错比例。",
             "同错期望=脑电错误率×近红外错误率（独立假设）；实际−期望=同错率−期望。",
             "φ 为两个“判错”指示变量的 2×2 相关；Yule Q=(都对·都错−仅脑电对·仅近红外对)/(都对·都错+仅脑电对·仅近红外对)。",
             "Yule Q 的四格若有 0，按任务书给四格各加 0.5 后再算；φ 在同一校正后计算，避免分母为 0。",
             "救回率：在“仅脑电对/近红外错”中融合判对比例；另一列对应“仅近红外对/脑电错”。",
             "先逐被试算指标，再取 29 名被试均值与 95% 被试间 t 区间（df=28）；配对比较用同一被试差。",
             "Spearman 为探索性，未做多重比较校正；CI 不跨 0 的“实际−期望”和配对差值着色。",
             "输入只读，未训练、未改任何已有文件；掩码均为 bool。"]
    for i, x in enumerate(lines, 3):
        ms.cell(i, 1, x).font = Font(name=FONT, size=10); ms.merge_cells(start_row=i, start_column=1, end_row=i, end_column=10); ms.row_dimensions[i].height = 26
    wb.save(OUT / "第4项_犯错重叠.xlsx")


def make_plot(metrics, total):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    colors = {"都对": "#70AD47", "仅脑电对": "#4472C4", "仅近红外对": "#ED7D31", "都错": "#C00000"}
    for ax, sc in zip(axes[:2], ["跨被试", "被试内"]):
        d = total[(total["分析口径"] == "主分析") & (total["场景"] == sc)].set_index("路线").loc[ROUTES]
        bottom = np.zeros(len(d))
        for k in ["都对", "仅脑电对", "仅近红外对", "都错"]:
            v = d[k].to_numpy() * 100
            ax.bar(ROUTES, v, bottom=bottom, color=colors[k], label=k); bottom += v
        ax.set_title(f"{sc}：四格比例"); ax.set_ylabel("试次比例 %"); ax.set_ylim(0, 100); ax.grid(axis="y", alpha=.25)
        ax.set_xticks(range(len(ROUTES))); ax.set_xticklabels(["传统", "深度", "SNN"])
    axes[0].legend(fontsize=8, ncol=2, loc="lower right")
    ax = axes[2]
    for route, col in zip(ROUTES, ["#4472C4", "#70AD47", "#ED7D31"]):
        for sc, mk in [("跨被试", "o"), ("被试内", "s")]:
            d = metrics[(metrics["融合路线"] == route) & (metrics["场景"] == sc)]
            ax.scatter(d["互补率"] * 100, d["ΔBA"] * 100, s=22, marker=mk, color=col, alpha=.75,
                       label=f"{route.replace('融合·','')}·{sc}")
    ax.axhline(0, color="gray", lw=.8); ax.set_xlabel("互补率 %"); ax.set_ylabel("融合 − 脑电 ΔBA pp")
    ax.set_title("互补率 vs 融合收益（逐被试）"); ax.grid(alpha=.25); ax.legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "第4项_犯错重叠图.png", dpi=220); fig.savefig(OUT / "第4项_犯错重叠图.svg"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC, encoding="utf-8-sig")
    for c in ["脑电判对", "近红外判对", "实际融合判对"]:
        df[c] = df[c].astype(bool)
    # 主口径：跨被试全部 60，被试内 20（全表即 20）
    main = df.copy()
    met = subject_metrics(main)
    # 敏感性：跨被试只取原始段6
    sens = df[(df["场景"] == "跨被试") & (df["原始段"] == 6)].copy()
    met_s = subject_metrics(sens)
    total = pd.concat([aggregate(met, "主分析"), aggregate(met_s, "敏感性·跨被试段6")], ignore_index=True)
    pair = pairwise(met)
    corr = correlations(met)
    write_xlsx(total, pair, corr, met)
    make_plot(met, total)
    met.to_csv(OUT / "逐被试指标.csv", index=False, encoding="utf-8-sig")
    total.to_csv(OUT / "指标总表.csv", index=False, encoding="utf-8-sig")
    pair.to_csv(OUT / "配对比较.csv", index=False, encoding="utf-8-sig")
    corr.to_csv(OUT / "相关.csv", index=False, encoding="utf-8-sig")
    json.dump({"n_rows": int(len(df)), "subjects": int(df["被试"].nunique()), "routes": ROUTES}, open(OUT / "说明.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("written", OUT / "第4项_犯错重叠.xlsx", len(total), len(pair), len(corr))


if __name__ == "__main__":
    main()