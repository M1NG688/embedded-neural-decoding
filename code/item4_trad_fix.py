"""L1-ITEM4-S3 两处修正（Claude，2026-11-07）：①传统路线内层口径；②acc 掩码类型（影响三条路线 M3/M4）。

问题：原 item4_fusion_runner.trad_unit 在内层用原始决策值 f = w·z + b 做 sigmoid，
而外层测试用的是 C-DEC 行里的标准化距离 d = f / ||w||。两者尺度不同，
导致在内层选出的权重 w、温度 T 套到外层时失真（M2–M4 的传统结果无效）。
修正：内层同样取单分支头的标准化距离 d，再做 sigmoid，与外层口径一致。
深度 / SNN 两条路线内外层本来都是 p_MA，不受影响，这里不重算。
输出放到 第3步/传统口径修正/，不覆盖小助理原文件。
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # code/ 目录，避免硬编码绝对路径
sys.path.insert(0, str(HERE))

import item4_fusion_runner as R                 # 复用原流程的数据切分、融合规则和评估
import item4_aggregate as AG                    # 复用原汇总表和作图
from mlpipe import params as P, data_io, structures, evaluate as EV

FIX_CK = R.OUT / "checkpoints_trad_fix"         # 修正版传统内层单元的落盘目录
FIX_OUT = R.OUT / "修正版"                 # 修正版汇总输出目录


def trad_unit_fixed(struct, task, outer, ii, tr_rows, va_rows, params, tab):
    """与原 trad_unit 相同的训练，只把概率来源从原始决策值换成标准化距离。"""
    st = [x for x in structures.load_structures()[0] if x["id"] == struct][0]  # 取结构定义
    fit = EV.Fitted(st, params).fit(tr_rows)                                   # 按冻结流程训练
    acc = EV.accept_mask(va_rows, st["need"], params)                           # 哪些验证试次可用
    d = np.full(len(va_rows["label"]), np.nan)                                  # 标准化距离，先占位
    idx = np.flatnonzero(acc)                                                   # 可用试次行号
    if idx.size:
        sub = EV.take_rows(va_rows, idx)                                        # 取出可用试次
        d[idx] = fit.heads_["single"].distance(EV._features(sub, st))           # d = f / ||w||，与外层同口径
    p = 1.0 / (1.0 + np.exp(-np.nan_to_num(d)))                                 # 距离 → 概率
    p[~acc] = 0.5                                                               # 被拒试次记 0.5，与原规则一致
    return p, va_rows["label"], acc, va_rows["subject"], va_rows["original_session"], va_rows["trial_ordinal"]


_orig_ckpath = R.ckpath
_orig_load_branch = R.load_branch


def ckpath_fixed(stage, task, outer, branch, inner):
    """传统单元写到修正目录，其余阶段沿用原目录。"""
    if stage == "trad":
        p = FIX_CK / stage / f"{task}_s{outer:02d}" / f"{branch}_i{inner}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return _orig_ckpath(stage, task, outer, branch, inner)


def load_branch_fixed(stage, task, outer, branch):
    """传统内层从修正目录读，深度 / SNN 从原目录读。
    第二处修正：落盘的 acc 是 int8，原代码 p[acc] 会被当成整数下标（只取第 0、1 个试次），
    温度实际只拟合了两个试次。这里统一转成布尔掩码。"""
    if stage != "trad":
        p, y, acc, sub = _orig_load_branch(stage, task, outer, branch)
    else:
        old = R.CK
        try:
            R.CK = FIX_CK                   # 临时指向修正目录
            p, y, acc, sub = _orig_load_branch(stage, task, outer, branch)
        finally:
            R.CK = old                      # 恢复原目录
    return p, y, acc.astype(bool), sub      # int8 → bool，避免整数下标


def load_test(route, task, outer):
    """读外层测试的两个分支概率（与原 evaluate_fold 相同的来源和口径）。"""
    import pandas as pd
    if route == "traditional":
        c = pd.read_csv(R.ABC_TRIALS / f"{task}_C-E1-N3-DEC-LDA.csv", encoding="utf-8-sig")
        c = c[c.outer_fold == outer]
        ta, tb = R.sig(c.distance_eeg.to_numpy()), R.sig(c.distance_nirs.to_numpy())
    else:
        root, a, b, cc = ((R.DEEP_FOLDS, "R1-A", "R1-B", "R1-C-DEC") if route == "deep"
                          else (R.SNN_FOLDS, "S3-A", "S3-B", "S3-C-DEC"))
        d = root / f"{task}_s{outer:02d}"
        ta = pd.read_csv(d / f"{a}_trials.csv", encoding="utf-8-sig").p_MA.to_numpy()
        tb = pd.read_csv(d / f"{b}_trials.csv", encoding="utf-8-sig").p_MA.to_numpy()
        c = pd.read_csv(d / f"{cc}_trials.csv", encoding="utf-8-sig")
    return ta, tb, c.label.to_numpy(), c.accepted.to_numpy().astype(bool), c.subject.to_numpy()


_orig_evaluate_fold = R.evaluate_fold


def evaluate_fold_fixed(route, stage, task, outer):
    """先跑原评估（M0–M3 不变），再把 M4 改为：温度校准后的内层概率上重选 w。"""
    res = _orig_evaluate_fold(route, stage, task, outer)
    names = {"traditional": ("A-E1-LDA", "B-N3-LDA"), "deep": ("R1-A", "R1-B"), "snn": ("S3-A", "S3-B")}[route]
    st = "trad" if route == "traditional" else stage
    pA, y, acc, _ = R.load_branch(st, task, outer, names[0])     # 内层验证概率
    pB, _, _, _ = R.load_branch(st, task, outer, names[1])
    tA, tB = res["tA"], res["tB"]                                  # M3 已选好的温度
    cA, cB = R.sig(R.logit(pA) / tA), R.sig(R.logit(pB) / tB)      # 校准后的内层概率
    w4 = R.select_w(cA, cB, y, acc)                                # 在校准后的概率上选 w
    ta, tb, yt, acct, subt = load_test(route, task, outer)
    pt = w4 * R.sig(R.logit(ta) / tA) + (1 - w4) * R.sig(R.logit(tb) / tB)
    ba, vals = R.ba_sub(yt, pt, acct, subt)
    res["ba"]["M4"] = {"ba": ba, "vals": vals.tolist(), "w": w4, "tA": tA, "tB": tB}
    return res


def write_main_table(data, path):
    """人读版主表：较强单分支按组固定；逐人取优只作参考上限；参数列给全折中位数。"""
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "方案对照"
    ws["A1"] = "融合方案对照（修正版：内层选参，外层测试）"; ws["A1"].font = Font(name="Microsoft YaHei", size=14, bold=True)
    ws["A2"] = ("较强单分支：按组固定（该路线×场景下外层平均 BA 较高的分支）。逐人取优：每名被试取两个分支中较好的一个，"
                "是用测试结果挑选的上限，仅作参考。M1 与 M0 判决数学上恒等。参数列为 29 折中位数。绿/红 = 95% CI 不跨 0 的变好/变差。")
    heads = ["路线", "场景", "方案", "外层 BA %", "BA CI 下限", "BA CI 上限", "相对 M0 ΔBA", "CI 下限", "CI 上限",
             "变好", "持平", "变差", "较强分支", "相对较强分支 ΔBA", "CI 下限", "CI 上限", "相对逐人取优 ΔBA（参考）",
             "w 中位数", "T_A 中位数", "T_B 中位数"]
    for j, h in enumerate(heads, 1):
        c = ws.cell(4, j, h); c.font = Font(name="Microsoft YaHei", bold=True)
        c.fill = PatternFill("solid", fgColor="D9E2F3"); c.alignment = Alignment(wrap_text=True, horizontal="center")
    r = 5
    for _, rname in AG.ROUTES:
        for task, tname in (("T1", "跨被试"), ("T2", "被试内")):
            folds = sorted([x for x in data if x["route_name"] == rname and x["task_name"] == tname], key=lambda z: z["outer"])
            if not folds: continue
            A = np.array([x["ba"]["branchA_ba"] for x in folds]); B = np.array([x["ba"]["branchB_ba"] for x in folds])
            strong, sname = (A, "脑电") if A.mean() >= B.mean() else (B, "近红外")   # 分支 A 为脑电，B 为近红外
            oracle = np.maximum(A, B)
            m0 = np.array([x["ba"]["M0"]["ba"] for x in folds])
            for rule, label in AG.RULES:
                v = np.array([x["ba"][rule]["ba"] for x in folds]); d = v - m0
                ba, bl, bh = AG.ci(v); dm, dl, dh = AG.ci(d); sm, sl, sh = AG.ci(v - strong); om, _, _ = AG.ci(v - oracle)
                def med(k):
                    xs = [x["ba"][rule].get(k) for x in folds]
                    return "" if xs[0] is None else float(np.median(xs))
                row = [rname, tname, label, ba*100, bl*100, bh*100, dm*100, dl*100, dh*100,
                       int((d > 1e-12).sum()), int((abs(d) <= 1e-12).sum()), int((d < -1e-12).sum()),
                       sname, sm*100, sl*100, sh*100, om*100, med("w"), med("tA"), med("tB")]
                for j, val in enumerate(row, 1):
                    c = ws.cell(r, j, val); c.font = Font(name="Microsoft YaHei")
                    if isinstance(val, float): c.number_format = "0.00"
                for lo, hi, cols in ((dl, dh, (7, 8, 9)), (sl, sh, (14, 15, 16))):
                    if lo > 1e-9 or hi < -1e-9:                            # CI 不跨 0 才着色
                        for j in cols: ws.cell(r, j).fill = PatternFill("solid", fgColor="C6EFCE" if lo > 0 else "FFC7CE")
                r += 1
    for j in range(1, len(heads) + 1): ws.column_dimensions[get_column_letter(j)].width = 12 if j > 3 else 16
    ws.freeze_panes = "D5"
    wb.save(path)


def main():
    R.trad_unit = trad_unit_fixed           # 替换内层单元
    R.ckpath = ckpath_fixed                 # 替换落盘路径
    R.load_branch = load_branch_fixed       # 替换读取路径
    params, chmap = P.load_params(), data_io.load_channel_map()
    for task in ("T2", "T1"):
        for outer in range(1, 30):
            R.run_trad(task, outer, "A-E1-LDA", params, chmap)
            R.run_trad(task, outer, "B-N3-LDA", params, chmap)
    FIX_OUT.mkdir(parents=True, exist_ok=True)
    AG.evaluate_fold = evaluate_fold_fixed  # 汇总模块按名字导入了 evaluate_fold，需在那边替换
    data = AG.collect([("T1", "跨被试"), ("T2", "被试内")])
    assert len(data) == 174, len(data)      # 3 路线 × 2 场景 × 29 折，不允许静默丢折
    write_main_table(data, FIX_OUT / "融合方案对照.xlsx")          # 覆盖前一版（只含两处修正）
    AG.write_xlsx(data, FIX_OUT / "所选参数分布.xlsx")             # 第 2、3 张表为逐折参数和汇总
    AG.plot(data, FIX_OUT / "方案对照图.png", FIX_OUT / "方案对照图.svg")
    print("完成", len(data))


if __name__ == "__main__":
    main()
