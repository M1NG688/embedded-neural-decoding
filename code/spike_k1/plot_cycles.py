"""SPIKE-K1 周期曲线、交叉点与建议能量补测条件。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
OUT = ROOT / "results/SPIKE_K1_20261108"
RATES = [0, 2, 5, 10, 20, 40, 70, 100]


def main():
    p = OUT / "cycles.csv"
    if not p.exists():
        raise SystemExit(f"缺少 {p}；先烧录并运行 serial_capture.py")
    d = pd.read_csv(p, encoding="utf-8-sig")
    agg = d.groupby(["storage", "T", "pattern", "kernel", "rate_pct"], as_index=False)["cycles"].agg(
        median="median", q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75)).reset_index()
    configs = [(s, t, pat) for s in ["SRAM", "PSRAM"] for t in [1, 2, 4] for pat in ["uniform", "burst", "samecol"]]
    fig, axes = plt.subplots(3, 6, figsize=(22, 10), sharex=True, sharey=True)
    for ax, (storage, T, pat) in zip(axes.flat, configs):
        sub = agg[(agg.storage == storage) & (agg["T"] == T) & (agg.pattern == pat)]
        for k, g in sub.groupby("kernel"):
            g = g.sort_values("rate_pct")
            ax.errorbar(g.rate_pct, g["median"] / 1000.0,
                        yerr=[(g["median"] - g["q1"]) / 1000.0, (g["q3"] - g["median"]) / 1000.0],
                        marker="o", ms=3, capsize=2, label=k)
        ax.set_title(f"{storage} · T={T} · {pat}"); ax.grid(alpha=.25)
        if ax is axes[0, 0]: ax.legend(fontsize=7)
    for ax in axes[-1, :]: ax.set_xlabel("每步发放率 %")
    for ax in axes[:, 0]: ax.set_ylabel("周期 / 1000")
    fig.tight_layout(); fig.savefig(OUT / "第1项_周期曲线.png", dpi=200); fig.savefig(OUT / "第1项_周期曲线.svg")
    plt.close(fig)
    # 交叉点：K-IDX+ 与 K-ANN 的周期差符号变化
    points = []
    for (storage, T, pat), g in agg.groupby(["storage", "T", "pattern"]):
        piv = g.pivot(index="rate_pct", columns="kernel", values="median")
        if not {"K-IDX+", "K-ANN"}.issubset(piv.columns): continue
        diff = piv["K-IDX+"] - piv["K-ANN"]
        cross = None
        for a, b in zip(diff.index[:-1], diff.index[1:]):
            if diff.loc[a] == 0: cross = float(a); break
            if diff.loc[a] * diff.loc[b] < 0:
                cross = float(a + (b - a) * abs(diff.loc[a]) / (abs(diff.loc[a]) + abs(diff.loc[b]))); break
        points.append({"storage": storage, "T": int(T), "pattern": pat, "cross_rate_pct": cross})
    (OUT / "交叉点.json").write_text(json.dumps(points, ensure_ascii=False, indent=1), encoding="utf-8")
    # 建议能量条件：有交叉点的条件，取交叉点两侧最近档；每个 T/存储/模式最多 2 个
    cand = []
    for x in points:
        if x["cross_rate_pct"] is None: continue
        rates = np.array(RATES); c = x["cross_rate_pct"]
        lo = rates[rates <= c].max() if (rates <= c).any() else rates[0]
        hi = rates[rates >= c].min() if (rates >= c).any() else rates[-1]
        for r in [lo, hi]:
            cand.append({**x, "rate_pct": int(r)})
    # 去重，最多 8 个
    seen = set(); out = []
    for x in cand:
        key = (x["storage"], x["T"], x["pattern"], x["rate_pct"])
        if key in seen: continue
        seen.add(key); out.append(x)
        if len(out) >= 8: break
    (OUT / "建议能量条件.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", OUT / "第1项_周期曲线.png", len(points), len(out))


if __name__ == "__main__": main()