"""L1-ITEM5-LC：固定抽样清单（不训练）。"""
import json
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
OUT = ROOT / "results/LC5_学习曲线_20261107"
SEED_BASE = 20261107
CURVES = [
    {"id": 1, "name": "跨被试减人", "levels": [7, 14, 21, 28], "repeats": [3, 3, 3, 1], "kind": "subjects"},
    {"id": 2, "name": "被试内减试次", "levels": [16, 24, 32, 40], "repeats": [3, 3, 3, 1], "kind": "pairs"},
    {"id": 3, "name": "混合校准", "levels": [0, 8, 20, 40], "repeats": [1, 3, 3, 1], "kind": "mixed"}]


def target_pairs():
    return [(s, p) for s in (2, 4) for p in range(1, 11)]


def make(outer):
    others = [s for s in range(1, 30) if s != outer]
    rows = []
    for c in CURVES:
        for li, level in enumerate(c["levels"]):
            for rep in range(1, c["repeats"][li] + 1):
                seed = SEED_BASE + 1000 * outer + 100 * c["id"] + 10 * li + rep
                rng = np.random.default_rng(seed)
                rec = {"outer_subject": outer, "curve": c["id"], "curve_name": c["name"], "level_index": li,
                       "level": level, "repeat": rep, "seed": seed, "train_trials": None,
                       "subjects": [], "pairs": []}
                if c["kind"] == "subjects":
                    n = level
                    sel = sorted(int(x) for x in rng.choice(others, size=n, replace=False))
                    rec["subjects"] = sel; rec["train_trials"] = n * 60
                elif c["kind"] == "pairs":
                    k = level // 2
                    idx = sorted(int(x) for x in rng.choice(len(target_pairs()), size=k, replace=False))
                    rec["pairs"] = [[target_pairs()[i][0], target_pairs()[i][1]] for i in idx]
                    rec["train_trials"] = level
                else:
                    rec["subjects"] = others[:]  # 其余 28 人全部
                    k = level // 2
                    if k:
                        idx = sorted(int(x) for x in rng.choice(len(target_pairs()), size=k, replace=False))
                        rec["pairs"] = [[target_pairs()[i][0], target_pairs()[i][1]] for i in idx]
                    rec["train_trials"] = 28 * 60 + level
                rows.append(rec)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    allrows = []
    for outer in range(1, 30):
        allrows.extend(make(outer))
    obj = {"generated_at": "2026-11-06T23:10:00+08:00", "seed_base": SEED_BASE,
           "note": "种子=20261107+1000×外层被试+100×曲线号+10×档位序号+重复号；抽样在训练前固定。",
           "curves": CURVES, "folds": allrows}
    (OUT / "抽样清单.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写入 {OUT/'抽样清单.json'}：{len(allrows)} 个抽样点")


if __name__ == "__main__":
    main()