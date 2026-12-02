"""VAL2：DA 29 折全量（T1/T2，九路线，冻结配置）。"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P
from dlpipe import config as CF, evaluate as DE, train as DTR
from snn3pipe import config as C3, train as STR
import torch
import val2.da_fold1 as F
OUT = ROOT / "results/VAL2_20261108/DA全量"


def load_pool():
    z = np.load(ROOT / "results/VAL2_20261108/DA折1/pool.npz"); pool = DE.Pool.__new__(DE.Pool)
    pool.t = {k[3:]: z[k] for k in z.files if k.startswith("t__")}
    pool.x = {k[3:]: z[k] for k in z.files if k.startswith("x__")}
    pool.subjects = sorted(int(s) for s in np.unique(pool.t["subject"])); return pool


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    F.params = P.load_params(); F.dlp, F.a1 = CF.load_dl_params(), CF.load_a1_params()
    pool = load_pool(); DTR.setup_device(2)
    rows = []
    for outer in range(1, 30):
        fp = OUT / f"s{outer:02d}.json"
        if fp.exists(): rows.extend(json.load(open(fp, encoding="utf-8"))); continue
        one = []
        for task in ["T1", "T2"]:
            dev, test = F.rows(pool, task, outer)
            for sid in ["A-E1-LDA", "B-N1-LDA", "C-E1-N3-DEC-LDA"]:
                t0 = time.perf_counter(); one.append({"outer": outer, "task": task, "route": sid, "ba": F.trad(pool, sid, task, outer), "seconds": time.perf_counter() - t0})
            for sid in ["R1-A", "R2-B"]:
                p, sec = F.deep_branch(pool, sid, task, dev, test, F.load_dl(sid, task, outer), outer); one.append({"outer": outer, "task": task, "route": sid, "ba": F.ba(pool, test, p, CF.need(sid)), "seconds": sec})
            pA, sA = F.deep_branch(pool, "R1-A", task, dev, test, F.load_dl("R1-A", task, outer), outer)
            pB, sB = F.deep_branch(pool, "R1-B", task, dev, test, F.load_dl("R1-B", task, outer), outer)
            one.append({"outer": outer, "task": task, "route": "R1-C-DEC", "ba": F.ba(pool, test, .5 * (pA + pB), "both"), "seconds": sA + sB})
            for arm in ["S3-A", "S3-B"]:
                p, sec = F.snn_branch(pool, arm, task, dev, test, F.load_snn(arm, task, outer), outer); one.append({"outer": outer, "task": task, "route": arm, "ba": F.ba(pool, test, p, C3.NEED[arm]), "seconds": sec})
            pA, sA = F.snn_branch(pool, "S3-A", task, dev, test, F.load_snn("S3-A", task, outer), outer)
            pB, sB = F.snn_branch(pool, "S3-B", task, dev, test, F.load_snn("S3-B", task, outer), outer)
            one.append({"outer": outer, "task": task, "route": "S3-C-DEC", "ba": F.ba(pool, test, .5 * (pA + pB), "both"), "seconds": sA + sB})
        fp.write_text(json.dumps(one, ensure_ascii=False, indent=1), encoding="utf-8")
        rows.extend(one); print(f"s{outer:02d} done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "全量.csv", index=False, encoding="utf-8-sig")
    print("ALL DONE", len(rows))


if __name__ == "__main__": main()