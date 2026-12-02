"""VAL2 阶段0：DA 折1 标签置换阴性对照（保留每被试每段10/10）。"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P
from dlpipe import config as CF, evaluate as DE, train as DTR
from snn3pipe import config as C3, train as STR
import torch
import val2.da_fold1 as F
OUT = ROOT / "results/VAL2_20261108/DA折1"


def load_pool():
    z = np.load(OUT / "pool.npz"); pool = DE.Pool.__new__(DE.Pool)
    pool.t = {k[3:]: z[k] for k in z.files if k.startswith("t__")}
    pool.x = {k[3:]: z[k] for k in z.files if k.startswith("x__")}
    pool.subjects = sorted(int(s) for s in np.unique(pool.t["subject"]))
    return pool


def main():
    F.params = P.load_params(); F.dlp, F.a1 = CF.load_dl_params(), CF.load_a1_params()
    pool = load_pool()
    rng = np.random.default_rng(20261108)
    # 每被试每段独立置换，保留10/10
    for s in pool.subjects:
        for ses in F.SESS:
            idx = np.flatnonzero((pool.t["subject"] == s) & (pool.t["original_session"] == ses))
            lab = np.array(pool.t["label"][idx], copy=True); rng.shuffle(lab); pool.t["label"][idx] = lab
    DTR.setup_device(2)
    res = []
    for task in ["T1", "T2"]:
        dev, test = F.rows(pool, task)
        for sid in ["A-E1-LDA", "B-N1-LDA", "C-E1-N3-DEC-LDA"]:
            t0 = time.perf_counter(); res.append({"task": task, "route": sid, "ba": F.trad(pool, sid, task), "seconds": time.perf_counter() - t0})
        for sid in ["R1-A", "R2-B"]:
            p, sec = F.deep_branch(pool, sid, task, dev, test, F.load_dl(sid, task)); res.append({"task": task, "route": sid, "ba": F.ba(pool, test, p, CF.need(sid)), "seconds": sec})
        pA, sA = F.deep_branch(pool, "R1-A", task, dev, test, F.load_dl("R1-A", task))
        pB, sB = F.deep_branch(pool, "R1-B", task, dev, test, F.load_dl("R1-B", task))
        res.append({"task": task, "route": "R1-C-DEC", "ba": F.ba(pool, test, .5 * (pA + pB), "both"), "seconds": sA + sB})
        for arm in ["S3-A", "S3-B"]:
            p, sec = F.snn_branch(pool, arm, task, dev, test, F.load_snn(arm, task)); res.append({"task": task, "route": arm, "ba": F.ba(pool, test, p, C3.NEED[arm]), "seconds": sec})
        pA, sA = F.snn_branch(pool, "S3-A", task, dev, test, F.load_snn("S3-A", task))
        pB, sB = F.snn_branch(pool, "S3-B", task, dev, test, F.load_snn("S3-B", task))
        res.append({"task": task, "route": "S3-C-DEC", "ba": F.ba(pool, test, .5 * (pA + pB), "both"), "seconds": sA + sB})
    (OUT / "折1置换.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(res).to_csv(OUT / "折1置换.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(res).to_string(index=False))


if __name__ == "__main__":
    main()