"""VAL2 补件2：DA S3-A V5（ReLU）按每折 S3-A 选中轮数重跑，保留旧30轮。"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P, evaluate as EV
from mlpipe.featuretable import take_rows
from dlpipe import evaluate as DE
from snn3pipe import config as C3
from val2.da_full2 import V5
OUT = ROOT / "results/VAL2_20261108/DA离线补件_20261109/V5_按折轮数_种子修正"


def main():
    OUT.mkdir(parents=True, exist_ok=True); torch.set_num_threads(2)
    params = P.load_params()
    z = np.load(ROOT / "results/VAL2_20261108/DA折1/pool.npz"); pool = DE.Pool.__new__(DE.Pool)
    pool.t = {k[3:]: z[k] for k in z.files if k.startswith("t__")}; pool.x = {k[3:]: z[k] for k in z.files if k.startswith("x__")}
    pool.subjects = sorted(int(s) for s in np.unique(pool.t["subject"])); checks = []
    for outer in range(1, 30):
        fp = OUT / f"s{outer:02d}.npz"
        if fp.exists(): continue
        old = np.load(ROOT / f"results/VAL2_20261108/DA补跑/s{outer:02d}.npz")
        rec = {}; meta = {"outer": outer, "tasks": {}}; t0 = time.perf_counter()
        for task in ["T1", "T2"]:
            cfg = json.load(open(ROOT / f"results/SNN3_formal_20261104/folds/{task}_s{outer:02d}/S3-A_model.json", encoding="utf-8"))
            cand = cfg["chosen_candidate"]; epochs = int(cfg["chosen_epochs"]); seed = C3.fit_seed("S3-A", task, outer, int(cand["index"]), 0) + 5
            if task == "T1":
                dev = np.flatnonzero(pool.t["subject"] != outer); test = np.flatnonzero(pool.t["subject"] == outer)
            else:
                dev = np.flatnonzero((pool.t["subject"] == outer) & np.isin(pool.t["original_session"], [1, 3]))
                test = np.flatnonzero((pool.t["subject"] == outer) & (pool.t["original_session"] == 5))
            tab = take_rows(pool.t, dev); y = torch.from_numpy(tab["label"].astype(np.int64)); n = len(y)
            torch.manual_seed(seed)
            m = V5(30, 1000, cand["M"], cand["G"], cand["K"])
            opt = torch.optim.Adam(m.parameters(), lr=3e-3); lossf = nn.CrossEntropyLoss(); x = pool.x["eeg"]
            for ep in range(epochs):
                m.train(); perm = torch.randperm(n)
                for a in range(0, n, 32):
                    idx = perm[a:a + 32]
                    xb = torch.from_numpy(np.asarray(x[dev[idx.numpy()]], dtype=np.float32))
                    loss = lossf(m(xb), y[idx]); opt.zero_grad(); loss.backward(); opt.step()
            m.eval(); ps = []
            with torch.no_grad():
                for a in range(0, len(test), 64):
                    idx = test[a:a + 64]; xb = torch.from_numpy(np.asarray(x[idx], dtype=np.float32))
                    ps.append(torch.softmax(m(xb), 1)[:, 1].numpy())
            p = np.concatenate(ps); acc = EV.accept_mask(take_rows(pool.t, test), "eeg", params).astype(bool)
            rec[f"{task}__p"] = p.astype(np.float32); rec[f"{task}__acc"] = acc
            rec[f"{task}__label"] = pool.t["label"][test].astype(np.int8)
            rec[f"{task}__subject"] = pool.t["subject"][test].astype(np.int16)
            rec[f"{task}__session"] = pool.t["original_session"][test].astype(np.int8)
            rec[f"{task}__trial"] = pool.t["trial_ordinal"][test].astype(np.int16)
            ba = EV.all_trial_ba(pool.t["label"][test], p - .5, acc)
            oldp = old[f"{task}__S3-A-V5__p"]; olda = old[f"{task}__S3-A-V5__acc"].astype(bool)
            ba_old = EV.all_trial_ba(pool.t["label"][test], oldp - .5, olda)
            meta["tasks"][task] = {"epochs": epochs, "candidate": cand, "seed": seed, "n": int(len(test)), "ba": float(ba), "old30_ba": float(ba_old)}
            checks.append({"outer": outer, "task": task, "epochs": epochs, "ba": float(ba), "old30_ba": float(ba_old), "n": int(len(test))})
        np.savez_compressed(fp, **rec)
        meta["seconds"] = time.perf_counter() - t0
        (OUT / f"s{outer:02d}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(f"s{outer:02d} {meta['seconds']:.1f}s", flush=True)
    (OUT / "对比.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ALL DONE", flush=True)


if __name__ == "__main__": main()