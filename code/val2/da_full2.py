"""VAL2 决定3：DA 29 折补存逐试次输出（9 路线 + 分支 + V5）。"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P, structures, evaluate as EV
from mlpipe.featuretable import take_rows
from dlpipe import config as CF, evaluate as DE, train as DTR
from snn3pipe import config as C3
import val2.da_fold1 as F
OUT = ROOT / "results/VAL2_20261108/DA补跑"


class V5(nn.Module):
    def __init__(self, C=30, T=1000, M=8, G=10, K=50):
        super().__init__(); self.C, self.T, self.M, self.G, self.K = C, T, M, G, K
        self.spatial = nn.Linear(C, M, bias=False)
        self.fir = nn.Conv1d(M, 2 * M, K, groups=M, bias=True, padding=K - 1)
        self.g = nn.Parameter(torch.ones(4 * M))
        self.out = nn.Linear(4 * M * G, 2)

    def forward(self, x):
        y = self.spatial(x.transpose(1, 2)).transpose(1, 2)
        u = self.fir(y)[..., :self.T]
        s = torch.relu(self.g.reshape(1, -1, 1) * torch.cat([u, -u], 1))
        seg = s.reshape(s.shape[0], 4 * self.M, self.G, self.T // self.G).mean(-1)
        return self.out(torch.log1p(seg.reshape(s.shape[0], -1)))


def pred_trad(pool, sid, task, outer):
    st = [x for x in structures.load_structures()[0] if x["id"] == sid][0]
    dev, test = F.rows(pool, task, outer)
    fit = EV.Fitted(st, params).fit(take_rows(pool.t, dev))
    pr = fit.predict(take_rows(pool.t, test))
    return pr["score"], pr["accepted"].astype(bool), take_rows(pool.t, test)


def pred_v5(pool, task, outer, cfg, epochs=30):
    dev, test = F.rows(pool, task, outer)
    tab = take_rows(pool.t, dev); y = torch.from_numpy(tab["label"].astype(np.int64))
    m = V5(30, 1000, cfg["M"], cfg["G"], cfg["K"])
    torch.set_num_threads(2); torch.manual_seed(C3.fit_seed("S3-A", task, outer, int(cfg["index"]), 0) + 5)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3); lossf = nn.CrossEntropyLoss(); n = len(tab["label"])
    x = pool.x["eeg"]
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n)
        for a in range(0, n, 32):
            idx = perm[a:a + 32]
            xb = torch.from_numpy(np.asarray(x[dev[idx.numpy()]], dtype=np.float32))
            loss = lossf(m(xb), y[idx]); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); p = []
    with torch.no_grad():
        for a in range(0, len(test), 64):
            idx = test[a:a + 64]; xb = torch.from_numpy(np.asarray(x[idx], dtype=np.float32))
            p.append(torch.softmax(m(xb), 1)[:, 1].numpy())
    out = np.concatenate(p); acc = EV.accept_mask(take_rows(pool.t, test), "eeg", params).astype(bool)
    return out, acc


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    F.params = P.load_params(); F.dlp, F.a1 = CF.load_dl_params(), CF.load_a1_params(); global params; params = F.params
    z = np.load(ROOT / "results/VAL2_20261108/DA折1/pool.npz"); pool = DE.Pool.__new__(DE.Pool)
    pool.t = {k[3:]: z[k] for k in z.files if k.startswith("t__")}; pool.x = {k[3:]: z[k] for k in z.files if k.startswith("x__")}
    pool.subjects = sorted(int(s) for s in np.unique(pool.t["subject"])); DTR.setup_device(2)
    for outer in range(1, 30):
        fp = OUT / f"s{outer:02d}.npz"
        if fp.exists(): continue
        t0 = time.perf_counter(); rec = {}
        for task in ["T1", "T2"]:
            dev, test = F.rows(pool, task, outer); tab = take_rows(pool.t, test)
            rec[f"{task}__label"] = tab["label"].astype(np.int8)
            rec[f"{task}__subject"] = tab["subject"].astype(np.int16)
            rec[f"{task}__session"] = tab["original_session"].astype(np.int8)
            rec[f"{task}__trial"] = tab["trial_ordinal"].astype(np.int16)
            def put(name, p, acc):
                rec[f"{task}__{name}__p"] = np.asarray(p, dtype=np.float32)
                rec[f"{task}__{name}__acc"] = np.asarray(acc, dtype=bool)
            for sid in ["A-E1-LDA", "B-N1-LDA", "C-E1-N3-DEC-LDA"]:
                p, acc, _ = pred_trad(pool, sid, task, outer); put(sid, p, acc)
            branches = {}
            for sid in ["R1-A", "R1-B", "R2-B"]:
                p, sec = F.deep_branch(pool, sid, task, dev, test, F.load_dl(sid, task, outer), outer)
                acc = EV.accept_mask(tab, CF.need(sid), params).astype(bool); put(sid, p, acc); branches[sid] = (p, acc)
            put("R1-C-DEC", .5 * (branches["R1-A"][0] + branches["R1-B"][0]), branches["R1-A"][1] & branches["R1-B"][1])
            for arm in ["S3-A", "S3-B"]:
                p, sec = F.snn_branch(pool, arm, task, dev, test, F.load_snn(arm, task, outer), outer)
                acc = EV.accept_mask(tab, C3.NEED[arm], params).astype(bool); put(arm, p, acc); branches[arm] = (p, acc)
            put("S3-C-DEC", .5 * (branches["S3-A"][0] + branches["S3-B"][0]), branches["S3-A"][1] & branches["S3-B"][1])
            cfg = F.load_snn("S3-A", task, outer)["chosen_candidate"]
            p, acc = pred_v5(pool, task, outer, cfg, 30); put("S3-A-V5", p, acc)
        np.savez_compressed(fp, **rec)
        meta = {"outer": outer, "seconds": time.perf_counter() - t0, "files": list(rec)}
        (OUT / f"s{outer:02d}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"s{outer:02d} {meta['seconds']:.1f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__": main()