"""SPIKE-E2：S3 前端 + SNN/ANN 双胞胎，s01 小试跑（CPU）。"""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "results/SNN2_正式_20261030/cache/npy"
OUT = ROOT / "results/SPIKE_E2_20261108"
T = 4
H_LIST = [32, 64]
LAMBDAS = [0.0, 1e-4, 1e-3, 1e-2]


class Front(nn.Module):
    """S3 的空间 1×1 + 因果 FIR；4 段均值得到 (B,4,2M)。"""
    def __init__(self, cin=30, M=8, K=50):
        super().__init__()
        self.M, self.K = M, K
        self.spatial = nn.Linear(cin, M, bias=False)
        self.fir = nn.Conv1d(M, 2 * M, K, groups=M, bias=True, padding=K - 1)
        self.g = nn.Parameter(torch.ones(4 * M))

    def forward(self, x):  # x: (B,30,1000)
        y = self.spatial(x.transpose(1, 2)).transpose(1, 2)  # B,M,T
        u = self.fir(y)[..., :x.shape[-1]]  # B,2M,1000
        onoff = torch.cat([u, -u], dim=1)  # B,4M,1000，与 S3/V5 的 ON/OFF 一致
        s = torch.relu(self.g.reshape(1, -1, 1) * onoff)
        seg = s.reshape(s.shape[0], 4 * self.M, T, s.shape[-1] // T).mean(-1)  # B,4M,T
        return torch.log1p(seg.transpose(1, 2))  # B,T,4M


class ANN(nn.Module):
    def __init__(self, cin, M, K, H):
        super().__init__()
        self.front = Front(cin, M, K)
        self.fc1 = nn.Linear(T * 4 * M, H)
        self.out = nn.Linear(H, 2)

    def forward(self, x):
        z = self.front(x).reshape(x.shape[0], -1)
        return self.out(torch.relu(self.fc1(z)))


class SNN(nn.Module):
    def __init__(self, cin, M, K, H):
        super().__init__()
        self.front = Front(cin, M, K)
        self.enc = nn.Linear(4 * M, H)
        self.ifc = nn.Linear(H, H)
        self.out = nn.Linear(H, 2)
        nn.init.normal_(self.enc.weight, std=1.0)
        nn.init.zeros_(self.enc.bias)

    def forward(self, x, return_spikes=False):
        z = self.front(x)  # B,T,C
        B = x.shape[0]
        v = torch.zeros(B, self.ifc.out_features, device=x.device)
        enc_all, if_all = [], []
        for t in range(T):
            a = self.enc(z[:, t])
            hard = (a >= 1).float()
            se = hard.detach() + a - a.detach()  # 前向二值，反向直通
            v = v + self.ifc(se)
            hard_i = (v >= 1).float()
            si = hard_i.detach() + v - v.detach()  # IF 也直通
            v = v - hard_i  # 软复位、每步最多 1 次
            enc_all.append(se); if_all.append(si)
        enc = torch.stack(enc_all, 1); ifs = torch.stack(if_all, 1)  # B,T,H
        logits = self.out(ifs.sum(1))
        if return_spikes:
            return logits, enc, ifs, v
        return logits


def read_cache():
    t = {k: np.load(CACHE / f"t__{k}.npy") for k in ("label", "subject", "original_session")}
    x = np.load(CACHE / "x__eeg.npy", mmap_mode="r")
    return x, t


def rows_t1(t, outer):
    tr = np.flatnonzero(t["subject"] != outer)
    te = np.flatnonzero(t["subject"] == outer)
    return tr, te


def rows_t2(t, outer):
    tr = np.flatnonzero((t["subject"] == outer) & np.isin(t["original_session"], [2, 4]))
    te = np.flatnonzero((t["subject"] == outer) & (t["original_session"] == 6))
    return tr, te


def inner_rows(t, task, outer, tr):
    if task == "T1":
        subs = sorted(set(int(t["subject"][i]) for i in tr))
        out = []
        for g in np.array_split(np.array(subs), 4):
            va = tr[np.isin(t["subject"][tr], g)]
            trn = tr[~np.isin(t["subject"][tr], g)]
            out.append((trn, va))
        return out
    d2 = np.flatnonzero((t["subject"] == outer) & (t["original_session"] == 2))
    d4 = np.flatnonzero((t["subject"] == outer) & (t["original_session"] == 4))
    return [(d2, d4), (d4, d2)]


def seed(task, outer, idx):
    task_id = 1 if task == "T1" else 2
    return 20261015 + 10 ** 7 * 27 + 10 ** 5 * task_id + 1000 * outer + 10 * idx


def ba(y, p):
    pred = (p > .5).astype(int)
    return float(np.mean([(pred[y == k] == k).mean() for k in (0, 1)]))


def train_model(model, x, t, tr, epochs, lmbda=0.0, is_snn=False, seedv=0):
    torch.manual_seed(seedv); np.random.seed(seedv)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    lossf = nn.CrossEntropyLoss()
    y = torch.from_numpy(t["label"][tr].astype(np.int64))
    n = len(tr); bs = 32
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n)
        for a in range(0, n, bs):
            idx = perm[a:a + bs]
            xb = torch.from_numpy(np.asarray(x[tr[idx.numpy()]], dtype=np.float32))
            if is_snn:
                logits, enc, ifs, _ = model(xb, True)
                loss = lossf(logits, y[idx])
                loss = loss + lmbda * (enc.mean() + ifs.mean())
            else:
                loss = lossf(model(xb), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def predict(model, x, rows, is_snn=False):
    model.eval(); ps = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            idx = rows[i:i + 64]
            xb = torch.from_numpy(np.asarray(x[idx], dtype=np.float32))
            logits = model(xb)
            ps.append(torch.softmax(logits, 1)[:, 1].numpy())
    return np.concatenate(ps) if ps else np.zeros(0)


def activity(model, x, rows):
    """返回编码/IF 累计脉冲数与每步平均发放率。"""
    model.eval(); enc_n = if_n = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            idx = rows[i:i + 64]; xb = torch.from_numpy(np.asarray(x[idx], dtype=np.float32))
            _, enc, ifs, _ = model(xb, True)
            enc_n += float(enc.sum()); if_n += float(ifs.sum()); n += len(idx)
    return enc_n, if_n, n


def make(task, outer, tr, H, M, K, lmbda, epochs, seedv, is_snn):
    m = SNN(30, M, K, H) if is_snn else ANN(30, M, K, H)
    return m


def select_and_run(task, outer, x, t, cfg, epochs, do_export=False):
    tr, te = rows_t1(t, outer) if task == "T1" else rows_t2(t, outer)
    inner = inner_rows(t, task, outer, tr)
    H_scores = {}
    for H in H_LIST:
        scores = []
        for j, (itr, iva) in enumerate(inner):
            m = ANN(30, cfg["M"], cfg["K"], H)
            train_model(m, x, t, itr, epochs, 0.0, False, seed(task, outer, j))
            p = predict(m, x, iva); scores.append(ba(t["label"][iva], p))
        H_scores[H] = float(np.mean(scores))
    H = max(H_LIST, key=lambda h: (H_scores[h], -h))
    ann_inner = H_scores[H]
    lam = {}
    for lm in LAMBDAS:
        scores = []; acts = []
        for j, (itr, iva) in enumerate(inner):
            m = SNN(30, cfg["M"], cfg["K"], H)
            train_model(m, x, t, itr, epochs, lm, True, seed(task, outer, j))
            p = predict(m, x, iva, True); scores.append(ba(t["label"][iva], p))
            en, ifn, n = activity(m, x, iva); acts.append((en * H + ifn * H) / max(1.0, (4 * cfg["M"] * H + H * H) * T * n))
        lam[lm] = {"ba": float(np.mean(scores)), "syn": float(np.mean(acts))}
    qualified = [lm for lm in LAMBDAS if lam[lm]["ba"] >= ann_inner - .03]
    if qualified:
        selected = min(qualified, key=lambda lm: (lam[lm]["syn"], lm))
        unqualified = False
    else:
        selected = max(LAMBDAS, key=lambda lm: lam[lm]["ba"]); unqualified = True
    # final models
    ann = ANN(30, cfg["M"], cfg["K"], H); train_model(ann, x, t, tr, epochs, 0, False, seed(task, outer, 9))
    p_ann = predict(ann, x, te)
    res = {"task": task, "H": H, "lambda": selected, "unqualified": unqualified,
           "H_scores": H_scores, "lambda_scores": lam, "ann_inner_ba": ann_inner,
           "ann_outer_ba": ba(t["label"][te], p_ann), "n_test": int(len(te))}
    # selected SNN + all lambda exploratory
    snns = {}
    for lm in LAMBDAS:
        m = SNN(30, cfg["M"], cfg["K"], H); train_model(m, x, t, tr, epochs, lm, True, seed(task, outer, 10))
        p = predict(m, x, te, True); en, ifn, n = activity(m, x, te)
        syn = (en * H + ifn * H) / max(1.0, (4 * cfg["M"] * H + H * H) * T * n)
        snns[str(lm)] = {"ba": ba(t["label"][te], p), "syn": syn, "p": p,
                         "enc_rate": en / max(1.0, len(te) * T * H), "if_rate": ifn / max(1.0, len(te) * T * H)}
        if lm == selected: sel_model = m; sel_p = p; sel_en, sel_if = en, ifn
    res["snn_outer_ba"] = snns[str(selected)]["ba"]
    res["snn_outer_syn"] = snns[str(selected)]["syn"]
    res["enc_rate"] = snns[str(selected)]["enc_rate"]; res["if_rate"] = snns[str(selected)]["if_rate"]
    # export selected s01 T2
    if do_export:
        torch.save({"snn": sel_model.state_dict(), "ann": ann.state_dict(), "H": H, "lambda": selected}, OUT / "s01_T2_selected.pt")
        with torch.no_grad():
            xb = torch.from_numpy(np.asarray(x[te], dtype=np.float32))
            logits, enc, ifs, v = sel_model(xb, True)
        np.savez_compressed(OUT / "s01_T2_spikes_scores.npz", enc=enc.numpy(), ifs=ifs.numpy(), v=v.numpy(),
                            logits=logits.numpy(), p=torch.softmax(logits, 1)[:, 1].numpy(), y=t["label"][te])
    res["all_lambda"] = {k: {"ba": v["ba"], "syn": v["syn"]} for k, v in snns.items()}
    res["p_ann"] = p_ann; res["p_snn"] = sel_p; res["y"] = t["label"][te]
    res["subject"] = t["subject"][te]; res["session"] = t["original_session"][te]; res["trial"] = np.arange(len(te))
    res["ann_params"] = int(sum(p.numel() for p in ann.parameters()))
    res["snn_params"] = int(sum(p.numel() for p in sel_model.parameters()))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--tasks", default="T1,T2"); ap.add_argument("--outers", default="1"); a = ap.parse_args()
    torch.set_num_threads(2); OUT.mkdir(parents=True, exist_ok=True)
    x, t = read_cache()
    cfg = json.load(open(ROOT / "results/SNN3_formal_20261104/folds/T1_s01/S3-A_model.json", encoding="utf-8"))["chosen_candidate"]
    folds = OUT / "folds"; folds.mkdir(parents=True, exist_ok=True)
    for outer in [int(v) for v in a.outers.split(",") if v.strip()]:
        for task in a.tasks.split(","):
            fp = folds / f"{task}_s{outer:02d}.json"
            if fp.exists(): print("skip", fp, flush=True); continue
            t0 = time.perf_counter(); r = select_and_run(task, outer, x, t, cfg, a.epochs, (outer == 1 and task == "T2"))
            r["seconds"] = time.perf_counter() - t0; r["outer"] = outer
            np.savez_compressed(folds / f"{task}_s{outer:02d}.npz", p_ann=r.pop("p_ann"), p_snn=r.pop("p_snn"), y=r.pop("y"), subject=r.pop("subject"), session=r.pop("session"), trial=r.pop("trial"))
            fp.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
            print(task, outer, "H", r["H"], "lam", r["lambda"], "ANN", r["ann_outer_ba"], "SNN", r["snn_outer_ba"], "enc_rate", r.get("enc_rate"), "if_rate", r.get("if_rate"), "syn", r.get("snn_outer_syn"), r["seconds"], flush=True)
    print("DONE")


if __name__ == "__main__":
    main()