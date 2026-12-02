"""L1-ITEM4-S3：内层分支概率 + M0–M4 融合（断点单元级）。"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P, data_io, featuretable, structures, evaluate as EV
from mlpipe.featuretable import take_rows, concat_tables
from dlpipe import config as CF, evaluate as DE, train as DTR
from snn3pipe import config as C3, inputs as IN, train as STR
import run_dl
import run_snn3

OUT = ROOT / "交接输出/2026-11-06_第一层分析/第4项/第3步"
CK = OUT / "checkpoints"
DEEP_CACHE = ROOT / "results/DL_正式_R1R2_20261016_01/cache"
SNN_CACHE = ROOT / "results/SNN2_正式_20261030/cache"
DEEP_FOLDS = ROOT / "results/DL_正式_R1R2_20261016_01/folds"
SNN_FOLDS = ROOT / "results/SNN3_formal_20261104/folds"
ABC_TRIALS = ROOT / "results/ABC_正式_20261014_01/trials"
ABC_MODELS = ROOT / "results/ABC_正式_20261014_01/models"


def ensure(): CK.mkdir(parents=True, exist_ok=True)


def ckpath(stage, task, outer, branch, inner):
    return CK / stage / f"{task}_s{outer:02d}" / f"{branch}_i{inner}.npz"


def save_unit(path, p, y, acc, subjects, sessions, trials):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, p=np.asarray(p, dtype=np.float32), y=np.asarray(y, dtype=np.int8),
                        acc=np.asarray(acc, dtype=np.int8), subject=np.asarray(subjects, dtype=np.int16),
                        session=np.asarray(sessions, dtype=np.int16), trial=np.asarray(trials, dtype=np.int16))
    path.with_suffix(".done").write_text("1", encoding="utf-8")


def load_unit(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def trial_keys(tab):
    return tab["subject"], tab["original_session"], tab["trial_ordinal"]


def inner_splits(pool, task, outer, params):
    return DE.inner_splits(pool, task, outer, None, params)


# ---------------- deep ----------------
def deep_unit(struct, task, outer, ii, tr_rows, va_rows, params, dlp, a1, cfg, pool):
    m = json.load(open(DEEP_FOLDS / f"{task}_s{outer:02d}" / f"{struct}_model.json", encoding="utf-8"))
    idx = int(m["chosen_candidate"]["index"])
    epochs = int(m["chosen_epochs"])
    cands = CF.candidates(dlp, a1, struct)
    cand = [c for c in cands if int(c["index"]) == idx][0]
    kind = CF.device_kind(struct)
    device = torch.device(kind)
    if kind == "cuda":
        DTR.setup_device(cpu_threads=1)
    else:
        DTR.setup_device(cpu_threads=2)
    Xtr, ytr, (Xva,), _, _ = DE.prepare(pool, struct, tr_rows, [va_rows], params, device)
    seed = CF.fit_seed(struct, task, outer, idx, ii)
    model, rec, _ = DTR.fit(struct, cand, cfg, Xtr, ytr, seed, epochs, dlp["training"], device)
    p = DTR.predict_proba(model, Xva)
    p = p.detach().cpu().numpy() if hasattr(p, "detach") else np.asarray(p)
    tab = take_rows(pool.t, va_rows)
    acc = EV.accept_mask(tab, CF.need(struct), params)
    return p, tab["label"], acc, tab["subject"], tab["original_session"], tab["trial_ordinal"], rec


def run_deep(task, outer, struct, params, dlp, a1, cfg, pool):
    splits = inner_splits(pool, task, outer, params)
    for ii, tr_rows, va_rows, how in splits:
        path = ckpath("deep", task, outer, struct, ii)
        if path.exists(): continue
        t0 = time.perf_counter()
        p, y, acc, sub, ses, tri, rec = deep_unit(struct, task, outer, ii, tr_rows, va_rows, params, dlp, a1, cfg, pool)
        save_unit(path, p, y, acc, sub, ses, tri)
        print(f"deep {struct} {task}_s{outer:02d} i{ii} {time.perf_counter()-t0:.0f}s", flush=True)


# ---------------- SNN ----------------
def snn_unit(arm, task, outer, ii, tr_rows, va_rows, params, pool, budget):
    torch.set_num_threads(1)
    m = json.load(open(SNN_FOLDS / f"{task}_s{outer:02d}" / f"{arm}_model.json", encoding="utf-8"))
    idx = int(m["chosen_candidate"]["index"])
    epochs = int(m["chosen_epochs"])
    cand = [c for c in C3.candidates(arm) if int(c["index"]) == idx][0]
    d = IN.prepare(pool, arm, tr_rows, [va_rows], params)
    seed = C3.fit_seed(arm, task, outer, idx, ii)
    model, rec, _ = STR.fit(arm, cand, d["train"], d["ytr"], seed, epochs)
    ev = d["evals"][0]
    p, _ = STR.infer(model, ev)
    tab = take_rows(pool.t, va_rows)
    acc = EV.accept_mask(tab, C3.NEED[arm], params)
    return p, tab["label"], acc, tab["subject"], tab["original_session"], tab["trial_ordinal"], rec


def run_snn(task, outer, arm, params, pool, budget):
    splits = inner_splits(pool, task, outer, params)
    for ii, tr_rows, va_rows, how in splits:
        path = ckpath("snn", task, outer, arm, ii)
        if path.exists(): continue
        t0 = time.perf_counter()
        p, y, acc, sub, ses, tri, rec = snn_unit(arm, task, outer, ii, tr_rows, va_rows, params, pool, budget)
        save_unit(path, p, y, acc, sub, ses, tri)
        print(f"snn {arm} {task}_s{outer:02d} i{ii} {time.perf_counter()-t0:.0f}s", flush=True)


# ---------------- traditional ----------------
_TABLES = None

def tables(params, chmap):
    global _TABLES
    if _TABLES is None:
        _TABLES = {}
        for s in range(1, 30):
            sess = data_io.load_subject(params["data"]["raw_root"], s, params)
            _TABLES[s], _ = featuretable.build_subject_table(sess, params, chmap)
    return _TABLES


def trad_unit(struct, task, outer, ii, tr_rows, va_rows, params, tab):
    st = [x for x in structures.load_structures()[0] if x["id"] == struct][0]
    if task == "T1":
        fit = EV.Fitted(st, params).fit(tr_rows)
        va = va_rows
    else:
        # tr_rows/va_rows already session tables in caller
        fit = EV.Fitted(st, params).fit(tr_rows)
        va = va_rows
    pr = fit.predict(va)
    p = 1.0 / (1.0 + np.exp(-np.asarray(pr["score"], dtype=float)))
    p[~pr["accepted"]] = 0.5
    return p, va["label"], pr["accepted"], va["subject"], va["original_session"], va["trial_ordinal"]


def run_trad(task, outer, struct, params, chmap):
    tabs = tables(params, chmap)
    if task == "T1":
        tr = concat_tables([tabs[s] for s in range(1, 30) if s != outer])
        splits = []
        subs = np.unique(tr["subject"])
        for gi, g in enumerate(np.split(subs, 4), 1):
            splits.append((gi, take_rows(tr, np.flatnonzero(~np.isin(tr["subject"], g))),
                           take_rows(tr, np.flatnonzero(np.isin(tr["subject"], g)))))
    else:
        dev = take_rows(tabs[outer], np.flatnonzero(np.isin(tabs[outer]["original_session"], params["splits"]["T2_outer"]["development_original_sessions"])))
        a, b = params["splits"]["T2_outer"]["development_original_sessions"]
        splits = [(1, take_rows(dev, np.flatnonzero(dev["original_session"] == a)), take_rows(dev, np.flatnonzero(dev["original_session"] == b))),
                  (2, take_rows(dev, np.flatnonzero(dev["original_session"] == b)), take_rows(dev, np.flatnonzero(dev["original_session"] == a)))]
    for ii, tr_rows, va_rows in splits:
        path = ckpath("trad", task, outer, struct, ii)
        if path.exists(): continue
        p, y, acc, sub, ses, tri = trad_unit(struct, task, outer, ii, tr_rows, va_rows, params, None)
        save_unit(path, p, y, acc, sub, ses, tri)


# ---------------- fusion ----------------
def logit(p): return np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def ba_sub(y, p, acc, sub):
    vals = []
    for s in np.unique(sub):
        m = sub == s
        vals.append(EV.all_trial_ba(y[m], p[m] - 0.5, acc[m]))
    return float(np.mean(vals)), np.array(vals)


def fit_temp(p, y, acc):
    z = logit(p[acc]); yy = y[acc].astype(float)
    def nll(t):
        q = sig(z / max(float(t), 1e-3))
        return -np.mean(yy * np.log(np.clip(q, 1e-12, 1)) + (1 - yy) * np.log(np.clip(1 - q, 1e-12, 1)))
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    return float(r.x)


def load_branch(stage, task, outer, branch):
    ps, ys, accs, subs = [], [], [], []
    d = CK / stage / f"{task}_s{outer:02d}"
    for f in sorted(d.glob(f"{branch}_i*.npz")) if d.exists() else []:
        z = np.load(f); ps.append(z["p"]); ys.append(z["y"]); accs.append(z["acc"]); subs.append(z["subject"])
    if not ps: raise FileNotFoundError(d)
    return np.concatenate(ps), np.concatenate(ys), np.concatenate(accs), np.concatenate(subs)


def select_w(pA, pB, y, acc):
    best = None
    for w in np.arange(0, 1.0001, 0.1):
        p = w * pA + (1 - w) * pB
        ba, _ = ba_sub(y, p, acc, np.zeros(len(y), dtype=int))
        if best is None or ba > best[0] + 1e-12 or (abs(ba - best[0]) <= 1e-12 and abs(w - .5) < abs(best[1] - .5)):
            best = (ba, float(w))
    return best[1]


def select_temp_branches(pA, pB, y, acc):
    return fit_temp(pA, y, acc), fit_temp(pB, y, acc)


def apply_rule(rule, pA, pB, y, acc, w=None, tA=None, tB=None, dist0=False):
    if rule == "M0": p = sig((logit(pA) + logit(pB)) / 2) if dist0 else (pA + pB) / 2
    elif rule == "M1": p = sig(logit(pA) + logit(pB))
    elif rule == "M2": p = w * pA + (1 - w) * pB
    else:
        pA2, pB2 = sig(logit(pA) / tA), sig(logit(pB) / tB)
        p = (pA2 + pB2) / 2 if rule == "M3" else w * pA2 + (1 - w) * pB2
    return p


def evaluate_fold(route, stage, task, outer):
    if route == "traditional":
        branchA, branchB, testA, testB, testC = "A-E1-LDA", "B-N3-LDA", "A-E1-LDA", "B-N3-LDA", "C-E1-N3-DEC-LDA"
        stage = "trad"
    elif route == "deep":
        branchA, branchB, testA, testB, testC = "R1-A", "R1-B", "R1-A", "R1-B", "R1-C-DEC"
    else:
        branchA, branchB, testA, testB, testC = "S3-A", "S3-B", "S3-A", "S3-B", "S3-C-DEC"
    pA, y, accA, sub = load_branch(stage, task, outer, branchA)
    pB, y2, accB, _ = load_branch(stage, task, outer, branchB)
    assert np.array_equal(y, y2)
    acc = accA & accB
    # test branch probs
    import pandas as pd
    def read_test(path):
        df = pd.read_csv(path, encoding="utf-8-sig")
        return df
    if route == "traditional":
        c = read_test(ABC_TRIALS / f"{task}_{testC}.csv"); c = c[c.outer_fold == outer]
        ta = sig(c.distance_eeg.to_numpy()); tb = sig(c.distance_nirs.to_numpy())
    elif route == "deep":
        a = read_test(DEEP_FOLDS / f"{task}_s{outer:02d}" / f"{testA}_trials.csv")
        b = read_test(DEEP_FOLDS / f"{task}_s{outer:02d}" / f"{testB}_trials.csv")
        c = read_test(DEEP_FOLDS / f"{task}_s{outer:02d}" / f"{testC}_trials.csv")
        ta = a.p_MA.to_numpy(); tb = b.p_MA.to_numpy()
    else:
        a = read_test(SNN_FOLDS / f"{task}_s{outer:02d}" / f"{testA}_trials.csv")
        b = read_test(SNN_FOLDS / f"{task}_s{outer:02d}" / f"{testB}_trials.csv")
        c = read_test(SNN_FOLDS / f"{task}_s{outer:02d}" / f"{testC}_trials.csv")
        ta = a.p_MA.to_numpy(); tb = b.p_MA.to_numpy()
    yt = c.label.to_numpy(); acct = c.accepted.to_numpy().astype(bool); subt = c.subject.to_numpy()
    w = select_w(pA, pB, y, acc)
    tA, tB = select_temp_branches(pA, pB, y, acc)
    res = {}
    baA, valsA = ba_sub(yt, ta, acct, subt)
    baB, valsB = ba_sub(yt, tb, acct, subt)
    res["branchA_ba"] = baA
    res["branchB_ba"] = baB
    res["branchA_vals"] = valsA.tolist()
    res["branchB_vals"] = valsB.tolist()
    for rule in ("M0", "M1", "M2", "M3", "M4"):
        pv = apply_rule(rule, pA, pB, y, acc, w=w, tA=tA, tB=tB, dist0=(route == "traditional"))
        pt = apply_rule(rule, ta, tb, yt, acct, w=w, tA=tA, tB=tB, dist0=(route == "traditional"))
        ba, vals = ba_sub(yt, pt, acct, subt)
        res[rule] = {"ba": ba, "vals": vals.tolist(), "w": w if rule in ("M2", "M4") else None,
                     "tA": tA if rule in ("M3", "M4") else None, "tB": tB if rule in ("M3", "M4") else None}
    # baseline check
    vals = np.zeros(len(yt)); 
    p0 = apply_rule("M0", ta, tb, yt, acct, dist0=(route == "traditional"))
    for s in np.unique(subt):
        m = subt == s
        vals[subt == s] = EV.all_trial_ba(yt[m], p0[m] - .5, acct[m])
    base_ba = float(vals.mean())
    res["M0_saved_dec_ba"] = base_ba
    return {"task": task, "outer": outer, "route": route, "ba": res, "w": w, "tA": tA, "tB": tB,
            "inner_ba_A": ba_sub(y, pA, acc, np.zeros(len(y))) [0], "inner_ba_B": ba_sub(y, pB, acc, np.zeros(len(y)))[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "fold"], required=True)
    ap.add_argument("--stage", choices=["trad", "snn", "deep"], required=True)
    ap.add_argument("--task", choices=["T1", "T2"], required=True)
    ap.add_argument("--outer", type=int, required=True)
    ap.add_argument("--route", choices=["traditional", "deep", "snn"], default=None)
    a = ap.parse_args()
    ensure()
    params = P.load_params()
    if a.mode == "train":
        if a.stage == "trad":
            chmap = data_io.load_channel_map()
            run_trad(a.task, a.outer, "A-E1-LDA", params, chmap)
            run_trad(a.task, a.outer, "B-N3-LDA", params, chmap)
        elif a.stage == "deep":
            dlp, aa = CF.load_dl_params(), CF.load_a1_params(); cfg = CF.net_cfg(dlp, aa)
            pool = run_dl.load_pool(DEEP_CACHE)
            for struct in ("R1-A", "R1-B"):
                run_deep(a.task, a.outer, struct, params, dlp, aa, cfg, pool)
        else:
            budget = json.load(open(ROOT / "results/SNN3_formal_20261104/summary.json", encoding="utf-8"))["budget"]
            pool = run_snn3.load_pool(SNN_CACHE)
            for arm in ("S3-A", "S3-B"):
                run_snn(a.task, a.outer, arm, params, pool, budget)
    else:
        print(json.dumps(evaluate_fold(a.route, a.stage, a.task, a.outer), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()