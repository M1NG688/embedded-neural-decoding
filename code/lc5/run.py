"""L1-ITEM5-LC：学习曲线驱动（逐单元断点续跑；深度/SNN 需显式 --allow-heavy）。"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P, data_io, featuretable, structures, evaluate as EV
from mlpipe.featuretable import take_rows, concat_tables
from dlpipe import config as CF, evaluate as DE, train as DTR
from snn3pipe import config as C3, inputs as IN, train as STR
import torch
import run_dl
import run_snn3

OUT = ROOT / "results/LC5_学习曲线_20261107"
UNITS = OUT / "units"
DEEP_CACHE = ROOT / "results/DL_正式_R1R2_20261016_01/cache"
SNN_CACHE = ROOT / "results/SNN2_正式_20261030/cache"
DEEP_FOLDS = ROOT / "results/DL_正式_R1R2_20261016_01/folds"
SNN_FOLDS = ROOT / "results/SNN3_formal_20261104/folds"


def ensure():
    UNITS.mkdir(parents=True, exist_ok=True)


def unit_path(route, curve, level, rep, outer, control=False):
    suffix = "_ctrl" if control else ""
    return UNITS / f"curve{curve}_level{level}_rep{rep}_s{outer:02d}_{route}{suffix}.json"


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, path)


# ---------------- 抽样行 ----------------
def target_pairs():
    return [(s, p) for s in (2, 4) for p in range(1, 11)]


def mask_rows(tab, subjects=None, pairs=None):
    m = np.zeros(len(tab["label"]), dtype=bool)
    for s in subjects or []:
        m |= tab["subject"] == s
    for ses, pid in pairs or []:
        m |= (tab["subject"] == tab["subject"][0]) & (tab["original_session"] == ses) & (tab["pair_id"] == pid)
    return np.flatnonzero(m)


def pair_rows(tab, pairs):
    m = np.zeros(len(tab["label"]), dtype=bool)
    for ses, pid in pairs:
        m |= (tab["original_session"] == ses) & (tab["pair_id"] == pid)
    return np.flatnonzero(m)


def pool_pair_rows(pool, outer, pairs):
    m = np.zeros(len(pool.t["label"]), dtype=bool)
    for ses, pid in pairs:
        m |= (pool.t["subject"] == outer) & (pool.t["original_session"] == ses) & (pool.t["pair_id"] == pid)
    return np.flatnonzero(m)


def subset_for_outer(outer, rec, tables):
    if rec["curve"] == 1:
        return [tables[s] for s in rec["subjects"]]
    if rec["curve"] == 2:
        return [take_rows(tables[outer], pair_rows(tables[outer], rec["pairs"]))]
    parts = [tables[s] for s in rec["subjects"]]
    if rec["pairs"]:
        parts.append(take_rows(tables[outer], pair_rows(tables[outer], rec["pairs"])))
    return parts


# ---------------- 传统 ----------------
_T = None

def tables(params, chmap):
    global _T
    if _T is None:
        _T = {}
        for s in range(1, 30):
            sess = data_io.load_subject(params["data"]["raw_root"], s, params)
            _T[s], _ = featuretable.build_subject_table(sess, params, chmap)
    return _T


def run_trad(rec, params, chmap):
    tabs = tables(params, chmap)
    train = concat_tables(subset_for_outer(rec["outer_subject"], rec, tabs))
    test = take_rows(tabs[rec["outer_subject"]], np.flatnonzero(tabs[rec["outer_subject"]]["original_session"] == 6))
    st = [x for x in structures.load_structures()[0] if x["id"] == "A-E1-LDA"][0]
    fit = EV.Fitted(st, params).fit(train)
    pr = fit.predict(test)
    ba = EV.all_trial_ba(test["label"], pr["score"], pr["accepted"])
    return {"route": "trad", "task": "T1/T2", "curve": rec["curve"], "level": rec["level"], "repeat": rec["repeat"],
            "outer_subject": rec["outer_subject"], "seed": rec["seed"], "train_trials": int(len(train["label"])),
            "test_trials": int(len(test["label"])), "seg6_BA": float(ba), "epochs": None}


# ---------------- 深度/SNN 配置 ----------------
def deep_cfg(task, outer):
    p = DEEP_FOLDS / f"{task}_s{outer:02d}" / "R1-A_model.json"
    m = json.load(open(p, encoding="utf-8"))
    return m


def snn_cfg(task, outer):
    p = SNN_FOLDS / f"{task}_s{outer:02d}" / "S3-A_model.json"
    return json.load(open(p, encoding="utf-8"))


def cfg_task(rec):
    return "T2" if rec["curve"] == 2 else "T1"


# ---------------- 深度 ----------------
def run_deep(rec, params, dlp, a1, pool):
    outer = rec["outer_subject"]; task = cfg_task(rec)
    m = deep_cfg(task, outer)
    idx = int(m["chosen_candidate"]["index"])
    cands = CF.candidates(dlp, a1, "R1-A"); cand = [c for c in cands if int(c["index"]) == idx][0]
    n_orig = int(m["final_fit"]["n_train"]); epochs_orig = int(m["chosen_epochs"])
    if task == "T1":
        train_rows = np.array([r for r in range(len(pool.t["label"])) if int(pool.t["subject"][r]) in set(rec["subjects"])])
    else:
        train_rows = pool_pair_rows(pool, outer, rec["pairs"])
    # mixed curve 3: pool table includes all; add target pairs
    if rec["curve"] == 3:
        mrows = pool_pair_rows(pool, outer, rec["pairs"])
        train_rows = np.union1d(train_rows, mrows)
    train_rows = np.array([r for r in train_rows if not (int(pool.t["subject"][r]) == outer and int(pool.t["original_session"][r]) == 6)])  # 只排除目标段6
    test_rows = np.flatnonzero((pool.t["subject"] == outer) & (pool.t["original_session"] == 6))
    n_sub = len(train_rows)
    epochs = epochs_orig if rec.get("control_epochs") else int(math.ceil(epochs_orig * n_orig / max(n_sub, 1)))
    device = torch.device(CF.device_kind("R1-A")); DTR.setup_device(cpu_threads=1 if device.type == "cuda" else 2)
    cfg = CF.net_cfg(dlp, a1)
    Xtr, ytr, (Xte,), _, _ = DE.prepare(pool, "R1-A", train_rows, [test_rows], params, device)
    seed = int(m["final_fit"]["seed"])
    model, _, _ = DTR.fit("R1-A", cand, cfg, Xtr, ytr, seed, epochs, dlp["training"], device)
    p = DTR.predict_proba(model, Xte); p = p.detach().cpu().numpy() if hasattr(p, "detach") else np.asarray(p)
    tab = take_rows(pool.t, test_rows); acc = EV.accept_mask(tab, "eeg", params)
    ba = EV.all_trial_ba(tab["label"], p - .5, acc)
    return {"route": "deep", "curve": rec["curve"], "level": rec["level"], "repeat": rec["repeat"], "outer_subject": outer,
            "seed": rec["seed"], "train_trials": int(n_sub), "test_trials": int(len(test_rows)), "epochs": int(epochs),
            "epochs_orig": epochs_orig, "seg6_BA": float(ba)}


# ---------------- SNN ----------------
def run_snn(rec, params, pool, budget):
    outer = rec["outer_subject"]; task = cfg_task(rec)
    m = snn_cfg(task, outer); idx = int(m["chosen_candidate"]["index"])
    cand = [c for c in C3.candidates("S3-A") if int(c["index"]) == idx][0]
    n_orig = int(m["final_fit"]["n_train"]); epochs_orig = int(m["chosen_epochs"])
    if task == "T1":
        train_rows = np.array([r for r in range(len(pool.t["label"])) if int(pool.t["subject"][r]) in set(rec["subjects"])])
    else:
        train_rows = pool_pair_rows(pool, outer, rec["pairs"])
    if rec["curve"] == 3:
        mrows = pool_pair_rows(pool, outer, rec["pairs"])
        train_rows = np.union1d(train_rows, mrows)
    train_rows = np.array([r for r in train_rows if not (int(pool.t["subject"][r]) == outer and int(pool.t["original_session"][r]) == 6)])  # 只排除目标段6
    test_rows = np.flatnonzero((pool.t["subject"] == outer) & (pool.t["original_session"] == 6))
    n_sub = len(train_rows)
    epochs = epochs_orig if rec.get("control_epochs") else int(math.ceil(epochs_orig * n_orig / max(n_sub, 1)))
    torch.set_num_threads(1)
    d = IN.prepare(pool, "S3-A", train_rows, [test_rows], params)
    seed = int(m["final_fit"]["seed"])
    model, _, _ = STR.fit("S3-A", cand, d["train"], d["ytr"], seed, epochs)
    p, _ = STR.infer(model, d["evals"][0])
    tab = take_rows(pool.t, test_rows); acc = EV.accept_mask(tab, "eeg", params)
    ba = EV.all_trial_ba(tab["label"], p - .5, acc)
    return {"route": "snn", "curve": rec["curve"], "level": rec["level"], "repeat": rec["repeat"], "outer_subject": outer,
            "seed": rec["seed"], "train_trials": int(n_sub), "test_trials": int(len(test_rows)), "epochs": int(epochs),
            "epochs_orig": epochs_orig, "seg6_BA": float(ba)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="trad")
    ap.add_argument("--curves", default="1,2,3")
    ap.add_argument("--outers", default="1-29")
    ap.add_argument("--levels", default=None, help="逗号分隔的档位；不给则全部")
    ap.add_argument("--repeats", default=None, help="逗号分隔的重复号；不给则全部")
    ap.add_argument("--reuse-c3k0", action="store_true", help="曲线3 k=0 复用曲线1 28人单元，不训练")
    ap.add_argument("--allow-heavy", action="store_true")
    ap.add_argument("--control-epochs", action="store_true")
    a = ap.parse_args()
    ensure()
    params = P.load_params(); chmap = data_io.load_channel_map()
    sampling = json.load(open(OUT / "抽样清单.json", encoding="utf-8"))["folds"]
    curves = {int(x) for x in a.curves.split(",") if x}
    outers = set()
    for part in a.outers.split(","):
        if "-" in part:
            x, y = part.split("-"); outers.update(range(int(x), int(y) + 1))
        else: outers.add(int(part))
    routes = {x.strip() for x in a.routes.split(",") if x.strip()}
    dlp = a1 = deep_pool = snn_pool = None
    if "deep" in routes:
        dlp, a1 = CF.load_dl_params(), CF.load_a1_params(); deep_pool = run_dl.load_pool(DEEP_CACHE)
    if "snn" in routes:
        snn_pool = run_snn3.load_pool(SNN_CACHE); budget = json.load(open(ROOT / "results/SNN3_formal_20261104/summary.json", encoding="utf-8"))["budget"]
    levels = {int(x) for x in a.levels.split(",")} if a.levels else None
    reps = {int(x) for x in a.repeats.split(",")} if a.repeats else None
    for rec in sampling:
        if rec["curve"] not in curves or rec["outer_subject"] not in outers: continue
        if levels is not None and rec["level"] not in levels: continue
        if reps is not None and rec["repeat"] not in reps: continue
        if a.reuse_c3k0 and rec["curve"] == 3 and rec["level"] == 0: continue
        for route in ("trad", "snn", "deep"):
            if route not in routes: continue
            if route in ("deep", "snn") and not a.allow_heavy:
                raise SystemExit("深度/SNN 训练需要 --allow-heavy；第4项未完成前不要启动")
            r = dict(rec)
            if rec["curve"] == 1 and rec["level"] == 7 and a.control_epochs:
                r["control_epochs"] = True
            path = unit_path(route, rec["curve"], rec["level"], rec["repeat"], rec["outer_subject"], bool(r.get("control_epochs")))
            if path.exists(): continue

            t0 = time.perf_counter()
            if route == "trad": res = run_trad(r, params, chmap)
            elif route == "deep": res = run_deep(r, params, dlp, a1, deep_pool)
            else: res = run_snn(r, params, snn_pool, budget)
            res["seconds"] = time.perf_counter() - t0
            save(path, res)
            print(f"{route} c{rec['curve']} L{rec['level']} r{rec['repeat']} s{rec['outer_subject']:02d}: {res['seg6_BA']:.4f} {res['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()