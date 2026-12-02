"""VAL2 阶段0：DA 外层折1，九路线最终重训（不内层选参）。"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P, data_io, structures, evaluate as EV
from mlpipe.featuretable import take_rows
from dlpipe import config as CF, evaluate as DE, train as DTR
from dlpipe import inputs as DI
import torch
from snn3pipe import config as C3, inputs as IN, train as STR
OUT = ROOT / "results/VAL2_20261108/DA折1"
SESS = [1, 3, 5]
DEV_SESS = [1, 3]; TEST_SESS = [5]


def build_pool(params, chmap):
    data = {}
    for s in range(1, 30):
        sess = data_io.load_subject(params["data"]["raw_root"], s, params, sessions=SESS)
        data[s] = DI.build_dl_subject(sess, params, chmap)
    pool = DE.Pool(data)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "pool.npz", **{"t__" + k: v for k, v in pool.t.items()}, **{"x__" + k: v for k, v in pool.x.items()})
    return pool


def load_dl(struct, task, outer=1):
    return json.load(open(ROOT / f"results/DL_正式_R1R2_20261016_01/folds/{task}_s{outer:02d}/{struct}_model.json", encoding="utf-8"))


def load_snn(arm, task, outer=1):
    return json.load(open(ROOT / f"results/SNN3_formal_20261104/folds/{task}_s{outer:02d}/{arm}_model.json", encoding="utf-8"))


def rows(pool, task, outer=1):
    if task == "T1":
        dev = pool.rows([s for s in pool.subjects if s != outer])
        test = pool.rows([outer])
    else:
        dev = pool.rows([outer], DEV_SESS); test = pool.rows([outer], TEST_SESS)
    return dev, test


def ba(pool, test, p, need):
    tab = take_rows(pool.t, test)
    acc = EV.accept_mask(tab, need, params)
    return float(EV.all_trial_ba(tab["label"], p - .5, acc))


def trad(pool, sid, task, outer=1):
    st = [x for x in structures.load_structures()[0] if x["id"] == sid][0]
    dev, test = rows(pool, task, outer)
    fit = EV.Fitted(st, params).fit(take_rows(pool.t, dev))
    pr = fit.predict(take_rows(pool.t, test))
    return float(EV.all_trial_ba(take_rows(pool.t, test)["label"], pr["score"], pr["accepted"]))


def deep_branch(pool, struct, task, dev, test, cfg, outer=1):
    cand = cfg["chosen_candidate"]; epochs = int(cfg["chosen_epochs"])
    device = torch.device("cpu" if struct.startswith("R2") else CF.device_kind(struct))
    t0 = time.perf_counter()
    Xtr, ytr, (Xte,), _, _ = DE.prepare(pool, struct, dev, [test], params, device)
    seed = CF.fit_seed(struct, task, outer, int(cand["index"]), 0)
    model, _, _ = DTR.fit(struct, cand, CF.net_cfg(dlp, a1), Xtr, ytr, seed, epochs, dlp["training"], device)
    p = DTR.predict_proba(model, Xte)
    return p, time.perf_counter() - t0


def snn_branch(pool, arm, task, dev, test, cfg, outer=1):
    cand = cfg["chosen_candidate"]; epochs = int(cfg["chosen_epochs"])
    t0 = time.perf_counter(); torch.set_num_threads(1)
    d = IN.prepare(pool, arm, dev, [test], params)
    seed = C3.fit_seed(arm, task, outer, int(cand["index"]), 0)
    model, _, _ = STR.fit(arm, cand, d["train"], d["ytr"], seed, epochs)
    p, _ = STR.infer(model, d["evals"][0])
    return p, time.perf_counter() - t0


def main():
    global params, dlp, a1
    params = P.load_params(); chmap = data_io.load_channel_map()
    dlp, a1 = CF.load_dl_params(), CF.load_a1_params()
    pfile = OUT / "pool.npz"
    if pfile.exists():
        z = np.load(pfile); pool = DE.Pool.__new__(DE.Pool); pool.t = {k[3:]: z[k] for k in z.files if k.startswith("t__")}; pool.x = {k[3:]: z[k] for k in z.files if k.startswith("x__")}; pool.subjects = sorted(int(s) for s in np.unique(pool.t["subject"]))
    else:
        pool = build_pool(params, chmap)
    DTR.setup_device(2)
    res = []
    for task in ["T1", "T2"]:
        dev, test = rows(pool, task)
        # traditional
        for sid in ["A-E1-LDA", "B-N1-LDA", "C-E1-N3-DEC-LDA"]:
            t0 = time.perf_counter(); v = trad(pool, sid, task); res.append({"task": task, "route": sid, "ba": v, "seconds": time.perf_counter() - t0})
        # deep
        for sid in ["R1-A", "R2-B"]:
            p, sec = deep_branch(pool, sid, task, dev, test, load_dl(sid, task)); res.append({"task": task, "route": sid, "ba": ba(pool, test, p, CF.need(sid)), "seconds": sec})
        # R1-C-DEC: average two branches
        pA, sA = deep_branch(pool, "R1-A", task, dev, test, load_dl("R1-A", task))
        pB, sB = deep_branch(pool, "R1-B", task, dev, test, load_dl("R1-B", task))
        res.append({"task": task, "route": "R1-C-DEC", "ba": ba(pool, test, .5 * (pA + pB), "both"), "seconds": sA + sB})
        # snn
        for arm in ["S3-A", "S3-B"]:
            p, sec = snn_branch(pool, arm, task, dev, test, load_snn(arm, task)); res.append({"task": task, "route": arm, "ba": ba(pool, test, p, C3.NEED[arm]), "seconds": sec})
        pA, sA = snn_branch(pool, "S3-A", task, dev, test, load_snn("S3-A", task))
        pB, sB = snn_branch(pool, "S3-B", task, dev, test, load_snn("S3-B", task))
        res.append({"task": task, "route": "S3-C-DEC", "ba": ba(pool, test, .5 * (pA + pB), "both"), "seconds": sA + sB})
    (OUT / "折1试跑.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    import pandas as pd; pd.DataFrame(res).to_csv(OUT / "折1试跑.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(res).to_string(index=False))


if __name__ == "__main__":
    main()