"""ABL7：S3 神经元消融试跑（外层折1，T1/T2，V1–V6）。"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P, evaluate as EV
from mlpipe.featuretable import take_rows
from dlpipe import evaluate as DE
from dlpipe.train import batch_bounds, reset_rng
import run_snn3
from snn3pipe import config as C3, inputs as IN, train as STR
from abl7 import nets as AN
OUT = ROOT / "results/ABL7_S3消融_20261107"
UNITS = OUT / "units"
SNN_CACHE = ROOT / "results/SNN2_正式_20261030/cache"
SNN_FOLDS = ROOT / "results/SNN3_formal_20261104/folds"
VARIANTS = [("V1", "PLIF 对照"), ("V2", "N3 仅 0/1"), ("V3", "N3 无 ON/OFF"),
            ("V4", "漏积分不发放"), ("V5", "ReLU"), ("V6", "平方+对数功率")]


def ensure():
    UNITS.mkdir(parents=True, exist_ok=True)


def unit_path(arm, task, variant, outer=1):
    return UNITS / f"{arm}_{task}_s{outer:02d}_{variant}.json"


def load_model(arm, task, variant, outer=1):
    if variant == "V1":
        p = SNN_FOLDS / f"{task}_s{outer:02d}" / f"{arm}-PLIF_model.json"
    else:
        p = SNN_FOLDS / f"{task}_s{outer:02d}" / f"{arm}_model.json"
    return json.load(open(p, encoding="utf-8"))


def build(arm, setting, variant):
    C, T = (30, 1000) if arm == "S3-A" else (72, 100)
    if variant == "V1":
        return STR.build(arm + "-PLIF", setting)
    if variant == "V2": return AN.SNetAblV2(C, T, setting["M"], setting["G"], setting["K"])
    if variant == "V3": return AN.SNetAblV3(C, T, setting["M"], setting["G"], setting["K"])
    if variant == "V4": return AN.SNetAblV4(C, T, setting["M"], setting["G"], setting["K"])
    if variant == "V5": return AN.SNetAblV5(C, T, setting["M"], setting["G"], setting["K"])
    if variant == "V6": return AN.SNetAblV6(C, T, setting["M"], setting["G"], setting["K"])
    raise ValueError(variant)


def train_model(model, data, ytr, seed, epochs, spiking):
    torch.set_num_threads(2)
    reset_rng(seed)
    y = torch.from_numpy(np.asarray(ytr)); n = len(y); bounds = batch_bounds(n, 32, False)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    ce = nn.CrossEntropyLoss()
    if spiking:
        xcal = data.batch(np.arange(min(256, n)))["x"]
        model.calibrate(xcal)
    for ep in range(1, epochs + 1):
        model.train(); perm = torch.randperm(n)
        mu = 10.0 * min(1.0, (ep - 1) / 9.0)
        for a, b in bounds:
            idx = perm[a:b]
            logits = model(data.batch(idx.numpy())["x"])
            loss = ce(logits, y[idx])
            if spiking:
                pen, _ = STR.rate_penalty(model, mu); loss = loss + pen
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model


def infer(model, data):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, data.n, 64):
            idx = np.arange(i, min(i + 64, data.n))
            out.append(torch.softmax(model(data.batch(idx)["x"]), 1)[:, 1].numpy())
    return np.concatenate(out) if out else np.zeros(0)


def official_ba(arm, task, variant=None, outer=1):
    suffix = "-PLIF" if variant == "V1" else ""
    p = SNN_FOLDS / f"{task}_s{outer:02d}" / f"{arm}{suffix}_trials.csv"
    d = pd.read_csv(p, encoding="utf-8-sig"); d = d[d.outer_fold == outer]
    return EV.all_trial_ba(d.label.to_numpy(), d.p_MA.to_numpy() - .5, d.accepted.to_numpy().astype(bool))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tasks", default="T1,T2"); ap.add_argument("--outer", type=int, default=1)
    ap.add_argument("--variants", default=None)
    ap.add_argument("--outers", default=None)
    ap.add_argument("--summary-name", default="试跑汇总.json")
    a = ap.parse_args(); ensure()
    params = P.load_params(); pool = run_snn3.load_pool(SNN_CACHE)
    torch.set_num_threads(2)
    summary = []
    outers = []
    if a.outers:
        for part in a.outers.split(","):
            if "-" in part:
                x, y = part.split("-"); outers.extend(range(int(x), int(y) + 1))
            else: outers.append(int(part))
    else:
        outers = [a.outer]
    for arm in ("S3-A", "S3-B"):
        for task in a.tasks.split(","):
            for outer in outers:
                dev_rows, test_rows = DE.outer_rows(pool, task, outer, params)
                d = IN.prepare(pool, arm, dev_rows, [test_rows], params)
                vtab = take_rows(pool.t, test_rows); acc = EV.accept_mask(vtab, C3.NEED[arm], params)
                for vi, (variant, vname) in enumerate(VARIANTS, 1):
                    if a.variants and variant not in set(a.variants.split(",")): continue
                    path = unit_path(arm, task, variant, outer)
                    if path.exists(): continue
                    m = load_model(arm, task, variant, outer)
                    setting = m["chosen_candidate"]; epochs = int(m["chosen_epochs"])
                    if variant == "V1":
                        seed = int(m["final_fit"]["seed"])
                    else:
                        seed = C3.fit_seed(arm, task, outer, int(setting["index"]), 0) + vi
                    spiking = variant in ("V1", "V2", "V3")
                    t0 = time.perf_counter()
                    if variant == "V1":
                        torch.set_num_threads(1)
                        dp = IN.prepare(pool, arm + "-PLIF", dev_rows, [test_rows], params)
                        model, _, _ = STR.fit(arm + "-PLIF", setting, dp["train"], dp["ytr"], seed, epochs)
                        p, _ = STR.infer(model, dp["evals"][0])
                        torch.set_num_threads(2)
                    else:
                        model = build(arm, setting, variant)
                        model = train_model(model, d["train"], d["ytr"], seed, epochs, spiking)
                        p = infer(model, d["evals"][0])
                    ba = EV.all_trial_ba(vtab["label"], p - .5, acc)
                    rec = {"arm": arm, "task": task, "outer_fold": outer, "variant": variant, "variant_name": vname,
                           "setting": setting, "epochs": epochs, "seed": seed, "spiking": spiking,
                           "ba": float(ba), "seconds": time.perf_counter() - t0,
                           "official": official_ba(arm, task, variant, outer) if variant in ("V0", "V1") else None}
                    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
                    print(f"{arm} {task} s{outer:02d} {variant}: {ba:.4f} {rec['seconds']:.1f}s", flush=True)
                    summary.append(rec)
    (OUT / (a.summary_name or "试跑汇总.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()