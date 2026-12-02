"""VAL2 DB：冻结选定配置的 CPU 试跑与标签置换。"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from dlpipe import config as cf, evaluate as de, train as dt
from dlpipe.inputs import build_dl_subject
from dlpipe.standardize import RowStandardizer
from mlpipe import evaluate as ev, nirs, structures
from mlpipe.featuretable import take_rows
from snn3pipe import config as sc, inputs as si, train as st
from val2.db_data import db_params, read_subject

TRADITIONAL = ("A-E1-LDA", "B-N1-LDA", "C-E1-N3-DEC-LDA")
DEEP = ("R1-A", "R2-B", "R1-B")
SPIKING = ("S3-A", "S3-B")
PERMUTATION_SEED = 20261108


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def scale_check(sessions, params):
    """核对浓度换算对线性特征及标准化的作用。"""
    unscaled = deepcopy(params)
    factor = params["nirs"]["concentration_scale_to_uM"]
    unscaled["nirs"]["concentration_scale_to_uM"] = 1.0
    features = {}
    signals = []
    masks = []
    for sess in sessions:
        pre0, pre1 = (nirs.preprocess_session(sess, cfg) for cfg in (unscaled, params))
        hrf = nirs.hrf_template(sess.nirs_fs, params)
        trial_pairs = [(nirs.nirs_trial(pre0, t, unscaled, hrf), nirs.nirs_trial(pre1, t, params, hrf)) for t in sess.nirs_onset_ms]
        for key in ("N1", "N3"):
            a, b = (np.asarray([pair[j][key] for pair in trial_pairs]) for j in (0, 1))
            if not np.allclose(a * factor, b, rtol=1e-9, atol=1e-9, equal_nan=True):
                raise ValueError(f"{key} 的浓度换算比例核对失败")
            features[key] = max(features.get(key, 0.0), float(np.nanmax(np.abs(a * factor - b))))
        for a, b in trial_pairs:
            if not np.array_equal(a["valid"], b["valid"]):
                raise ValueError("单位换算改变了质量门")
            start = a["m0"]
            task_n = round(10 * sess.nirs_fs)
            ref_start, ref_stop = (start + round(s * sess.nirs_fs) for s in (-5, -2))
            masks.append(np.tile(a["valid"], 2))
            signals.append([(pre["filt"][start:start + task_n] - pre["filt"][ref_start:ref_stop].mean(0)).T for pre in (pre0, pre1)])
    x0, x1 = np.asarray(signals).transpose(1, 0, 2, 3)
    valid = np.asarray(masks)
    # 前两段拟合统计量，第三段验证，诊断不向模型传入统计量。
    fit = slice(0, 40)
    test = slice(40, 60)
    base = RowStandardizer().fit(x0[fit], valid[fit])
    scaled = RowStandardizer().fit(x1[fit], valid[fit])
    a = base.transform(x0[test], valid[test])
    b = scaled.transform(x1[test], valid[test])
    diff = float(np.max(np.abs(a - b)))
    if not np.allclose(a, b, rtol=1e-9, atol=1e-9):
        raise ValueError("标准化的单位换算核对失败")
    return {"factor": factor, "linear_features_max_abs_error": features, "standardization_max_abs_error": diff,
            "floor_hits_mmol_L": int(base.floor_hit_.sum()), "floor_hits_uM": int(scaled.floor_hit_.sum())}


def load_pool(data_root, out, params, quality):
    data = {}
    t0 = time.perf_counter()
    for subject in range(1, 27):
        sessions, chmap = read_subject(data_root, subject)
        if chmap != quality["channel_map"]:
            raise ValueError("输入通道映射与质量门记录不一致")
        if subject == 1:
            write_json(out / "scale_check.json", scale_check(sessions, params))
        table, inputs = build_dl_subject(sessions, params, chmap)
        for need in ("eeg", "nirs", "both"):
            if not ev.accept_mask(table, need, params).all():
                raise ValueError(f"VP{subject:03d} 的质量掩码与已通过的审计不一致")
        data[subject] = (table, inputs)
    return de.Pool(data), time.perf_counter() - t0


def permuted(pool):
    """每名被试每段独立置换，保持每段两类数量。"""
    labels = pool.t["label"].copy()
    rng = np.random.default_rng(PERMUTATION_SEED)
    for subject in pool.subjects:
        for session in (1, 2, 3):
            idx = pool.rows([subject], [session])
            labels[idx] = rng.permutation(labels[idx])
    return labels


def config_path(root, family, task, fold, route):
    name = "DL_正式_R1R2_20261016_01" if family == "DL" else "SNN3_formal_20261104"
    return root / "results" / name / "folds" / f"{task}_s{fold:02d}" / f"{route}_model.json"


def run_fold(root, out, pool, params, task, fold, perm, dlp, cfg, threads):
    dev, test = de.outer_rows(pool, task, fold, params)
    development, target = (take_rows(pool.t, rows) for rows in (dev, test))
    results = []
    mode = "permutation" if perm else "observed"
    artifact = out / f"{mode}_{task}_s{fold:02d}.json"

    def save(route, need, scores, seconds, **info):
        acc = ev.accept_mask(target, need, params)
        ba = ev.all_trial_ba(target["label"], scores, acc)
        result = {"mode": mode, "task": task, "fold": fold, "route": route, "ba": ba,
                  "seconds": seconds, "accepted": int(acc.sum()), "nominal": len(acc), **info}
        results.append(result)
        write_json(artifact, results)
        print(json.dumps(result), flush=True)

    chosen = {s["id"]: s for s in structures.load_structures()[0]}
    for route in TRADITIONAL:
        start = time.perf_counter()
        fit = ev.Fitted(chosen[route], params).fit(development)
        pred = fit.predict(target)
        save(route, chosen[route]["need"], pred["score"], time.perf_counter() - start)

    p = {}
    torch.set_num_threads(threads)
    device = torch.device("cpu")
    for route in DEEP:
        start = time.perf_counter()
        model_record = read_json(config_path(root, "DL", task, fold, route))
        cand, epochs = model_record["chosen_candidate"], int(model_record["chosen_epochs"])
        seed = cf.fit_seed(route, task, fold, int(cand["index"]), 0)
        x, y, (x_test,), _, _ = de.prepare(pool, route, dev, [test], params, device)
        model, _, _ = dt.fit(route, cand, cfg, x, y, seed, epochs, dlp["training"], device)
        p[route] = dt.predict_proba(model, x_test)
        elapsed = time.perf_counter() - start
        info = {"candidate": cand["index"], "epochs": epochs, "seed": seed, "input_shape": list(x[0].shape[-2:])}
        if route == "R1-B":
            save("R1-C-DEC", "both", (p["R1-A"] + p[route]) * 0.5 - 0.5, elapsed, additional_branch=route, **info)
        else:
            save(route, cf.need(route), p[route] - 0.5, elapsed, **info)
        del model, x, y, x_test

    torch.set_num_threads(1)
    for route in SPIKING:
        start = time.perf_counter()
        model_record = read_json(config_path(root, "SNN", task, fold, route))
        cand, epochs = model_record["chosen_candidate"], int(model_record["chosen_epochs"])
        seed = sc.fit_seed(route, task, fold, int(cand["index"]), 0)
        prepared = si.prepare(pool, route, dev, [test], params)
        model, _, _ = st.fit(route, cand, prepared["train"], prepared["ytr"], seed, epochs)
        p[route] = st.infer(model, prepared["evals"][0])[0]
        save(route, sc.NEED[route], p[route] - 0.5, time.perf_counter() - start, candidate=cand["index"],
             epochs=epochs, seed=seed, input_shape=list(prepared["train"].shapes["x"][-2:]))
    start = time.perf_counter()
    save("S3-C-DEC", "both", (p["S3-A"] + p["S3-B"]) * 0.5 - 0.5, time.perf_counter() - start)
    return results


def summarize_permutations(perm):
    """将已完成的 54 项置换结果按任务和路线汇总。"""
    keys = {(r["fold"], r["task"], r["route"]) for r in perm}
    routes = (*TRADITIONAL, "R1-A", "R2-B", "R1-C-DEC", *SPIKING, "S3-C-DEC")
    expected = {(fold, task, route) for fold in (1, 2, 3) for task in ("T1", "T2") for route in routes}
    if len(perm) != len(expected) or keys != expected:
        raise ValueError("置换结果缺失、重复或身份不符")
    groups = {}
    for row in perm:
        groups.setdefault((row["task"], row["route"]), []).append(row["ba"])
    means = []
    for (task, route), values in groups.items():
        mean = float(np.mean(values))  # 先转为 Python 标量，结果可写入 JSON
        means.append({"task": task, "route": route, "mean_ba": mean,
                      "within_0_35_0_65": 0.35 - 1e-12 <= mean <= 0.65 + 1e-12})
    fusion = []
    for task in ("T1", "T2"):
        for a, b, c in (TRADITIONAL, ("R1-A", "R2-B", "R1-C-DEC"), ("S3-A", "S3-B", "S3-C-DEC")):
            gap = np.asarray(groups[task, c]) - np.maximum(groups[task, a], groups[task, b])
            fusion.append({"task": task, "route": c, "mean_delta_vs_better_unimodal": float(gap.mean())})
    return {"results": perm, "means": means, "fusion": fusion}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    quality = read_json(args.out.parent / "DB质量门.json")
    if quality["status"] != "pass":
        raise RuntimeError("DB 质量门未通过")
    args.out.mkdir(exist_ok=False)
    t0 = time.perf_counter()
    if dt.setup_device(args.threads).type != "cpu":
        raise RuntimeError("请用 CUDA_VISIBLE_DEVICES=-1 运行 CPU 试跑")
    params = db_params()
    pool, preprocess_seconds = load_pool(args.data, args.out, params, quality)
    write_json(args.out / "preflight.json", {"preprocess_seconds": preprocess_seconds,
               "rows": len(pool.t["label"]), "cpu_threads_dl": args.threads, "cpu_threads_snn": 1,
               "permutation_seed": PERMUTATION_SEED,
               "perm_label_sha256": hashlib.sha256(permuted(pool).tobytes()).hexdigest()})
    print(f"DB INPUT READY {preprocess_seconds:.2f}s", flush=True)
    dlp, a1 = cf.load_dl_params(), cf.load_a1_params()
    cfg = cf.net_cfg(dlp, a1)
    start = time.perf_counter()
    observed = [r for task in ("T1", "T2") for r in run_fold(root, args.out, pool, params, task, 1, False, dlp, cfg, args.threads)]
    fold_seconds = time.perf_counter() - start
    write_json(args.out / "observed.json", {"results": observed, "fold_seconds": fold_seconds,
               "estimate_26_folds_serial_seconds": preprocess_seconds + 26 * fold_seconds,
               "estimate_basis": "one CPU fold, T1 and T2; model sizes/epochs vary by fold"})
    pool.t["label"] = permuted(pool)
    perm = [r for fold in (1, 2, 3) for task in ("T1", "T2")
            for r in run_fold(root, args.out, pool, params, task, fold, True, dlp, cfg, args.threads)]
    summary = summarize_permutations(perm)
    write_json(args.out / "permutation.json", {**summary, "elapsed_seconds": time.perf_counter() - t0})
    if not all(row["within_0_35_0_65"] for row in summary["means"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
