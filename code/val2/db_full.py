"""VAL2 DB 全量。四个 CPU 进程按被试写可续跑的结果。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import msvcrt
import os
from pathlib import Path
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 在导入 PyTorch 前禁用 CUDA
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "2"  # 每个工作进程最多两个计算线程

import numpy as np
import torch
from abl7.nets import SNetAblV5  # 已登记的 V5 网络
from dlpipe import config as cf, evaluate as de, train as dt
from mlpipe import evaluate as ev, structures
from mlpipe.featuretable import take_rows
from snn3pipe import config as sc, inputs as si, train as st
from val2.db_data import db_params
from val2.db_pilot import DEEP, SPIKING, TRADITIONAL, config_path, load_pool, read_json

ROOT = Path(__file__).resolve().parents[2]
ROUTES = (*TRADITIONAL, *DEEP, "R1-C-DEC", *SPIKING, "S3-C-DEC", "E1-LDA", "N3-LDA", "S3-A-V5")
TASKS = ("T1", "T2")
SUBJECTS = range(1, 27)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, writer):
    """先写同目录临时文件，刷新后原子提交。"""
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def save_json(path, value):
    publish(path, lambda stream: stream.write(json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")))


def make_identity(data, quality_path):
    """记录本轮实际读取的原始文件、代码和冻结选择。"""
    files = [data / f"VP{s:03d}-{m}" / f"{k}_wg.mat"
             for s in SUBJECTS for m in ("EEG", "NIRS") for k in ("cnt", "mrk")]
    selections = [config_path(ROOT, family, task, fold, route) for fold in SUBJECTS for task in TASKS
                  for family, routes in (("DL", DEEP), ("SNN", SPIKING)) for route in routes]
    code = ROOT / "code"
    sources = [p for name in ("mlpipe", "dlpipe", "snn3pipe") for p in (code / name).glob("*.py")]
    sources += [Path(__file__), code / "val2/db_data.py", code / "val2/db_pilot.py", code / "abl7/nets.py"]
    cfg = db_params()
    return {
        "data": {p.relative_to(data).as_posix(): sha(p) for p in files},
        "code": {p.resolve().relative_to(ROOT).as_posix(): sha(p) for p in sorted(sources)},
        "fold_selection": {p.relative_to(ROOT).as_posix(): sha(p) for p in selections},
        "quality": sha(quality_path), "params": cfg["_sha256"],
        "dl_params": cf.load_dl_params()["_sha256"], "a1": cf.load_a1_params()["_sha256"],
        "structures": structures.load_structures()[1],
        "torch": str(torch.__version__), "numpy": np.__version__, "cpu_threads": 2,
    }


def prepare_cache(data, cache, quality, run_id):
    """输入只构建一次，供四个工作进程只读映射。"""
    index_path = cache / "index.json"
    if index_path.is_file():
        index = read_json(index_path)
        if index["run_id"] == run_id and all(sha(cache / name) == digest for name, digest in index["arrays"].items()):
            return
    pool, elapsed = load_pool(data, cache, db_params(), quality)
    arrays = {}
    for prefix, fields in (("t", pool.t), ("x", pool.x)):
        for key, arr in fields.items():
            name = f"{prefix}__{key}.npy"
            publish(cache / name, lambda stream: np.save(stream, arr, allow_pickle=False))
            arrays[name] = sha(cache / name)
    save_json(index_path, {"run_id": run_id, "arrays": arrays})
    print(f"INPUT_READY seconds={elapsed:.1f}", flush=True)


def init_worker(cache):
    global POOL, PARAMS, DLP, CFG, CHOSEN
    if dt.setup_device(2).type != "cpu":
        raise RuntimeError("DB 进程必须使用 CPU")
    torch.set_num_interop_threads(1)  # PyTorch 算子间调度使用单线程
    PARAMS = db_params()
    DLP = cf.load_dl_params()
    CFG = cf.net_cfg(DLP, cf.load_a1_params())
    CHOSEN = {s["id"]: s for s in structures.load_structures()[0]}
    POOL = de.Pool.__new__(de.Pool)
    POOL.t, POOL.x = {}, {}
    for name in read_json(cache / "index.json")["arrays"]:
        prefix, key = Path(name).stem.split("__", 1)
        (POOL.t if prefix == "t" else POOL.x)[key] = np.load(cache / name, mmap_mode="r", allow_pickle=False)
    POOL.subjects = list(SUBJECTS)
    print(f"WORKER_READY pid={os.getpid()} threads={torch.get_num_threads()}", flush=True)


def v5_predict(setting, data, seed, epochs):
    """沿用 ABL7 的 V5 结构和 +5 种子偏移，轮数继承主臂。"""
    dt.reset_rng(seed)  # 在初始化权重前固定随机流
    channels, samples = data["train"].shapes["x"][-2:]
    model = SNetAblV5(channels, samples, setting["M"], setting["G"], setting["K"])
    labels = torch.from_numpy(data["ytr"])
    bounds = dt.batch_bounds(len(labels), 32, False)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    criterion = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        order = torch.randperm(len(labels))
        for a, b in bounds:
            idx = order[a:b]
            loss = criterion(model(data["train"].batch(idx.numpy())["x"]), labels[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            st._check_finite(model, loss)
            optimizer.step()
    model.eval()
    test = data["evals"][0]
    with torch.no_grad():
        return np.concatenate([torch.softmax(model(test.batch(np.arange(a, min(a + 64, test.n)))["x"]), 1)[:, 1].numpy()
                               for a in range(0, test.n, 64)])


def fold_task(record, task, fold):
    dev, test = de.outer_rows(POOL, task, fold, PARAMS)
    train, target = (take_rows(POOL.t, rows) for rows in (dev, test))
    for dst, src in (("label", "label"), ("subject", "subject"), ("session", "original_session"), ("trial", "trial_ordinal")):
        record[f"{task}__{dst}"] = target[src]

    def put(route, scores, acc, probability=False):
        scores = np.asarray(scores, dtype=np.float64)
        threshold = 0.5 if probability else 0.0
        if scores.shape != acc.shape or not np.isfinite(scores[acc]).all():
            raise ValueError(f"{task}/{route} 输出不完整或非有限")
        if probability and not ((0 <= scores[acc]) & (scores[acc] <= 1)).all():
            raise ValueError(f"{task}/{route} 概率越界")
        prefix = f"{task}__{route}__"
        record[prefix + ("p" if probability else "score")] = np.where(acc, scores, np.nan)
        record[prefix + "acc"] = acc.astype(bool)
        record[prefix + "pred"] = np.where(acc, scores > threshold, -1).astype(np.int8)
        record[prefix + "ba"] = np.array(ev.all_trial_ba(target["label"], scores - threshold, acc))

    for route in TRADITIONAL:
        spec = CHOSEN[route]
        fit = ev.Fitted(spec, PARAMS).fit(train)
        pred = fit.predict(target)
        put(route, pred["score"], pred["accepted"])
        if spec["fusion"] == "DEC":
            # 取实际融合头的归一化有符号距离，使用各自模态的接受条件。
            for modality, name in (("eeg", "E1-LDA"), ("nirs", "N3-LDA")):
                acc = ev.accept_mask(target, modality, PARAMS)
                sub = take_rows(target, np.flatnonzero(acc))
                distances = np.full(len(test), np.nan)
                distances[acc] = fit.heads_[modality].distance(ev._features(sub, spec, modality))
                put(name, distances, acc)
    for family, routes in (("DL", DEEP), ("SNN", SPIKING)):
        probabilities = {}
        for route in routes:
            rec = read_json(config_path(ROOT, family, task, fold, route))
            candidate, epochs = rec["chosen_candidate"], int(rec["chosen_epochs"])
            if family == "DL":
                device = torch.device("cpu")
                seed = cf.fit_seed(route, task, fold, int(candidate["index"]), 0)
                x, y, (x_test,), _, _ = de.prepare(POOL, route, dev, [test], PARAMS, device)
                model, _, _ = dt.fit(route, candidate, CFG, x, y, seed, epochs, DLP["training"], device)
                p = dt.predict_proba(model, x_test)
                need = cf.need(route)
                del model, x, y, x_test
            else:
                seed = sc.fit_seed(route, task, fold, int(candidate["index"]), 0)
                data = si.prepare(POOL, route, dev, [test], PARAMS)
                model, _, _ = st.fit(route, candidate, data["train"], data["ytr"], seed, epochs)
                p = st.infer(model, data["evals"][0])[0]
                need = sc.NEED[route]
                del model
                if route == "S3-A":
                    v5 = v5_predict(candidate, data, seed + 5, epochs)
                    put("S3-A-V5", v5, ev.accept_mask(target, need, PARAMS), probability=True)
            probabilities[route] = p
            put(route, p, ev.accept_mask(target, need, PARAMS), probability=True)
        a, b, name = ("R1-A", "R1-B", "R1-C-DEC") if family == "DL" else ("S3-A", "S3-B", "S3-C-DEC")
        put(name, 0.5 * (probabilities[a] + probabilities[b]), ev.accept_mask(target, "both", PARAMS), probability=True)


def validate_fold(path, fold, run_id):
    """读回全部数组，检查提交身份、列完整性和试次级预测。"""
    with np.load(path, allow_pickle=False) as result:
        if result["run_id"].item() != run_id or result["fold"].item() != fold:
            raise ValueError(f"{path.name} 与本轮身份不符")
        for task, n in (("T1", 60), ("T2", 20)):
            prefix = task + "__"
            sessions = np.repeat([1, 2, 3], 20) if task == "T1" else np.full(n, 3)
            if (not np.array_equal(result[prefix + "subject"], np.full(n, fold))
                    or not np.array_equal(result[prefix + "session"], sessions)
                    or not np.array_equal(result[prefix + "trial"], np.tile(np.arange(1, 21), n // 20))):
                raise ValueError(f"{path.name} 的 {task} 试次身份不符")
            labels = result[prefix + "label"]
            if labels.shape != (n,) or not np.isin(labels, [0, 1]).all() or labels.sum() != n // 2:
                raise ValueError(f"{path.name} 的 {task} 标签不符")
            for route in ROUTES:
                p = prefix + route + "__"
                probability = route not in (*TRADITIONAL, "E1-LDA", "N3-LDA")
                score = result[p + ("p" if probability else "score")]
                acc = result[p + "acc"]
                pred = result[p + "pred"]
                threshold = 0.5 if probability else 0.0
                if (score.shape != (n,) or acc.shape != (n,) or acc.dtype != bool
                        or not np.isfinite(score[acc]).all() or not np.isnan(score[~acc]).all()
                        or not np.array_equal(pred, np.where(acc, score > threshold, -1))
                        or result[p + "ba"].item() != ev.all_trial_ba(labels, score - threshold, acc)):
                    raise ValueError(f"{path.name} 的 {task}/{route} 列不符")
        return float(result["seconds"])


def run_subject(out, fold, run_id):
    start = time.perf_counter()
    record = {"run_id": np.array(run_id), "fold": np.array(fold)}
    for task in TASKS:
        fold_task(record, task, fold)
    elapsed = time.perf_counter() - start
    record["seconds"] = np.array(elapsed)
    path = out / f"s{fold:02d}.npz"
    publish(path, lambda stream: np.savez_compressed(stream, **record))
    validate_fold(path, fold, run_id)
    return fold, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)  # 电源中断后内核会释放
        run_all(args.data.resolve(), out)


def run_all(data, out):
    start = time.perf_counter()
    quality_path = out.parent / "DB质量门.json"
    quality = read_json(quality_path)
    if quality["status"] != "pass":
        raise ValueError("DB 质量门未通过")
    identity = make_identity(data, quality_path)
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    identity_path = out / "run_identity.json"
    if identity_path.exists() and read_json(identity_path) != {"run_id": run_id, "inputs": identity}:
        raise ValueError("现有结果的输入或代码身份不符")
    save_json(identity_path, {"run_id": run_id, "inputs": identity})
    completed = {}
    for fold in SUBJECTS:
        path = out / f"s{fold:02d}.npz"
        if path.exists():
            completed[fold] = validate_fold(path, fold, run_id)
    pending = [fold for fold in SUBJECTS if fold not in completed]
    print(f"RUN_READY pid={os.getpid()} resume={len(completed)}/26 pending={len(pending)}", flush=True)
    if pending:
        cache = out / "input_cache"
        cache.mkdir(exist_ok=True)
        prepare_cache(data, cache, quality, run_id)
        with ProcessPoolExecutor(max_workers=4, initializer=init_worker, initargs=(cache,)) as workers:
            # 按被试动态分片，先空闲的进程领取下一折。
            from concurrent.futures import as_completed
            jobs = [workers.submit(run_subject, out, fold, run_id) for fold in pending]
            for job in as_completed(jobs):
                fold, seconds = job.result()
                completed[fold] = seconds
                print(f"FOLD_COMMITTED subject={fold} progress={len(completed)}/26 seconds={seconds:.1f}", flush=True)
    hashes = {f"s{fold:02d}.npz": sha(out / f"s{fold:02d}.npz") for fold in SUBJECTS}
    save_json(out / "completed.json", {"run_id": run_id, "files_sha256": hashes, "fold_seconds": completed,
                                       "last_invocation_seconds": time.perf_counter() - start})
    receipt = out.parent / "给Claude_DB全量回执.md"
    lines = ["# VAL2 DB 全量回执", "", "**26/26 被试、52/52 个场景折已提交并读回校验。**",
             "", "每折含九条主路线、三组融合的实际分支与 V5 的逐试次结果。",
             "传统分支为实际融合头的距离。深度及 SNN 的独立分支训练结果在融合时复用。",
             "V5 沿用 ABL7 的 ReLU 结构和主臂种子加 5 的约定，候选与轮数跟随该折 S3-A，跳过发放率标定。",
             "", f"运行身份 `{run_id}`。输出 SHA-256 见 DB全量/completed.json。",
             f"被试折计算耗时累计 {sum(completed.values()) / 3600:.2f} 进程小时。",
             "", "四进程、每进程两线程，使用 CPU。断电后按已校验的被试文件续跑。"]
    publish(receipt, lambda stream: stream.write(("\n".join(lines) + "\n").encode("utf-8")))
    print("ALL_DONE 26/26", flush=True)


if __name__ == "__main__":
    main()
