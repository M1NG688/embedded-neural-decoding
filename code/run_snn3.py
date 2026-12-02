"""SNN-03 阶段 2 驱动：缓存、按折训练、断点续跑、汇总。"""  # 模块说明
import argparse  # 命令行
import csv  # 逐试次
import glob  # 文件
import hashlib  # 哈希
import json  # 读写
import os  # 路径
import sys  # 路径
from concurrent.futures import ProcessPoolExecutor, as_completed  # 多进程

HERE = os.path.dirname(os.path.abspath(__file__))  # code 目录
sys.path.insert(0, HERE)  # 导入项目包
import numpy as np  # 数组
from mlpipe import params as P, data_io  # 参数与通道
from dlpipe import inputs as DI, evaluate as DE  # 输入与数据池
from snn3pipe import config as C3, evaluate as E3, summary as SM, verify as VF  # SNN3

_UD = {}  # 工作进程数据


def sha_file(path):  # 文件哈希
    with open(path, "rb") as f:  # 打开
        return hashlib.sha256(f.read()).hexdigest()  # 返回


def build_pool(cache, subjects, synthetic):  # 建合成缓存 / 读真实缓存
    """真实缓存直接读；合成缓存按需生成，并补到至少 5 名被试以满足 T1 四组内层划分。"""  # 函数说明
    if synthetic:  # 合成
        all_subjects = sorted(set(subjects) | set(range(1, 6)))  # 至少 5 人
        npy = os.path.join(cache, "npy")  # 数组目录
        if not os.path.isfile(os.path.join(npy, "x__eeg.npy")):  # 未建
            from mlpipe import synthetic as SY  # 合成数据
            params, chmap = P.load_params(), data_io.load_channel_map()  # 参数与通道
            data = {}  # 数据
            for s in all_subjects:  # 逐被试
                sess = SY.make_subject(s, params, seed=1000 + s, eeg_effect=0.5, nirs_effect=0.5)  # 合成
                data[s] = DI.build_dl_subject(sess, params, chmap)  # 输入
                print(f"  合成被试 {s:02d} 输入已提取", flush=True)  # 进度
            pool = DE.Pool(data)  # 数据池
            os.makedirs(npy, exist_ok=True)  # 目录
            for k, v in pool.t.items():  # 表
                np.save(os.path.join(npy, "t__" + k + ".npy"), v)  # 保存
            for k, v in pool.x.items():  # 输入
                np.save(os.path.join(npy, "x__" + k + ".npy"), v)  # 保存
            with open(os.path.join(cache, "cache_identity.json"), "w", encoding="utf-8") as f:  # 身份
                json.dump({"subjects": all_subjects, "synthetic": True}, f, ensure_ascii=False)  # 写出
    return load_pool(cache)  # 读回


def load_pool(cache):  # 读缓存
    pool = DE.Pool.__new__(DE.Pool)  # 空池
    pool.t, pool.x = {}, {}  # 表与输入
    for p in sorted(glob.glob(os.path.join(cache, "npy", "*.npy"))):  # 逐数组
        k = os.path.basename(p)[:-4]  # 键
        arr = np.load(p, mmap_mode="r")  # 映射
        (pool.t if k.startswith("t__") else pool.x)[k[3:]] = np.asarray(arr) if k.startswith("t__") else arr  # 分类
    pool.subjects = sorted(int(s) for s in np.unique(pool.t["subject"]))  # 被试
    return pool  # 返回


def parse_subjects(text):  # 解析被试
    out = []  # 结果
    for part in text.split(","):  # 逐段
        if "-" in part:  # 区间
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))  # 展开
        elif part:  # 单值
            out.append(int(part))  # 加入
    return sorted(set(out))  # 去重


def fold_dir(out, task, outer):  # 折目录
    return os.path.join(out, "folds", f"{task}_s{outer:02d}")  # 返回


def fold_done(out, task, outer):  # 折完成
    d = fold_dir(out, task, outer)  # 目录
    return os.path.isfile(os.path.join(d, "MANIFEST.json"))  # 有清单


def write_fold(out, task, outer, res):  # 写一折
    import torch  # 权重
    d = fold_dir(out, task, outer)  # 目录
    os.makedirs(d, exist_ok=True)  # 新建
    files = {}  # 文件哈希
    for arm, (rows, mrec, weights) in res.items():  # 逐臂
        path = os.path.join(d, f"{arm}_trials.csv")  # 逐试次
        with open(path, "w", encoding="utf-8-sig", newline="") as f:  # 打开
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)  # 写出
        files[os.path.basename(path)] = sha_file(path)  # 哈希
        if mrec is not None:  # 模型
            mp = os.path.join(d, f"{arm}_model.json")  # 模型记录
            with open(mp, "w", encoding="utf-8") as f:  # 打开
                json.dump(mrec, f, ensure_ascii=False, indent=1, default=float)  # 写出
            files[os.path.basename(mp)] = sha_file(mp)  # 哈希
        if weights is not None:  # 权重
            wp = os.path.join(d, f"{arm}_weights.pt")  # 权重文件
            torch.save(weights, wp)  # 保存
            files[os.path.basename(wp)] = sha_file(wp)  # 哈希
    VF.verify_fold(d, list(res))  # 核验文件
    with open(os.path.join(d, "MANIFEST.json"), "w", encoding="utf-8") as f:  # 清单
        json.dump({"fold": f"{task}_s{outer:02d}", "files": files}, f, ensure_ascii=False, indent=1)  # 写出


def init_worker(cache, out, budget):  # 工作进程
    import torch  # 张量
    torch.set_num_threads(1)  # 1 线程
    _UD.update({"pool": load_pool(cache), "params": P.load_params(), "out": out, "budget": budget})  # 保存


def run_task(task, outer):  # 一个折
    pool, params, out, budget = _UD["pool"], _UD["params"], _UD["out"], _UD["budget"]  # 数据
    unit = lambda arm: os.path.join(out, "units", f"{task}_s{outer:02d}", arm)  # 单元目录
    res = {}  # 结果
    a = E3.run_fold(pool, "S3-A", task, outer, params, budget, unit("S3-A"))  # A
    b = E3.run_fold(pool, "S3-B", task, outer, params, budget, unit("S3-B"))  # B
    res["S3-A"] = (a[0], a[1], a[4])  # 逐试次、记录、权重
    res["S3-B"] = (b[0], b[1], b[4])  # 逐试次、记录、权重
    for arm, base in (("S3-A-PLIF", a), ("S3-B-PLIF", b)):  # PLIF
        c = E3.run_plif(pool, task, outer, base[1], params, budget, unit(arm))  # 最终重训
        res[arm] = (c[0], c[1], c[4])  # 逐试次、记录、权重
    rows = E3.dec_fold(pool, "S3-C-DEC", task, outer, params, a[2], b[2], a[0], b[0])  # C-DEC
    res["S3-C-DEC"] = (rows, None, None)  # 不训练
    write_fold(out, task, outer, res)  # 写出
    return task, outer  # 返回


def read_rows(path):  # 读逐试次
    out = []  # 结果
    with open(path, encoding="utf-8-sig") as f:  # 打开
        for r in csv.DictReader(f):  # 逐行
            for k in ("subject", "original_session", "trial_ordinal", "label", "accepted", "ops_mult", "ops_add", "ops_cmp", "ops_special", "ops_mem"):  # 整数字段
                if k in r and r[k] != "":  # 有值
                    r[k] = int(r[k])  # 转换
            for k in ("score", "p_MA", "test_rate"):  # 浮点
                if k in r and r[k] != "":  # 有值
                    r[k] = float(r[k])  # 转换
            out.append(r)  # 加入
    return out  # 返回


def main():  # 主入口
    ap = argparse.ArgumentParser()  # 参数
    ap.add_argument("--cache", default=None)  # 缓存（合成时默认输出目录下）
    ap.add_argument("--out", required=True)  # 输出
    ap.add_argument("--workers", type=int, default=1)  # 进程
    ap.add_argument("--tasks", default="T1,T2")  # 任务
    ap.add_argument("--subjects", default="1-29")  # 被试
    ap.add_argument("--synthetic", action="store_true")  # 合成
    ap.add_argument("--ref-dir", default=os.path.join(HERE, "..", "results", "SNN2_正式_20261030"))  # 参照目录
    ap.add_argument("--max-epochs", type=int, default=None)  # 最大轮数
    ap.add_argument("--checkpoint-every", type=int, default=None)  # 检查点
    args = ap.parse_args()  # 解析
    subjects, tasks = parse_subjects(args.subjects), args.tasks.split(",")  # 列表
    max_epochs = args.max_epochs or (2 if args.synthetic else 60)  # 轮数
    checkpoint = args.checkpoint_every or (max_epochs if args.synthetic else 10)  # 检查点
    budget = {"max_epochs": int(max_epochs), "checkpoint_every": int(checkpoint)}  # 预算
    os.makedirs(args.out, exist_ok=True); os.makedirs(os.path.join(args.out, "folds"), exist_ok=True)  # 目录
    default_cache = os.path.join(HERE, "..", "results", "SNN2_正式_20261030", "cache")  # 真实默认缓存
    cache = args.cache or (os.path.join(args.out, "cache_synthetic") if args.synthetic else default_cache)  # 本次缓存
    build_pool(cache, subjects, args.synthetic)  # 建/读
    todo = [(t, s) for t in tasks for s in subjects if not fold_done(args.out, t, s)]  # 未完成
    total = len(tasks) * len(subjects)  # 总数
    done = total - len(todo)  # 已完成
    progress = {"done": done, "total": total, "tasks": tasks, "subjects": subjects, "budget": budget}  # 进度
    with open(os.path.join(args.out, "progress.json"), "w", encoding="utf-8") as f:  # 进度文件
        json.dump(progress, f, ensure_ascii=False, indent=1)  # 写出
    if todo:  # 有任务
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(cache, args.out, budget)) as ex:  # 进程池
            futs = {ex.submit(run_task, t, s): (t, s) for t, s in todo}  # 提交
            for fut in as_completed(futs):  # 完成
                fut.result()  # 异常向上
                done += 1  # 计数
                progress.update({"done": done})  # 更新
                with open(os.path.join(args.out, "progress.json"), "w", encoding="utf-8") as f:  # 写出
                    json.dump(progress, f, ensure_ascii=False, indent=1)  # 写出
                print(f"完成 {futs[fut]}；{done}/{total}", flush=True)  # 输出
    folds = {}  # 汇总数据
    for t in tasks:  # 任务
        for s in subjects:  # 被试
            d = fold_dir(args.out, t, s)  # 折目录
            for p in sorted(glob.glob(os.path.join(d, "*_trials.csv"))):  # 逐臂
                arm = os.path.basename(p)[:-len("_trials.csv")]  # 臂名
                folds.setdefault((t, arm), []).extend(read_rows(p))  # 合并
    summary = SM.summarize(folds, args.ref_dir)  # 汇总
    summary.update({"out": os.path.abspath(args.out), "budget": budget, "tasks": tasks, "subjects": subjects,
                    "synthetic": args.synthetic, "ref_dir": os.path.abspath(args.ref_dir)})  # 身份
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:  # 写出
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)  # 写出
    print("汇总完成", flush=True)  # 输出
    return 0  # 成功


if __name__ == "__main__":  # 入口
    raise SystemExit(main())  # 运行