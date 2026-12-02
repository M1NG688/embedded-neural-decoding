"""第二阶段（深度学习，三条路线）的运行入口：DL-01 v1.1 + 增补件 A1 + 补充说明 S1。
- 一个 GPU 工作进程 + 若干 CPU 工作进程同时训练（fNIRS 小网络与路线 2 固定用 CPU，S1-1）；
- 按外层折（任务 × 被试）存盘：临时目录写完 → 按协议独立核对 → 清单与原子重命名；中断后只复用身份一致、独立核对通过的已完成折；
- 全部外层折完成后，从核对过的外层折重新汇总：逐试验、模型记录、被试级与结构级指标、路线 1 的 6 项确认性检验、探索性比较、资源记录。
默认拒绝在真实数据上训练，必须加用户批准的开关。用法见《运行说明_第二阶段DL.md》。"""
import argparse  # 命令行
import concurrent.futures as cf  # 进程池
import copy  # 复制设置
import csv  # 读写 CSV
import glob  # 列文件
import hashlib  # 哈希
import io  # 字节流
import json  # JSON
import math  # 有限性
import os  # 路径
import shutil  # 目录操作
import sys  # 退出码
import time  # 计时

HERE = os.path.dirname(os.path.abspath(__file__))  # 代码目录
sys.path.insert(0, HERE)  # 找到 mlpipe 与 dlpipe
import dlpipe  # 先设置 CUBLAS 变量（必须在 CUDA 初始化之前）
import numpy as np  # 数值计算

_W = {}  # 工作进程内的全局对象（数据池、参数、设备）
REF_CONFIGS = ["A-E1-LDA", "B-N1-LDA", "C-E1-N1-FEAT-LDA"]  # 第一阶段跨阶段参照


def sha_file(p):
    """文件 SHA-256。"""
    h = hashlib.sha256()  # 新建
    with open(p, "rb") as f:  # 读
        for chunk in iter(lambda: f.read(1 << 20), b""):  # 分块
            h.update(chunk)  # 计入
    return h.hexdigest()  # 返回


def _np_conv(o):
    """JSON 序列化时把 numpy 类型转为 Python 类型。"""
    if isinstance(o, (np.integer,)): return int(o)  # 整数
    if isinstance(o, (np.floating,)): return float(o)  # 浮点
    if isinstance(o, (np.bool_,)): return bool(o)  # 布尔
    if isinstance(o, np.ndarray): return o.tolist()  # 数组
    raise TypeError(type(o))  # 其他


def canon(obj):
    """规范化的 JSON 文本（先经一次 JSON 往返，统一元组/列表、numpy 等类型；键排序）。用于比较与计算设置的哈希。"""
    return json.dumps(json.loads(json.dumps(obj, ensure_ascii=False, default=_np_conv)), sort_keys=True, ensure_ascii=False)  # 返回


def write_csv(path, rows):
    """字典列表写成 CSV（字段取并集，按首次出现顺序；带 BOM 的 UTF-8）。"""
    keys = []  # 字段
    for r in rows:  # 逐行
        for k in r:  # 逐字段
            if k not in keys:  # 新字段
                keys.append(k)  # 加入
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # 打开
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)  # 写入


def read_csv(path):
    """读 CSV 为字典列表。"""
    with open(path, encoding="utf-8-sig") as f:  # 打开
        return list(csv.DictReader(f))  # 返回


def dump_json(path, obj):
    """写 JSON（保留中文；numpy 类型转为 Python 类型）。"""
    with open(path, "w", encoding="utf-8") as f:  # 打开
        json.dump(obj, f, ensure_ascii=False, default=_np_conv)  # 写入


def refuse(msg):
    """拒绝运行：打印原因并以退出码 2 结束。"""
    print("已拒绝：" + msg, flush=True); sys.exit(2)  # 退出


# ---------------------------------------------------------------- 数据缓存
def data_file_hashes(subjects, params):
    """真实数据原始文件的哈希（每人 EEG、NIRS 各 cnt.mat、mrk.mat）。"""
    from mlpipe.params import file_sha256  # 哈希
    d, hashes = params["data"], {}  # 路径模板、结果
    for s in subjects:  # 逐名被试
        for mod, tpl in (("EEG", d["eeg_path_template"]), ("NIRS", d["nirs_path_template"])):  # 两种信号
            for name in ("cnt.mat", "mrk.mat"):  # 文件
                hashes[f"subject{s:02d}_{mod}_{name}"] = file_sha256(os.path.join(d["raw_root"], tpl.format(subject=s), name))  # 哈希
    return hashes  # 返回


def build_cache(args, params, chmap, cache_dir):
    """读取或合成全部被试，提取网络输入，存成一个 npz（工作进程直接读取）。返回缓存身份。"""
    from mlpipe import data_io, synthetic as SY  # 第一阶段
    from dlpipe import inputs as IN, evaluate as DE  # 第二阶段
    data = {}  # 数据
    for s in args.subjects:  # 逐名被试
        if args.synthetic:  # 合成
            sess = SY.make_subject(s, params, seed=1000 + s, eeg_effect=args.syn_eeg_effect, nirs_effect=args.syn_nirs_effect)  # 合成三段
        else:  # 真实（只读）
            sess = data_io.load_subject(params["data"]["raw_root"], s, params)  # 读取
        data[s] = IN.build_dl_subject(sess, params, chmap)  # 网络输入
        print(f"  被试 {s:02d} 输入已提取", flush=True)  # 进度
    hashes = {} if args.synthetic else data_file_hashes(args.subjects, params)  # 原始文件哈希
    pool = DE.Pool(data)  # 数据池
    os.makedirs(cache_dir, exist_ok=True)  # 目录
    np.savez(os.path.join(cache_dir, "pool.npz"), **{"t__" + k: v for k, v in pool.t.items()}, **{"x__" + k: v for k, v in pool.x.items()})  # 写出
    ident = {"subjects": args.subjects, "synthetic": args.synthetic, "data_files_sha256": hashes,
             "synthetic_effects": [args.syn_eeg_effect, args.syn_nirs_effect] if args.synthetic else None,
             "pool_sha256": sha_file(os.path.join(cache_dir, "pool.npz"))}  # 缓存身份
    dump_json(os.path.join(cache_dir, "cache_identity.json"), ident)  # 写出
    return ident  # 返回


def check_cache(args, params, cache_dir):
    """续跑复用缓存前的核对：缓存文件完好，且被试、合成标记、合成效应与本次请求一致；真实数据重新计算原始文件哈希。返回缓存身份。"""
    cache_id = json.load(open(os.path.join(cache_dir, "cache_identity.json"), encoding="utf-8"))  # 读取
    if sha_file(os.path.join(cache_dir, "pool.npz")) != cache_id["pool_sha256"]:  # 缓存损坏
        refuse("数据缓存与其身份记录不符。")  # 退出
    want = {"subjects": args.subjects, "synthetic": args.synthetic,
            "synthetic_effects": [args.syn_eeg_effect, args.syn_nirs_effect] if args.synthetic else None}  # 本次请求
    for k, v in want.items():  # 逐项
        if canon(cache_id.get(k)) != canon(v):  # 不一致
            refuse(f"数据缓存的 {k} 与本次请求不一致（缓存 {cache_id.get(k)}，请求 {v}）。")  # 退出
    if not args.synthetic and canon(cache_id["data_files_sha256"]) != canon(data_file_hashes(args.subjects, params)):  # 原始文件已变
        refuse("真实数据原始文件的哈希与缓存记录不一致。")  # 退出
    return cache_id  # 返回


def load_pool(cache_dir):
    """从缓存读回数据池。"""
    from dlpipe import evaluate as DE  # 第二阶段
    z = np.load(os.path.join(cache_dir, "pool.npz"))  # 读取
    pool = DE.Pool.__new__(DE.Pool)  # 不重新拼接
    pool.t = {k[3:]: z[k] for k in z.files if k.startswith("t__")}  # 表
    pool.x = {k[3:]: z[k] for k in z.files if k.startswith("x__")}  # 输入
    pool.subjects = sorted(int(s) for s in np.unique(pool.t["subject"]))  # 被试
    return pool  # 返回


# ---------------------------------------------------------------- 第一阶段参照（R3：训练开始前就与冻结哈希比较）
def verify_abc_reference(d, params, dlp):
    """核对 ABC 正式结果：文件哈希等于 DL-01 冻结值；来源为正式完整运行、无失败标记；两任务 × 三参照 × 29 人唯一完整；BA 有限且在 [0, 1]。
    返回（参照的被试级行, 来源记录）。任何一项不符即抛出 RuntimeError。"""
    path = os.path.join(d, "subject_metrics.csv")  # 文件
    if not os.path.exists(path) or not os.path.exists(os.path.join(d, "run_info.json")):  # 缺文件
        raise RuntimeError(f"ABC 结果目录缺少 subject_metrics.csv 或 run_info.json：{d}")  # 停止
    if os.path.exists(os.path.join(d, "FAILED.json")):  # 失败标记
        raise RuntimeError("ABC 结果目录有 FAILED.json")  # 停止
    sha, want = sha_file(path), dlp["statistics"]["phase1_reference_sha256"]  # 实际与冻结
    if sha != want:  # 不是规定的文件
        raise RuntimeError(f"ABC 参照文件哈希 {sha[:16]}… 与 DL-01 冻结值 {want[:16]}… 不一致")  # 停止
    info = json.load(open(os.path.join(d, "run_info.json"), encoding="utf-8"))  # 运行信息
    if info.get("params_sha256") != params["_sha256"] or info.get("formal_preset_analysis") is not True or sorted(info.get("subjects", [])) != sorted(params["data"]["subjects"]):  # 来源
        raise RuntimeError("ABC 结果的冻结参数、正式标记或被试与本次不一致")  # 停止
    rows = [r for r in read_csv(path) if r["config_id"] in REF_CONFIGS]  # 参照
    keys = [(r["task"], r["config_id"], int(r["subject"])) for r in rows]  # 身份
    expect = {(t, c, s) for t in ("T1", "T2") for c in REF_CONFIGS for s in params["data"]["subjects"]}  # 应有
    if len(keys) != len(set(keys)) or set(keys) != expect:  # 重复、缺行或多行
        raise RuntimeError(f"ABC 参照不是唯一完整的 2 任务 × 3 参照 × 29 人（{len(keys)} 行，唯一 {len(set(keys))}）")  # 停止
    for r in rows:  # 类型与范围
        r["subject"] = int(r["subject"]); r["all_trial_BA"] = float(r["all_trial_BA"])  # 转换
        if not (math.isfinite(r["all_trial_BA"]) and 0.0 <= r["all_trial_BA"] <= 1.0):  # 非法值
            raise RuntimeError(f"ABC 参照的 BA 非有限或超出 [0, 1]：{r['task']} {r['config_id']} 被试 {r['subject']}")  # 停止
    return rows, {"source": os.path.abspath(d), "subject_metrics_sha256": sha, "frozen_sha256": want}  # 返回


def abc_reference_rows(args_like, params, pool, real, dlp):
    """跨阶段参照：真实数据读 ABC 正式结果并完整核对（verify_abc_reference）；合成数据当场用 ABC 代码计算。"""
    from mlpipe import structures, evaluate as EV1  # 第一阶段
    from mlpipe.featuretable import take_rows  # 表
    if real:  # 真实
        return verify_abc_reference(args_like.abc_results, params, dlp)  # 核对后返回
    tables = {s: take_rows(pool.t, np.flatnonzero(pool.t["subject"] == s)) for s in pool.subjects}  # 每人的表
    rows = []  # 结果
    for st in [s for s in structures.load_structures()[0] if s["id"] in REF_CONFIGS]:  # 三个结构
        for task, runner in (("T1", EV1.run_t1), ("T2", EV1.run_t2)):  # 两个任务
            r, _ = runner(st, tables, params)  # 运行
            rows += subject_rows_of(r, task, st["id"], params)  # 被试级
    return rows, {"source": "synthetic_in_process"}  # 返回


# ---------------------------------------------------------------- 工作进程
def worker_init(cache_dir, cfg_path, kind, cpu_threads, cfg_sha):
    """工作进程初始化：读缓存与有效设置，并核对有效设置与主进程核验过的哈希一致（R1）；设定设备。kind 为 cuda 或 cpu。"""
    import torch  # 张量
    from mlpipe import params as P  # 参数
    from dlpipe import train as TR  # 第二阶段
    TR.setup_device(cpu_threads=cpu_threads)  # 确定性、精度、CPU 线程
    with open(cfg_path, encoding="utf-8") as f:  # 本次运行的有效设置
        eff = json.load(f)  # 读取
    got = hashlib.sha256(canon(eff).encode()).hexdigest()  # 工作进程实际读到的设置
    if got != cfg_sha:  # 与核验值不符
        raise RuntimeError(f"工作进程读到的有效设置与运行身份不一致（{got[:16]}… ≠ {cfg_sha[:16]}…），拒绝训练")  # 停止
    _W.update({"pool": load_pool(cache_dir), "params": P.load_params(), "dlp": eff["dlp"], "a1": eff["a1"],
               "device": torch.device("cuda" if kind == "cuda" else "cpu")})  # 保存


def run_unit(task, outer, struct, kf):
    """在工作进程中运行一个（任务、外层被试、结构）。返回可序列化的结果。"""
    import torch  # 张量
    from dlpipe import evaluate as DE  # 第二阶段
    rows, mrec, p, acc, weights = DE.run_fold(_W["pool"], struct, task, outer, _W["dlp"], _W["a1"], _W["params"], _W["device"], kf_from_b=kf)  # 运行
    buf = io.BytesIO(); torch.save(weights, buf)  # 权重序列化
    return {"task": task, "outer": outer, "struct": struct, "rows": rows, "model": mrec, "p": p.tolist(), "acc": acc.tolist(), "weights": buf.getvalue()}  # 返回


# ---------------------------------------------------------------- 外层折：按协议独立核对（R2）
def fold_name(task, outer):
    """外层折目录名。"""
    return f"{task}_s{int(outer):02d}"  # 返回


def trained_structs(routes):
    """需训练的结构（协议规定，不取自清单）。"""
    from dlpipe import config as CF  # 第二阶段
    return [s for r in routes for s in CF.ROUTE_STRUCTURES[r]]  # 返回


def expected_files(routes):
    """一个外层折应有的全部文件（不含 MANIFEST.json）。"""
    fs = []  # 结果
    for st in trained_structs(routes):  # 训练的结构：逐试验、模型记录、权重
        fs += [f"{st}_trials.csv", f"{st}_model.json", f"{st}_weights.pt"]  # 三个文件
    fs += [f"{r}-C-DEC_trials.csv" for r in routes]  # C-DEC 只有逐试验
    return sorted(fs)  # 返回


def state_sha(sd):
    """权重字典的哈希（与 evaluate.model_sha 的算法相同）。"""
    h = hashlib.sha256()  # 新建
    for k, v in sorted(sd.items()):  # 按名称排序
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())  # 计入
    return h.hexdigest()  # 返回


def verify_fold(d, task, outer, routes, params, pool, identity_sha=None):
    """按协议核对一个外层折目录：文件集合、逐试验身份与标签、接受条件、分数有限与一致、模型记录与权重一一对应、C-DEC 组合、
    路线 3 合并核对通过；identity_sha 不为 None 时还核对完成清单（身份、结构、文件哈希）。不符即抛出 RuntimeError。"""
    import torch  # 读权重
    from mlpipe import evaluate as EV  # 接受条件
    from mlpipe.featuretable import take_rows  # 表
    from dlpipe import config as CF, evaluate as DE  # 第二阶段
    name = fold_name(task, outer)  # 名称
    want = expected_files(routes)  # 应有文件
    have = sorted(set(os.listdir(d)) - {"MANIFEST.json"})  # 实有文件
    if have != want:  # 缺文件或多文件
        raise RuntimeError(f"{name} 文件集合与协议不符：缺 {sorted(set(want) - set(have))}，多 {sorted(set(have) - set(want))}")  # 停止
    if identity_sha is not None:  # 已提交的折：核对完成清单
        mp = os.path.join(d, "MANIFEST.json")  # 清单
        if not os.path.exists(mp):  # 没有完成标记
            raise RuntimeError(f"{name} 缺少完成标记")  # 停止
        m = json.load(open(mp, encoding="utf-8"))  # 读取
        if m.get("fold") != name or m.get("identity_sha256") != identity_sha:  # 名称或身份
            raise RuntimeError(f"{name} 完成清单的折名或运行身份不一致")  # 停止
        if m.get("structures") != trained_structs(routes) or sorted(m.get("files", {})) != want:  # 结构或文件清单
            raise RuntimeError(f"{name} 完成清单的结构或文件列表与协议不符")  # 停止
        for f, h in m["files"].items():  # 文件哈希
            if sha_file(os.path.join(d, f)) != h:  # 损坏
                raise RuntimeError(f"{name} 文件哈希不符：{f}")  # 停止
    _, test_rows = DE.outer_rows(pool, task, outer, params)  # 协议规定的测试行
    ttab = take_rows(pool.t, test_rows)  # 测试表
    ROWF = ["subject", "original_session", "trial_ordinal", "label", "target_session", "pair_id", "position_in_pair", "n_valid_eeg", "n_valid_nirs", "n_valid_eog"]  # 身份、标签与解释/分层字段（R2-F1）
    ident = [tuple(int(ttab[k][i]) for k in ROWF) for i in range(len(test_rows))]  # 数据池给出的应有值
    probs = {}  # 结构 → 每行概率（未接受为 None）
    for st in trained_structs(routes) + [r + "-C-DEC" for r in routes]:  # 逐结构
        rr = read_csv(os.path.join(d, f"{st}_trials.csv"))  # 逐试验
        try:
            got = [tuple(int(x[k]) for k in ROWF) for x in rr]  # 实有
        except (KeyError, ValueError):  # 缺字段或非整数
            raise RuntimeError(f"{name} {st} 的逐试验身份或解释字段缺失或非法")  # 停止
        if got != ident:  # 缺行、多行、重复、错序，或标签、对内位置、配对、目标段、有效通道数被改
            raise RuntimeError(f"{name} {st} 的逐试验身份、标签或解释字段（对内位置、配对、目标段、有效通道数）与数据池不符")  # 停止
        reasons = EV.reject_reasons(ttab, CF.need(st), params)  # 协议生成的拒绝原因
        if [x["reject_reason"] for x in rr] != [str(r) for r in reasons]:  # 拒绝原因
            raise RuntimeError(f"{name} {st} 的拒绝原因与协议不符")  # 停止
        if any(x["task"] != task or x["config_id"] != st or int(x["outer_fold"]) != int(outer) for x in rr):  # 错组
            raise RuntimeError(f"{name} {st} 的逐试验记录任务、结构或外层折不符")  # 停止
        acc = EV.accept_mask(ttab, CF.need(st), params)  # 协议规定的接受条件
        ps = []  # 概率
        for x, a in zip(rr, acc):  # 逐行
            if int(x["accepted"]) != int(a):  # 接受标记不符
                raise RuntimeError(f"{name} {st} 的接受标记与协议不符")  # 停止
            if a:  # 接受的试验：分数有限且一致
                p, s, pr = float(x["p_MA"]), float(x["score"]), int(x["prediction"])  # 概率、分数、预测
                if not (math.isfinite(p) and 0.0 <= p <= 1.0 and abs(s - (p - 0.5)) <= 1e-12 and pr == int(s > 0)):  # 非有限或不一致
                    raise RuntimeError(f"{name} {st} 有接受试验的概率、分数或预测非法")  # 停止
                ps.append(p)  # 记录
            else:  # 拒绝的试验：不得有分数
                if x["score"] != "" or x["p_MA"] != "" or x["prediction"] != "":  # 有分数
                    raise RuntimeError(f"{name} {st} 有拒绝试验带分数")  # 停止
                ps.append(None)  # 记录
        probs[st] = (rr, ps)  # 保存
        if st.endswith("C-DEC"):  # C-DEC：与本路线 A、B 的概率一致
            route = st[:2]  # 路线
            pa, pb = probs[route + "-A"][1], probs[route + "-B"][1]  # 两路概率
            for x, p, a_, b_ in zip(rr, ps, pa, pb):  # 逐行
                if p is not None and (a_ is None or b_ is None or float(x["p_MA_A"]) != a_ or float(x["p_MA_B"]) != b_ or p != 0.5 * (a_ + b_)):  # 不一致
                    raise RuntimeError(f"{name} {st} 与本路线 A、B 的概率不一致")  # 停止
            continue  # C-DEC 没有模型与权重
        mrec = json.load(open(os.path.join(d, f"{st}_model.json"), encoding="utf-8"))  # 模型记录
        if mrec.get("task") != task or mrec.get("config_id") != st or int(mrec.get("outer_fold", -1)) != int(outer) or int(mrec.get("n_test", -1)) != len(test_rows):  # 身份
            raise RuntimeError(f"{name} {st} 的模型记录身份不符")  # 停止
        if any(x["model_sha"] != mrec["model_sha256"][:16] or int(x["chosen_candidate"]) != int(mrec["chosen_candidate"]["index"]) or int(x["chosen_epochs"]) != int(mrec["chosen_epochs"]) for x in rr):  # 逐试验与模型对应
            raise RuntimeError(f"{name} {st} 的逐试验记录与模型记录不对应")  # 停止
        sd = torch.load(os.path.join(d, f"{st}_weights.pt"), weights_only=False)  # 权重
        if state_sha(sd) != mrec["model_sha256"]:  # 权重与模型记录
            raise RuntimeError(f"{name} {st} 的权重与模型记录的哈希不符")  # 停止
        if st.startswith("R3"):  # 路线 3：合并核对须通过
            mc = mrec.get("deploy_merge_check") or {}  # 记录
            if not (mc.get("pass") is True and mc.get("outputs_finite") is True):  # 不通过或缺失
                raise RuntimeError(f"{name} {st} 的部署合并核对不通过或缺失")  # 停止
    if "R1" in routes:  # R1-C-FEAT 的 Kf 须沿用同折 R1-B 的选择
        kb = json.load(open(os.path.join(d, "R1-B_model.json"), encoding="utf-8"))["chosen_candidate"]["Kf"]  # R1-B 的 Kf
        mc_ = json.load(open(os.path.join(d, "R1-C-FEAT_model.json"), encoding="utf-8"))  # R1-C-FEAT
        if mc_.get("kf_from_R1-B") != kb or mc_["chosen_candidate"]["Kf"] != kb:  # 不符
            raise RuntimeError(f"{name} R1-C-FEAT 的 Kf 未沿用同折 R1-B 的选择")  # 停止


def commit_fold(out, task, outer, results, routes, params, pool, identity_sha):
    """写临时目录 → 计算 C-DEC → 按协议独立核对 → 清单 → 原子重命名。核对不通过则抛出异常，不产生完成目录。"""
    from dlpipe import evaluate as DE  # 第二阶段
    name = fold_name(task, outer)  # 名称
    tmp = os.path.join(out, "folds", name + ".tmp")  # 临时目录
    if os.path.exists(tmp):  # 残留
        shutil.rmtree(tmp)  # 清掉
    os.makedirs(tmp)  # 新建
    for st, r in results.items():  # 逐结构
        write_csv(os.path.join(tmp, f"{st}_trials.csv"), r["rows"])  # 逐试验
        dump_json(os.path.join(tmp, f"{st}_model.json"), r["model"])  # 模型记录
        with open(os.path.join(tmp, f"{st}_weights.pt"), "wb") as f:  # 权重
            f.write(r["weights"])  # 写入
    for route in routes:  # C-DEC
        a, b = results[route + "-A"], results[route + "-B"]  # 两路
        rows = DE.dec_rows(pool, task, outer, route, np.asarray(a["p"]), np.asarray(b["p"]), params)  # 组合
        write_csv(os.path.join(tmp, f"{route}-C-DEC_trials.csv"), rows)  # 写出
    verify_fold(tmp, task, outer, routes, params, pool)  # 按协议核对（不通过则抛出，临时目录留作证据，下次启动时标为废弃）
    files = sorted(os.listdir(tmp))  # 文件
    manifest = {"fold": name, "identity_sha256": identity_sha, "structures": trained_structs(routes), "files": {f: sha_file(os.path.join(tmp, f)) for f in files},
                "committed_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # 清单
    dump_json(os.path.join(tmp, "MANIFEST.json"), manifest)  # 完成标记
    os.replace(tmp, os.path.join(out, "folds", name))  # 原子重命名


def check_committed(out, task, outer, routes, params, pool, identity_sha):
    """核对一个已完成折是否可复用：无失败标记，且 verify_fold 全部通过。返回 (是否可复用, 原因)。"""
    d = os.path.join(out, "folds", fold_name(task, outer))  # 目录
    if os.path.exists(os.path.join(d, "FAILED.json")):  # 失败标记
        return False, "有失败标记"  # 不复用
    try:
        verify_fold(d, task, outer, routes, params, pool, identity_sha)  # 独立核对
    except Exception as exc:  # 任何不符
        return False, str(exc)  # 不复用
    return True, ""  # 可复用


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="第二阶段深度学习（DL-01 v1.1 + 增补件 A1 + 补充说明 S1）")  # 命令行
    ap.add_argument("--out", required=True, help="输出目录；用 --resume 时为已有目录")  # 输出
    ap.add_argument("--resume", action="store_true", help="断点续跑：只复用身份一致、独立核对通过的已完成外层折")  # 续跑
    ap.add_argument("--routes", nargs="+", default=["R1", "R2", "R3"], choices=["R1", "R2", "R3"], help="要运行的路线")  # 路线
    ap.add_argument("--tasks", nargs="+", default=["T1", "T2"], choices=["T1", "T2"], help="任务")  # 任务
    ap.add_argument("--subjects", nargs="+", type=int, default=None, help="被试；默认合成 1–5、真实 29 人")  # 被试
    ap.add_argument("--synthetic", action="store_true", help="合成数据（不读真实文件）")  # 合成
    ap.add_argument("--syn-eeg-effect", type=float, default=0.5); ap.add_argument("--syn-nirs-effect", type=float, default=0.5)  # 合成效应
    ap.add_argument("--nonformal-epochs", type=int, nargs=2, default=None, metavar=("MAX", "CONTROL"), help="只在合成模式下允许：缩短最大轮数与对照轮数（结果非正式）")  # 缩短
    ap.add_argument("--cpu-workers", type=int, default=6, help="CPU 工作进程数")  # CPU 进程数
    ap.add_argument("--cpu-threads", type=int, default=2, help="每个 CPU 工作进程的线程数（固定并记录）")  # 线程
    ap.add_argument("--window", type=int, default=3, help="同时打开的外层折数")  # 窗口
    ap.add_argument("--power-grace-seconds", type=int, default=300, help="断电保护：用电池持续多少秒后暂停训练（插回电源自动继续）")  # 断电保护
    ap.add_argument("--no-power-guard", action="store_true", help="关闭断电保护")  # 关闭
    ap.add_argument("--abc-results", default=None, help="ABC 正式结果目录（真实数据时用于跨阶段比较）")  # ABC
    ap.add_argument("--user-approved-real-training", action="store_true", help="代码审核通过且用户批准后才能加")  # 安全开关
    ap.add_argument("--non-formal-subset", action="store_true", help="真实数据只跑部分被试、路线或任务时必须加")  # 子集
    ap.add_argument("--formal-part", choices=["R1R2", "R3"], default=None, help="S1-3 分段正式运行：R1R2 = 路线 1、2；R3 = 路线 3（跑完用 merge_dl_parts.py 合并）")  # 分段
    args = ap.parse_args()  # 解析

    from mlpipe import params as P, data_io  # 第一阶段
    from dlpipe import config as CF, train as TR, power  # 第二阶段
    params = P.load_params(); chmap = data_io.load_channel_map()  # 冻结参数与通道映射
    dlp = CF.load_dl_params(); a1 = CF.load_a1_params()  # DL-01 与 A1
    try:
        s1 = CF.load_s1()  # S1：缺失或改动即拒绝（合成与真实都要求）
    except RuntimeError as exc:  # 不符
        refuse(str(exc))  # 退出
    frozen = list(params["data"]["subjects"])  # 29 人
    args.subjects = sorted(args.subjects or (list(range(1, 6)) if args.synthetic else frozen))  # 被试
    real = not args.synthetic  # 是否真实数据
    if args.nonformal_epochs and real:  # 缩短轮数只在合成模式
        refuse("--nonformal-epochs 只能用于合成数据。")  # 退出
    if real and not args.user_approved_real_training:  # 安全开关
        refuse("在真实数据上训练需要代码审核通过和用户批准，并加上 --user-approved-real-training。")  # 退出
    if real and not a1["_frozen"]:  # A1 须已冻结
        refuse("增补件 A1 尚未冻结或哈希与登记不一致，不能正式运行。")  # 退出
    if real and os.environ.get(power.OVERRIDE_ENV):  # 自检用的电源替代不得用于真实数据
        refuse(f"环境变量 {power.OVERRIDE_ENV} 只供自检，真实数据运行时必须清除。")  # 退出
    part_routes = {"R1R2": ["R1", "R2"], "R3": ["R3"]}  # S1-3 的两段
    if args.formal_part and args.routes != part_routes[args.formal_part]:  # 分段与路线不符
        refuse(f"--formal-part {args.formal_part} 要求 --routes {' '.join(part_routes[args.formal_part])}。")  # 退出
    full_routes = args.routes == ["R1", "R2", "R3"] or args.formal_part is not None  # 全部路线，或 S1-3 的一段
    full = args.subjects == sorted(frozen) and full_routes and args.tasks == ["T1", "T2"]  # 完整范围
    if real and not full and not args.non_formal_subset:  # 子集
        refuse("真实数据只跑部分范围时必须加 --non-formal-subset。")  # 退出
    if real and not args.abc_results:  # ABC 参照
        refuse("真实数据需要 --abc-results。")  # 退出
    abc_sha = None  # ABC 参照身份
    if real:  # R3：训练开始前就核对 ABC 参照
        try:
            _, abc_src = verify_abc_reference(args.abc_results, params, dlp)  # 核对
            abc_sha = abc_src["subject_metrics_sha256"]  # 已核对的哈希
        except RuntimeError as exc:  # 不符
            refuse(str(exc))  # 退出
    if args.resume:  # 续跑须已有目录
        if not os.path.exists(os.path.join(args.out, "run_identity.json")):  # 没有
            refuse("--resume 需要已有的输出目录。")  # 退出
    elif os.path.exists(args.out) and os.listdir(args.out):  # 新运行须空目录
        refuse("输出目录非空。续跑请加 --resume。")  # 退出
    eff_dlp = copy.deepcopy(dlp)  # 本次有效设置
    if args.nonformal_epochs:  # 合成模式缩短
        eff_dlp["training"]["max_epochs"], eff_dlp["controls"]["fixed_setting"]["epochs"] = args.nonformal_epochs  # 覆盖
    eff = {"dlp": eff_dlp, "a1": a1, "s1": s1}  # 工作进程消费的完整有效设置
    eff_sha = hashlib.sha256(canon(eff).encode()).hexdigest()  # 其哈希（进入运行身份）
    cache_dir = os.path.join(args.out, "cache")  # 缓存
    cfg_path = os.path.join(args.out, "effective_config.json")  # 有效设置
    if args.resume:  # R1：续跑时有效设置文件须与本次从冻结协议构造的设置逐项一致
        if not os.path.exists(cfg_path) or canon(json.load(open(cfg_path, encoding="utf-8"))) != canon(eff):  # 缺失或被改
            refuse("输出目录中的 effective_config.json 与本次从冻结协议构造的有效设置不一致（或缺失），不续跑。")  # 退出
    os.makedirs(os.path.join(args.out, "folds"), exist_ok=True)  # 目录

    import torch  # 版本与设备
    TR.setup_device(cpu_threads=args.cpu_threads)  # 主进程同样设置（记录环境用）
    env = TR.environment()  # 环境
    code = {os.path.relpath(f, HERE).replace(os.sep, "/"): sha_file(f) for f in sorted(glob.glob(os.path.join(HERE, "mlpipe", "*.py")) + glob.glob(os.path.join(HERE, "dlpipe", "*.py"))) + [os.path.join(HERE, "run_dl.py")]}  # 代码哈希
    print("一、数据缓存", flush=True)  # 阶段
    if args.resume and os.path.exists(os.path.join(cache_dir, "cache_identity.json")):  # 续跑：复用缓存并核对
        cache_id = check_cache(args, params, cache_dir)  # 核对
    else:  # 新建
        cache_id = build_cache(args, params, chmap, cache_dir)  # 缓存
    identity = {"code_files_sha256": code, "dl_params_sha256": dlp["_sha256"], "a1_sha256": a1["_sha256"], "a1_frozen": a1["_frozen"],
                "s1_sha256": s1["_sha256"], "s1_overrides": s1["overrides"], "effective_config_sha256": eff_sha,
                "train01_params_sha256": params["_sha256"], "channel_map_sha256": chmap["_sha256"], "cache": cache_id,
                "environment": env, "cpu_workers": args.cpu_workers, "cpu_threads": args.cpu_threads, "routes": args.routes, "tasks": args.tasks,
                "effective_training": eff_dlp["training"], "effective_controls": eff_dlp["controls"], "abc_reference_sha256": abc_sha,
                "abc_results_path": os.path.abspath(args.abc_results) if args.abc_results else None,
                "cpu_structures": sorted(CF.CPU_STRUCTURES), "dl_code_version": dlpipe.DL_CODE_VERSION,
                "formal_part": args.formal_part, "subjects": args.subjects, "synthetic": args.synthetic}  # 运行身份
    identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()  # 身份哈希
    if args.resume:  # 续跑：身份必须一致
        old = json.load(open(os.path.join(args.out, "run_identity.json"), encoding="utf-8"))  # 旧身份
        if old["identity_sha256"] != identity_sha:  # 不一致
            refuse("本次运行身份与原运行不一致（代码、参数、数据、环境或实现后端已改变），不续跑。")  # 退出
    else:  # 新运行：写身份与有效设置
        dump_json(os.path.join(args.out, "run_identity.json"), {"identity_sha256": identity_sha, "identity": identity, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")})  # 写出
        dump_json(cfg_path, eff)  # 写出

    pool = load_pool(cache_dir)  # 数据池（核对外层折用）
    folds = [(t, s) for t in args.tasks for s in args.subjects]  # 全部外层折
    done = set()  # 已完成
    attempts = os.path.join(args.out, "attempts.jsonl")  # 尝试记录
    for t, s in folds:  # 核对已完成折
        name = fold_name(t, s)  # 名称
        if os.path.exists(os.path.join(args.out, "folds", name)):  # 已有正式目录
            ok, why = check_committed(args.out, t, s, args.routes, params, pool, identity_sha)  # 独立核对
            if not ok:  # 不能复用
                refuse(f"已完成折 {name} 不能复用：{why}。请人工检查，不混用旧文件。")  # 退出
            done.add((t, s))  # 复用
        tmp = os.path.join(args.out, "folds", name + ".tmp")  # 未完成的临时目录
        if os.path.exists(tmp):  # 中断时留下的
            ab = tmp[:-4] + f".abandoned_{time.strftime('%Y%m%d_%H%M%S')}"  # 标记为废弃
            os.rename(tmp, ab)  # 改名，不再使用
            with open(attempts, "a", encoding="utf-8") as f:  # 记录尝试
                f.write(json.dumps({"fold": name, "event": "abandoned_incomplete_tmp", "moved_to": os.path.basename(ab), "at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")  # 写入
    todo = [f for f in folds if f not in done]  # 待运行
    print(f"二、训练：共 {len(folds)} 折，复用 {len(done)} 折，待运行 {len(todo)} 折", flush=True)  # 阶段
    power_info = {"guard_enabled": not args.no_power_guard, "grace_seconds": args.power_grace_seconds, "events_file": "power_events.jsonl"}  # 断电保护设置（不进入数值身份）
    if todo:  # 有待运行的折
        guard = None if args.no_power_guard else power.PowerGuard(args.out, grace=args.power_grace_seconds).start()  # 必须在创建工作进程前启动（环境变量要被继承）
        try:
            run_folds(args, todo, cache_dir, cfg_path, eff_sha, params, pool, identity_sha, attempts)  # 训练
        finally:
            if guard:  # 收尾
                guard.stop()  # 停止监视
                power_info["paused_seconds_this_invocation"] = guard.paused_total  # 本次调用的累计暂停（墙钟）
                if guard.paused_total:  # 有过暂停
                    print(f"  [断电保护] 本次累计暂停 {guard.paused_total:.0f} 秒", flush=True)  # 汇报
    print("三、汇总", flush=True)  # 阶段
    finalize(args, params, dlp, a1, pool, real, full, identity_sha, power_info)  # 汇总


def run_folds(args, todo, cache_dir, cfg_path, eff_sha, params, pool, identity_sha, attempts):
    """调度：GPU 一个工作进程、CPU 若干工作进程；同时打开 window 个外层折；R1-C-FEAT 在同折 R1-B 完成后提交；每折完成即核对并提交。"""
    import multiprocessing as mp  # 多进程
    from dlpipe import config as CF  # 第二阶段
    ctx = mp.get_context("spawn")  # Windows 用 spawn
    gpu = cf.ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(cache_dir, cfg_path, "cuda", args.cpu_threads, eff_sha))  # GPU 进程
    cpu = cf.ProcessPoolExecutor(args.cpu_workers, mp_context=ctx, initializer=worker_init, initargs=(cache_dir, cfg_path, "cpu", args.cpu_threads, eff_sha))  # CPU 进程
    structs = trained_structs(args.routes)  # 每折的结构
    queue = list(todo)  # 待打开的折
    open_ = {}  # 已打开：折 → {结构: 结果}
    futs = {}  # 未来对象 → (折, 结构)
    t_start = time.time()  # 计时

    def submit(fold, st, kf=None):  # 提交一个单元
        ex = cpu if CF.device_kind(st) == "cpu" else gpu  # 设备
        futs[ex.submit(run_unit, fold[0], fold[1], st, kf)] = (fold, st)  # 提交

    def open_next():  # 打开下一折
        fold = queue.pop(0)  # 取出
        open_[fold] = {}  # 结果
        with open(attempts, "a", encoding="utf-8") as f:  # 记录尝试
            f.write(json.dumps({"fold": fold_name(*fold), "event": "started", "at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")  # 写入
        for st in structs:  # 不依赖其他结构的先提交
            if st != "R1-C-FEAT":  # R1-C-FEAT 等 R1-B
                submit(fold, st)  # 提交

    try:
        while queue and len(open_) < args.window:  # 初始窗口
            open_next()  # 打开
        while futs:  # 直到全部完成
            done, _ = cf.wait(list(futs), return_when=cf.FIRST_COMPLETED)  # 等任一完成
            for fu in done:  # 逐个
                fold, st = futs.pop(fu)  # 对应
                res = fu.result()  # 结果（训练失败、数值检查失败会在此抛出）
                open_[fold][st] = res  # 保存
                if st == "R1-B" and "R1-C-FEAT" in structs:  # 提交依赖它的 R1-C-FEAT
                    submit(fold, "R1-C-FEAT", res["model"]["chosen_candidate"]["Kf"])  # 沿用 Kf
                if set(open_[fold]) == set(structs):  # 该折全部完成
                    commit_fold(args.out, fold[0], fold[1], open_.pop(fold), args.routes, params, pool, identity_sha)  # 核对并提交
                    print(f"  已提交 {fold_name(*fold)}（用时 {time.time() - t_start:.0f} 秒）", flush=True)  # 进度
                    if queue:  # 打开下一折
                        open_next()  # 打开
    except Exception as exc:  # 训练失败或其他错误
        for fold in open_:  # 未提交的折写失败记录（在临时目录外的失败日志里）
            with open(attempts, "a", encoding="utf-8") as f:  # 记录
                f.write(json.dumps({"fold": fold_name(*fold), "event": "failed_uncommitted", "error": str(exc), "at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")  # 写入
        dump_json(os.path.join(args.out, "FAILED.json"), {"error": str(exc), "at": time.strftime("%Y-%m-%d %H:%M:%S")})  # 失败记录
        gpu.shutdown(cancel_futures=True); cpu.shutdown(cancel_futures=True)  # 停止
        print("已停止：" + str(exc), flush=True); sys.exit(3)  # 退出
    gpu.shutdown(); cpu.shutdown()  # 关闭


# ---------------------------------------------------------------- 汇总（从核对过的外层折重新计算）
def subject_rows_of(rows, task, cid, params):
    """由逐试验记录算被试级指标（与第一阶段相同）。rows 中 score 为空表示被拒绝。"""
    from mlpipe import metrics as MT  # 指标
    by = {}  # 按被试
    for r in rows:  # 逐行
        by.setdefault(int(r["subject"]), []).append(r)  # 归组
    out = []  # 结果
    for s, rs in sorted(by.items()):  # 逐被试
        y = np.array([int(r["label"]) for r in rs]); acc = np.array([int(r["accepted"]) for r in rs]).astype(bool)  # 标签与接受
        sc = np.array([float(r["score"]) if r["score"] != "" else np.nan for r in rs]); pos = np.array([int(r["position_in_pair"]) for r in rs])  # 分数与位置
        m = MT.subject_metrics(y, sc, acc, pos, params); m.update({"task": task, "config_id": cid, "subject": s})  # 指标
        out.append(m)  # 加入
    return out  # 返回


def configs_of(routes):
    """全部结构（训练的 + C-DEC）。"""
    return trained_structs(routes) + [r + "-C-DEC" for r in routes]  # 返回


def collect(out, tasks, routes, subjects, params):
    """从外层折目录收集：每个（任务, 结构）的逐试验与模型记录，以及被试级指标。调用前须已核对全部外层折。"""
    trials, models, subject_rows = {}, {}, []  # 结果
    for task in tasks:  # 逐任务
        for cid in configs_of(routes):  # 逐结构
            rows, ms = [], []  # 合并
            for s in subjects:  # 逐外层折
                d = os.path.join(out, "folds", fold_name(task, s))  # 目录
                rows += read_csv(os.path.join(d, f"{cid}_trials.csv"))  # 逐试验
                mp_ = os.path.join(d, f"{cid}_model.json")  # 模型记录
                if not cid.endswith("C-DEC"):  # C-DEC 没有
                    ms.append(json.load(open(mp_, encoding="utf-8")))  # 加入
            trials[(task, cid)] = rows  # 保存
            if ms:  # 有模型记录
                models[(task, cid)] = ms  # 保存
            subject_rows += subject_rows_of(rows, task, cid, params)  # 被试级
    return trials, models, subject_rows  # 返回


SUMMARY_COLS = ["all_trial_BA", "all_trial_accuracy", "all_trial_macro_F1", "coverage_BL", "coverage_MA", "all_trial_BA_position1", "all_trial_BA_position2",
                "position1_coverage_BL", "position1_coverage_MA", "position2_coverage_BL", "position2_coverage_MA"]  # 与第一阶段相同的 11 项


def summary_rows(subject_rows, tasks, configs, params):
    """结构级汇总。"""
    from mlpipe import metrics as MT  # 指标
    out = []  # 结果
    for task in tasks:  # 逐任务
        for cid in configs:  # 逐结构
            ms = [m for m in subject_rows if m["task"] == task and m["config_id"] == cid]  # 被试级
            for c in SUMMARY_COLS:  # 逐指标
                sm = MT.summarize([m.get(c, np.nan) for m in ms], params); sm.update({"task": task, "config_id": cid, "metric": c}); out.append(sm)  # 汇总
    return out  # 返回


def resources(out, models, tasks, subjects, dlp, a1):
    """资源记录（R6）：按任务、结构分别记录；参数量、乘加、单线程推理耗时取该任务第一个外层折的选定模型（标明折号，仅为示例）；
    训练历时为各单元墙钟历时之和，含排队、并行争用与断电保护暂停，跨进程相加既不是整个实验的墙钟时间，也不是 CPU 活跃时间或能耗。"""
    import torch  # 推理计时
    from dlpipe import config as CF, nets  # 第二阶段
    torch.set_num_threads(1)  # CPU 单线程
    cfg = CF.net_cfg(dlp, a1)  # 网络设置
    res = {"by_task": {}}  # 结果
    for (task, cid), ms in models.items():  # 逐任务、结构
        m0, s0 = ms[0], subjects[0]  # 示例：第一个外层折
        net = nets.build(cid, m0["chosen_candidate"], cfg).eval()  # 结构
        net.load_state_dict(torch.load(os.path.join(out, "folds", fold_name(task, s0), f"{cid}_weights.pt"), weights_only=False))  # 权重
        dm = nets.deploy_model(net)  # 部署形式
        xs = [torch.zeros(1, 1, *s) for s in nets.input_shapes(cid)]  # 一次试验
        with torch.no_grad():  # 计时
            for _ in range(5): dm(*xs)  # 预热
            t0 = time.perf_counter()
            for _ in range(50): dm(*xs)
            per_trial = (time.perf_counter() - t0) / 50  # 第 50 次前向后立即计时（R6-F1：不含参数量、乘加统计）
        wall = sum(m["seconds_inner_selection"] + m["seconds_final_fit"] for m in ms)  # 墙钟历时之和
        paused = sum(m.get("paused_seconds_inner_selection", 0.0) + m.get("paused_seconds_final_fit", 0.0) for m in ms)  # 各工作进程实测的暂停等待
        res["by_task"].setdefault(task, {})[cid] = {
            "example_outer_fold": int(s0), "example_chosen_candidate": m0["chosen_candidate"]["index"],
            "example_deployed_parameters": nets.deployed_params(net), "example_macs_network_layers": nets.macs(net, cid),
            "example_cpu_single_thread_seconds_per_trial": per_trial,
            "chosen_candidate_by_outer": {int(m["outer_fold"]): m["chosen_candidate"]["index"] for m in ms},
            "deploy_merge_check_by_outer": {int(m["outer_fold"]): m["deploy_merge_check"] for m in ms if m.get("deploy_merge_check")},
            "n_outer_folds": len(ms), "unit_wall_seconds_sum": float(wall), "recorded_pause_seconds_sum": float(paused),
            "unit_wall_seconds_minus_recorded_pauses_sum": float(wall - paused)}  # 记录
    res["note"] = ("按任务、结构分别记录。example_* 只来自该任务第一个外层折的选定模型，不代表其他折。乘加只计网络层；除法、开方、抽取、访存另计。"
                   "CPU 单线程耗时不代表 ESP32-S3 的耗时或能耗；能量未实测。unit_wall_seconds_sum 为各训练单元墙钟历时之和，含排队、并行争用与断电保护暂停；"
                   "各单元在不同设备、不同进程上并行，相加不是整个实验的墙钟时间、CPU 活跃时间或能耗，不能直接用来比较架构效率。"
                   "recorded_pause_seconds_sum 为各工作进程实测的暂停等待之和；扣除后的值仍含并行争用。")  # 说明
    return res  # 返回


def finalize(args, params, dlp, a1, pool, real, full, identity_sha, power_info):
    """全部外层折完成后的汇总：先重新核对全部外层折，再从中重新计算全部输出；run_info.json 最后写，作为成功标记。"""
    from dlpipe import stats as STS  # 统计
    out = args.out  # 输出
    for t in args.tasks:  # 先核对
        for s in args.subjects:
            ok, why = check_committed(out, t, s, args.routes, params, pool, identity_sha)  # 独立核对
            if not ok:  # 不符
                raise RuntimeError(f"汇总前核对失败：{fold_name(t, s)}：{why}")  # 停止
    for sub in ("trials", "models", "weights"):  # 子目录
        os.makedirs(os.path.join(out, sub), exist_ok=True)  # 建立
    trials, models, subject_rows = collect(out, args.tasks, args.routes, args.subjects, params)  # 收集
    for (task, cid), rows in trials.items():  # 逐试验
        write_csv(os.path.join(out, "trials", f"{task}_{cid}.csv"), rows)  # 写出
    for (task, cid), ms in models.items():  # 模型记录与权重
        dump_json(os.path.join(out, "models", f"{task}_{cid}.json"), ms)  # 写出
        for m in ms:  # 权重副本
            shutil.copy2(os.path.join(out, "folds", fold_name(task, m["outer_fold"]), f"{cid}_weights.pt"), os.path.join(out, "weights", f"{task}_{cid}_s{int(m['outer_fold']):02d}.pt"))  # 复制
    write_csv(os.path.join(out, "subject_metrics.csv"), subject_rows)  # 写出
    write_csv(os.path.join(out, "summary.csv"), summary_rows(subject_rows, args.tasks, configs_of(args.routes), params))  # 写出
    ref_rows, ref_src = abc_reference_rows(args, params, pool, real, dlp)  # 跨阶段参照（真实数据再次完整核对）
    expected = args.subjects if not real else list(params["data"]["subjects"])  # 应有被试
    write_csv(os.path.join(out, "reference_subject_metrics.csv"), ref_rows)  # 保存
    allrows = subject_rows + ref_rows  # 合并
    if "R1" in args.routes:  # 路线 1 的确认性检验族
        fam = STS.confirmatory_family(allrows, expected, params); fam["reference_source"] = ref_src; fam["formal_preset_analysis"] = bool(real and full)  # 计算
        dump_json(os.path.join(out, "confirmatory_tests_R1.json"), fam)  # 写出
    ex = STS.exploratory(allrows, expected, params, args.routes); ex["reference_source"] = ref_src  # 探索性
    dump_json(os.path.join(out, "exploratory_comparisons.json"), ex)  # 写出
    dump_json(os.path.join(out, "resources.json"), resources(out, models, args.tasks, args.subjects, dlp, a1))  # 资源
    info = json.load(open(os.path.join(out, "run_identity.json"), encoding="utf-8"))  # 身份
    info.update({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "formal_preset_analysis": bool(real and full), "synthetic": not real, "power_guard": power_info})  # 运行信息
    dump_json(os.path.join(out, "run_info.json"), info)  # 写出（成功标记）
    print(f"完成。结果在 {out}", flush=True)  # 提示


if __name__ == "__main__":  # 作为脚本运行时
    main()  # 进入主流程
