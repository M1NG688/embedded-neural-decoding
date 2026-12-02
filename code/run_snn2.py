"""SNN-02 正式运行入口（补充方案 v0.3.1，绑定 SHA-256 6727f57f…）。
流程：数据缓存（第二阶段网络输入 + S2A-II 频带信号，逐数组哈希绑定）→ 运行身份（代码、方案、预算、第二阶段来源、缓存）→
按 (任务, 外层折) 多进程并行（每进程 1 线程）：每折依次 S2A-I、S2A-II、S2B-I、S2B-II → C-FEAT-I、C-FEAT-II（继承同折 A、B 的选择）→ C-DEC 两个；
每次拟合持久化提交（续跑复用，身份或哈希不符即停止）；每折结果写完后最后写清单（提交标记）→ 全部完成后汇总：被试级 BA、16 项探索性检验、
逐折运算比值与上板选择。状态按 MING 协议 v1 的 file 方式原子发布到 <输出>/ming_status.json；暂停沿用本项目控制目录（control\\EFF）的安全点。
故障即停止：任何一折失败，停止派发，状态写 failed，以非零退出。
用法：
  合成冒烟：python run_snn2.py --synthetic --subjects 1,2,3,4,5 --budget <预算.json> --out <目录>
  正式：    python run_snn2.py --budget <审核并经用户批准的预算.json> --dl-dir <第二阶段 R1R2 正式结果目录> --out <目录>"""
import argparse  # 命令行
import csv  # 逐试次表
import datetime  # 时间
import glob  # 文件
import hashlib  # 哈希
import io  # 权重序列化
import json  # 读写
import os  # 路径
import sys  # 退出码
import time  # 计时
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait  # 多进程
import numpy as np  # 数组

HERE = os.path.dirname(os.path.abspath(__file__))  # code 目录
sys.path.insert(0, HERE)  # 导入项目包
import snn2pipe  # 平台路径迁移
from snn2pipe import SNN2_CODE_VERSION, PLAN_SHA256  # 版本与方案哈希
from snnpipe import runtime as RT  # 原子写入、暂停
from snn2pipe import control as CT  # 带重试的暂停确认（Windows 共享冲突）
import migration as MG  # 本次一次性截止迁移的固定清单、快照与来源记录（不是通用迁移框架）

_W = {}  # 工作进程状态
INHERIT_SYNTH = {"R1-A": {"F1_D_F2": [8, 2, 16], "dropout": 0.5}, "R2-B": {"F1": 16, "F2": 32}, "R1-B": {"F1_D_F2": [4, 2, 8], "dropout": 0.25, "Kf": 25}, "sources": {"synthetic": "typical_stage2_choice"}}  # 合成冒烟的继承


def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()  # 返回


def canon(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True)  # 规范化


def code_hashes():
    """本次运行实际调用的代码的哈希：snn2pipe 全部模块、本入口，以及复用的 dlpipe、snnpipe、mlpipe 全部模块。"""
    files = [os.path.abspath(__file__)] + sorted(p for pk in ("snn2pipe", "dlpipe", "snnpipe", "mlpipe") for p in glob.glob(os.path.join(HERE, pk, "*.py")))  # 文件
    return {MG.relpath_record(p, HERE, "代码文件"): sha_file(p) for p in files}  # 返回（跨盘时明确报错）


def builder_hashes():
    """缓存构建所依赖的代码（前端与输入提取）：旧缓存不能在新前端或新参数下复用。"""
    return {k: v for k, v in code_hashes().items() if k in ("snn2pipe/inputs.py", "dlpipe/inputs.py") or k.startswith("mlpipe/")}  # 返回


def environment():
    """运行环境（续跑时必须相同）：解释器与关键库版本、每进程线程数、确定性设置。"""
    import torch, numpy, scipy, numba  # 版本
    return {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__, "numba": numba.__version__,
            "device": "cpu", "threads_per_process": 1, "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "float": "float32 网络 / float64 梯度范数与累加和"}  # 返回（确定性设置记录实际读取值）


def build_identity(args, params, dlp, cache, eff, tasks, folds, inherits, refs, workers, approval):
    """构造运行身份（纯函数；main 与 check_resume 共用，避免检查工具与正式入口各算一套）。
    身份键集合必须与旧版本完全一致：本次迁移不新增身份键，截止策略由批准文件哈希间接绑定。"""
    return {"code": code_hashes(), "environment": environment(), "code_version": SNN2_CODE_VERSION, "plan_sha256": PLAN_SHA256,
            "budget": eff["budget"], "budget_file_sha256": sha_file(args.budget), "workers": workers, "threads_per_process": 1,
            "approval_sha256": None if approval is None else sha_file(args.approval), "params_sha256": params["_sha256"], "dl_params_sha256": dlp["_sha256"],
            "cache_arrays_sha256": cache["arrays_sha256"], "cache_builder_code_sha256": cache["builder_code_sha256"], "data_files_sha256": cache["data_files_sha256"],
            "subjects": args.subjects, "tasks": tasks, "synthetic": args.synthetic, "inherit": inherits, "reference_trials_sha256": refs,
            "source_registry_sha256": None if args.synthetic else snn2pipe.SOURCE_REGISTRY_SHA256,
            "dl_models_sha256": {} if args.synthetic else {os.path.basename(p): sha_file(p) for c in ("R1-A", "R2-B", "R1-B") for p in sorted(glob.glob(os.path.join(args.dl_dir, "models", f"*_{c}.json")))}}  # 运行身份


# ---------------------------------------------------------------- 数据缓存
def build_cache(args, params, chmap, cache_dir):
    """第二阶段网络输入 + S2A-II 频带信号，按数组存成 .npy（工作进程只读映射）。返回逐数组哈希与原始文件哈希。"""
    from mlpipe import data_io, synthetic as SY  # 第一阶段
    from dlpipe import inputs as DI, evaluate as DE  # 第二阶段
    from snn2pipe import inputs as IN  # S2A-II
    data, a2t, a2r = {}, [], []  # 结果
    for s in args.subjects:
        sess = (SY.make_subject(s, params, seed=1000 + s, eeg_effect=0.5, nirs_effect=0.5) if args.synthetic
                else data_io.load_subject(params["data"]["raw_root"], s, params))  # 合成或真实（只读）
        tab, inp = DI.build_dl_subject(sess, params, chmap); t, r = IN.build_a2_subject(sess, params, chmap, tab, inp)  # 输入
        data[s] = (tab, inp); a2t.append(t); a2r.append(r)  # 收集
        print(f"  被试 {s:02d} 输入已提取", flush=True)  # 进度
    pool = DE.Pool(data)  # 数据池
    d = os.path.join(cache_dir, "npy"); os.makedirs(d, exist_ok=True)  # 目录
    for k, v in pool.t.items():
        np.save(os.path.join(d, "t__" + k + ".npy"), v)  # 表
    for k, v in pool.x.items():
        np.save(os.path.join(d, "x__" + k + ".npy"), v)  # 输入
    np.save(os.path.join(d, "x__a2_task.npy"), np.concatenate(a2t)); np.save(os.path.join(d, "x__a2_ref.npy"), np.concatenate(a2r))  # 频带信号
    raw = {} if args.synthetic else data_file_hashes(args.subjects, params)  # 原始文件哈希
    ident = {"subjects": args.subjects, "synthetic": args.synthetic, "data_files_sha256": raw, "arrays_sha256": array_hashes(cache_dir),
             "builder_code_sha256": builder_hashes(), "params_sha256": params["_sha256"]}  # 身份（绑定构建代码与参数）
    RT.write_durable(os.path.join(cache_dir, "cache_identity.json"), json.dumps(ident, ensure_ascii=False, indent=1))  # 写出
    return ident  # 返回


def data_file_hashes(subjects, params):
    from mlpipe.params import file_sha256  # 哈希
    d, out = params["data"], {}  # 路径模板
    for s in subjects:
        for mod, tpl in (("EEG", d["eeg_path_template"]), ("NIRS", d["nirs_path_template"])):
            for name in ("cnt.mat", "mrk.mat"):
                out[f"subject{s:02d}_{mod}_{name}"] = file_sha256(os.path.join(d["raw_root"], tpl.format(subject=s), name))  # 哈希
    return out  # 返回


def array_hashes(cache_dir):
    return {os.path.basename(p)[:-4]: sha_file(p) for p in sorted(glob.glob(os.path.join(cache_dir, "npy", "*.npy")))}  # 从文件实算


def check_cache(args, params, cache_dir):
    """续跑复用缓存：逐数组哈希与身份记录一致，被试与合成标记与本次请求一致；真实数据重新核对原始文件哈希。"""
    ident = json.load(open(os.path.join(cache_dir, "cache_identity.json"), encoding="utf-8"))  # 身份
    if array_hashes(cache_dir) != ident["arrays_sha256"]:
        raise RuntimeError("数据缓存的数组与身份记录不符，已停止")  # 停止
    if ident["subjects"] != args.subjects or ident["synthetic"] != args.synthetic:
        raise RuntimeError("数据缓存的被试或合成标记与本次请求不一致，已停止")  # 停止
    if ident.get("builder_code_sha256") != builder_hashes() or ident.get("params_sha256") != params["_sha256"]:
        raise RuntimeError("数据缓存由不同的前端代码或参数构建，不能复用，已停止")  # 停止
    if not args.synthetic and ident["data_files_sha256"] != data_file_hashes(args.subjects, params):
        raise RuntimeError("真实数据原始文件的哈希与缓存记录不一致，已停止")  # 停止
    return ident  # 返回


def load_pool(cache_dir):
    """以只读内存映射读回数据池（表读入内存，输入保持映射）。"""
    from dlpipe import evaluate as DE  # 数据池类
    pool = DE.Pool.__new__(DE.Pool); pool.t, pool.x = {}, {}  # 不重新拼接
    for p in sorted(glob.glob(os.path.join(cache_dir, "npy", "*.npy"))):
        k = os.path.basename(p)[:-4]; arr = np.load(p, mmap_mode="r")  # 只读映射
        if k.startswith("t__"):
            pool.t[k[3:]] = np.asarray(arr)  # 表
        else:
            pool.x[k[3:]] = arr  # 输入
    pool.subjects = sorted(int(s) for s in np.unique(pool.t["subject"]))  # 被试
    return pool  # 返回


# ---------------------------------------------------------------- 工作进程
def worker_init(cache_dir, identity, eff, out_dir, run_identity, unit_run, migration_ctx):
    """工作进程初始化：重新核对代码、环境、冻结参数与缓存都等于主进程获准的运行身份（防止进程启动之间文件变动）；1 线程。
    unit_run 是拟合单元缓存命名空间（迁移时沿用旧身份）；新单元另写逐单元来源记录，旧 COMMIT 不改写。"""
    import torch  # 张量
    torch.set_num_threads(1)  # 1 线程
    from mlpipe import params as P  # 参数
    from dlpipe import config as DCF  # 第二阶段参数
    if torch.get_num_threads() != identity["threads_per_process"]:
        raise RuntimeError("工作进程线程数与获准预算不符")  # 停止
    if code_hashes() != identity["code"] or environment() != identity["environment"]:
        raise RuntimeError("工作进程的代码或运行环境与运行身份不符，拒绝训练")  # 停止
    if P.load_params()["_sha256"] != identity["params_sha256"] or DCF.load_dl_params()["_sha256"] != identity["dl_params_sha256"] or canon(eff["dlp"]) != canon(DCF.load_dl_params()):
        raise RuntimeError("工作进程读到的冻结参数与运行身份不符，拒绝训练")  # 停止
    if array_hashes(cache_dir) != identity["cache_arrays_sha256"]:
        raise RuntimeError("工作进程看到的缓存与运行身份不符，拒绝训练")  # 停止
    import threading, psutil  # 线程、进程信息
    inst = os.environ.get(RT.ENV_INSTANCE, "none")  # 运行实例（主进程设置，工作进程继承）
    d = os.path.join(RT.control_dir(), "instances", inst); os.makedirs(d, exist_ok=True)  # 实例登记目录
    CT.write_retry(os.path.join(d, f"worker_{os.getpid()}.json"), json.dumps({"role": "worker", "pid": os.getpid(), "create_time": psutil.Process().create_time()}))  # 登记本进程（受监测路径）
    _W["idle"] = True  # 空闲
    threading.Thread(target=idle_ack_loop, daemon=True).start()  # 空闲时也能确认暂停
    _W.update({"pool": load_pool(cache_dir), "params": P.load_params(), "dlp": eff["dlp"], "budget": eff["budget"], "dl_dir": eff["dl_dir"],
               "synthetic": eff["synthetic"], "out": out_dir, "run": unit_run, "inherit": identity["inherit"]})  # 保存（继承取自获准的运行身份）
    if migration_ctx.get("active"):
        from snnpipe import units as UN  # 拟合单元的提交与复用（只包装 save，不改其内容）
        _orig_save = UN.save  # 原函数
        def _save_with_provenance(unit_dir, key, ident, record, state_dict=None):  # 新单元：先把来源记录写进 provenance，再提交单元
            MG.write_unit_provenance(out_dir, unit_dir, key, ident, identity, inst)  # 逐单元来源记录（先写，保证有 COMMIT 就有记录）
            return _orig_save(unit_dir, key, ident, record, state_dict)  # 原提交
        UN.save = _save_with_provenance  # 仅本工作进程生效


def idle_ack_loop():
    """工作进程的后台线程：本进程空闲（没有在跑外层折）时，若本项目暂停标志存在，就写本次请求的确认（沿用 SNN-01 的做法）。
    忙碌时由训练循环的安全点写确认。run_fold_job 先置忙、再检查暂停，所以空闲确认之后不会再开始计算。"""
    last = None  # 已确认的请求
    try:
        while True:
            req = RT.read_pause()  # 当前请求
            if req is not None and req != last and _W.get("idle", True) and CT.write_ack("worker-idle", req):
                last = req  # 已确认（过时未写则下一秒按新请求再试）
            if req is None:
                last = None  # 暂停结束
            time.sleep(1.0)  # 每秒一次
    except Exception as exc:  # 不让守护线程静默死亡：记录，下一个外层折开始时以故障停止
        _W["ack_error"] = f"{type(exc).__name__}: {exc}"
        print(f"空闲确认线程故障：{_W['ack_error']}", file=sys.stderr, flush=True)


def run_fold_job(task, outer):
    """一个 (任务, 外层折) 的全部臂。返回该折的全部逐试次记录、模型记录与权重。"""
    _W["idle"] = False  # 先置忙
    if _W.get("ack_error"):
        raise RuntimeError("本工作进程的空闲确认线程已故障：" + _W["ack_error"])  # 可见的故障，不假装能确认暂停
    try:
        return _run_fold_job(task, outer)  # 运行
    finally:
        _W["idle"] = True  # 空闲


def _run_fold_job(task, outer):
    import torch  # 权重
    from snn2pipe import config as C2, evaluate as E2  # SNN-02
    CT.wait_if_paused("worker")  # 安全点（暂停中则确认并等待，不开始计算）
    pool, params, dlp, budget = _W["pool"], _W["params"], _W["dlp"], _W["budget"]  # 共享
    inherit = _W["inherit"][f"{task}_s{outer:02d}"]  # 路线一继承（训练前读出、核对并写入运行身份的值）
    unit = lambda arm: os.path.join(_W["out"], "units", f"{task}_s{outer:02d}", arm)  # 拟合单元目录
    res, out = {}, {"task": task, "outer": outer, "arms": {}}  # 结果
    for arm in ("S2A-I", "S2A-II", "S2B-I", "S2B-II"):
        res[arm] = E2.run_fold(pool, arm, task, outer, dlp, params, budget, inherit, unit_dir=unit(arm), run_identity=_W["run"])  # 有内层选择的臂
    for arm, (a, b) in (("S2C-FEAT-I", ("S2A-I", "S2B-I")), ("S2C-FEAT-II", ("S2A-II", "S2B-II"))):
        ab = ((res[a][1]["chosen_candidate"], res[a][1]["chosen_epochs"]), (res[b][1]["chosen_candidate"], res[b][1]["chosen_epochs"]))  # 同折选择
        res[arm] = E2.run_fold(pool, arm, task, outer, dlp, params, budget, inherit, ab, unit_dir=unit(arm), run_identity=_W["run"])  # C-FEAT
    for arm, (rows, mrec, p, acc, w) in res.items():
        buf = io.BytesIO(); torch.save(w, buf)  # 权重
        out["arms"][arm] = {"rows": rows, "model": mrec, "weights": buf.getvalue()}  # 加入
    for arm, (a, b) in C2.DEC.items():  # 决策融合：不训练
        out["arms"][arm] = {"rows": E2.dec_fold(pool, arm, task, outer, params, res[a][2], res[b][2], res[a][0], res[b][0]), "model": None, "weights": None}  # 加入
    return out  # 返回


# ---------------------------------------------------------------- 外层折的提交与核对
def fold_dir(out, task, outer):
    return os.path.join(out, "folds", f"{task}_s{outer:02d}")  # 目录


def fold_inherit(args, task, outer):
    """本折路线一继承（主进程核验时用，与工作进程相同的来源）。"""
    from snn2pipe import config as C2  # 继承
    return INHERIT_SYNTH if args.synthetic else C2.inherit_route1(args.dl_dir, task, outer)  # 返回


def commit_fold(args, out, res, identity_sha, pool, params, dlp, budget):
    """写临时目录 → 按协议语义核验（verify_fold）→ 清单（最后写）→ 原子重命名。核验不通过则抛出，临时目录留作证据，不产生完成目录。"""
    import shutil  # 目录
    from snn2pipe import verify as VF  # 核验
    task, outer = res["task"], res["outer"]  # 折
    d = fold_dir(out, task, outer); tmp = d + ".tmp"  # 目录
    if os.path.exists(tmp):
        shutil.rmtree(tmp)  # 清掉残留
    os.makedirs(tmp)  # 新建
    for arm, v in res["arms"].items():
        buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=list(v["rows"][0].keys())); w.writeheader(); w.writerows(v["rows"])  # 逐试次
        RT.write_durable(os.path.join(tmp, f"{arm}_trials.csv"), buf.getvalue().encode("utf-8-sig"))  # 写出
        if v["model"] is not None:
            RT.write_durable(os.path.join(tmp, f"{arm}_model.json"), json.dumps(v["model"], ensure_ascii=False, indent=1, default=float).encode("utf-8"))  # 模型记录
            RT.write_durable(os.path.join(tmp, f"{arm}_weights.pt"), v["weights"])  # 权重
    VF.verify_fold(tmp, task, outer, pool, params, dlp, budget, fold_inherit(args, task, outer))  # 语义核验
    files = {f: sha_file(os.path.join(tmp, f)) for f in sorted(os.listdir(tmp))}  # 哈希
    RT.write_durable(os.path.join(tmp, "MANIFEST.json"), json.dumps({"fold": f"{task}_s{outer:02d}", "run_identity_sha256": identity_sha, "files": files}, indent=1))  # 提交标记
    os.makedirs(os.path.dirname(d), exist_ok=True); os.replace(tmp, d)  # 原子重命名


def committed(args, out, task, outer, identity_sha, pool, params, dlp, budget, migration=None):
    """已提交且完整：清单身份与文件哈希一致，并重新做全部语义核验（伪造的自洽清单、垃圾表、缺模型/权重都会被拒绝）。
    旧折只按迁移清单中固定的“路径 + MANIFEST 哈希 + 身份”接受，不对所有旧身份折泛化放行。"""
    from snn2pipe import verify as VF  # 核验
    d = fold_dir(out, task, outer)  # 目录
    if not os.path.exists(os.path.join(d, "MANIFEST.json")):
        return False  # 未提交
    rel = f"folds/{task}_s{int(outer):02d}"  # 固定清单里的相对路径
    if migration and migration.get("active"):
        fixed = {r["path"]: r for r in migration["manifest"].get("accepted_old_folds", [])}
        if rel in fixed:
            rec = fixed[rel]
            if MG.sha256_file(os.path.join(d, "MANIFEST.json")) != rec["manifest_sha256"]:
                raise RuntimeError(f"{rel} 的 MANIFEST 与迁移清单固定的哈希不符，拒绝复用")
            VF.verify_fold(d, task, outer, pool, params, dlp, budget, fold_inherit(args, task, outer), migration["old_identity_sha256"])  # 旧身份固定核验
            return True  # 旧折按固定清单接受
        m = json.load(open(os.path.join(d, "MANIFEST.json"), encoding="utf-8"))
        if m.get("run_identity_sha256") == migration["old_identity_sha256"]:
            raise RuntimeError(f"{rel} 是旧身份折，但不在迁移清单固定接受范围内，拒绝泛化接受")
    VF.verify_fold(d, task, outer, pool, params, dlp, budget, fold_inherit(args, task, outer), identity_sha)  # 核验（不符即抛出）
    return True  # 完整


def load_migration(out, identity, approval, approval_path=None):
    """启动时装载并核验一次性迁移：固定清单、审核签字、旧身份副本、旧折/旧单元完整性与新单元来源记录。
    返回 {"active": bool, "manifest":…, "old_identity_sha256":…, "unit_key":…}；没有迁移且没有旧产物时为 inactive。"""
    applied = MG.load_applied(out)  # 已应用记录（内嵌清单与审核签字）
    if applied is None:
        # 没有迁移记录：目录里不得存在与当前身份不同的旧折/旧单元，否则拒绝在未迁移状态下启动
        old_folds = [r for r in MG.scan_folds(out) if r.get("identity_sha256") != MG.identity_sha(identity)]
        old_units = [r for r in MG.scan_units(out) if r.get("identity_sha256") != MG.identity_sha(identity)]
        if old_folds or old_units:
            raise RuntimeError("输出目录已有旧身份折/单元，但没有已应用的迁移记录，拒绝启动（需要先按固定清单迁移）")
        return {"active": False, "manifest": None, "old_identity_sha256": None, "unit_key": MG.identity_sha(identity)}
    man = applied["manifest"]  # 固定清单
    review = applied.get("review")  # 审核签字
    bad = MG.validate_review(review, man)  # 审核签字
    old = man["old_identity"]  # 旧身份
    bad += MG.validate_manifest(man, old, identity, code_hashes(), approval, review, out, require_review=True)  # 清单/身份/文件/批准
    if approval_path is not None and MG.sha256_file(approval_path) != (man.get("approval") or {}).get("new_sha256"):
        bad.append("新批准文件的实际哈希与清单不符")
    legacy = os.path.join(out, f"{MG.LEGACY_PREFIX}{man['old_identity_sha256'][:12]}.json")
    if not os.path.isfile(legacy):
        bad.append("缺少旧身份逐字节副本")
    else:
        if MG.sha256_file(legacy) != man["old_identity_file_sha256"]:
            bad.append("旧身份副本的文件哈希不符")
        if MG.read_json(legacy) != old:
            bad.append("旧身份副本内容与清单不一致")
    bad += MG.validate_old_fold_scope(out, man)  # 旧折固定范围与完整性
    bad += MG.validate_new_units(out, man)  # 旧单元完整性与新单元来源记录
    if bad:
        raise RuntimeError("迁移核验失败：" + "；".join(bad[:8]))
    return {"active": True, "manifest": man, "review": review, "old_identity_sha256": man["old_identity_sha256"],
            "unit_key": man["unit_cache_namespace"]["old_run_sha256"]}


def check_references(args, pool, params, folds):
    """训练前核对第二阶段参照（R1-A、R2-B、R1-B、R1-C-DEC）的逐试次文件：先对照独立的第二阶段来源登记（哈希锚在代码中，
    不以待核目录自己的清单为依据），再核对试次身份/标签与数据池一致、接受标记与协议一致、接受试次概率合法。返回文件哈希。"""
    from mlpipe import evaluate as EV  # 接受条件
    from mlpipe.featuretable import take_rows  # 表
    from dlpipe.evaluate import outer_rows  # 划分
    from snn2pipe import config as C2  # 来源登记
    reg = C2.load_registry()  # 独立登记
    need = {"R1-A": "eeg", "R2-B": "nirs", "R1-B": "nirs", "R1-C-DEC": "both"}  # 第二阶段接受条件
    out = {}  # 哈希
    for task, outer in folds:
        ttab = take_rows(pool.t, outer_rows(pool, task, outer, params)[1])  # 测试表
        want = [(int(ttab["subject"][i]), int(ttab["original_session"][i]), int(ttab["trial_ordinal"][i]), int(ttab["label"][i])) for i in range(len(ttab["label"]))]  # 应有
        for ref, nd in need.items():
            rel = f"folds/{task}_s{outer:02d}/{ref}_trials.csv"  # 相对路径
            h = C2.check_source(args.dl_dir, rel, reg)  # 对照登记
            rr = read_trials(os.path.join(args.dl_dir, rel), ref)  # 读取
            if [(int(r["subject"]), int(r["original_session"]), int(r["trial_ordinal"]), int(r["label"])) for r in rr] != want:
                raise SystemExit(f"第二阶段 {rel} 的试次身份或标签与数据池不符")  # 停止
            acc = EV.accept_mask(ttab, nd, params)  # 协议接受
            for r, a in zip(rr, acc):
                if r["task"] != task or r["config_id"] != ref or int(r["outer_fold"]) != outer or r["accepted"] != int(a):
                    raise SystemExit(f"第二阶段 {rel} 的任务、结构、折或接受标记不符")  # 停止
                if a and not (0.0 <= float(r["p_MA"]) <= 1.0):
                    raise SystemExit(f"第二阶段 {rel} 有非法概率")  # 停止
            out[rel] = h  # 记录
    return out  # 返回


def live_instances(exclude=None):
    """本项目控制目录下全部实例中仍有存活登记进程的实例 {实例: [(登记, 进程)]}。登记不可读或无法核验时抛 Unverifiable（安全失败，不当作没有进程）。"""
    root = os.path.join(RT.control_dir(), "instances")  # 全部实例
    out = {}  # 结果
    for inst in (sorted(os.listdir(root)) if os.path.isdir(root) else []):
        if inst == exclude:
            continue  # 排除
        live = [(rec, pr) for _, rec in RT.instance_records(inst) for pr in [RT.verify_proc(rec)] if pr is not None]  # 存活者
        if live:
            out[inst] = live  # 加入
    return out  # 返回


def proc_states(inst):
    """本实例登记的进程中仍存活者的状态：有暂停请求时，已写本次请求确认的为 paused，其余为 pausing；没有请求时为 running。"""
    req = RT.read_pause()  # 当前请求
    out = []  # 结果
    for f, rec in RT.instance_records(inst):
        if RT.verify_proc(rec) is None:
            continue  # 已退出
        st = "running"  # 默认
        if req is not None:
            ack = os.path.join(RT.control_dir(), "ack", f"{inst}_{rec['pid']}.json")  # 确认文件
            st = "paused" if os.path.exists(ack) and json.load(open(ack, encoding="utf-8")).get("request") == req else "pausing"  # 状态
        out.append({"id": f"{rec.get('role', 'proc')}-{rec['pid']}", "status": st})  # 加入
    return out  # 返回


def overall_state(workers):
    """由各进程状态得出项目状态：全部 paused → paused；有 pausing → pausing；否则 running。"""
    sts = {w["status"] for w in workers}  # 状态集合
    return "paused" if sts == {"paused"} else ("pausing" if "pausing" in sts else "running")  # 返回


def write_status(out, status, done, total, failure=None, workers=None):
    """MING 协议 v1 状态文件（file 方式，原子发布）。"""
    rec = {"protocol": "ming/1", "project": "EFF", "updated_at": datetime.datetime.now().astimezone().isoformat(), "status": status,
           "tasks": [{"task_id": "SNN-02", "status": status, "overall": {"done": done, "total": total, "unit": "外层折"}, "stage": None,
                      "workers": workers or [], "failure": failure, "failed_units": []}]}  # 内容
    CT.write_retry(os.path.join(out, "ming_status.json"), json.dumps(rec, ensure_ascii=True, indent=1))  # 原子发布（训练中心持续读取的受监测路径）


# ---------------------------------------------------------------- 汇总
def read_trials(path, name):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))  # 读取
    for r in rows:
        r["name"] = name; r["accepted"] = int(r["accepted"])  # 统一字段
    return rows  # 返回


def summarize(args, out, folds, params, dlp):
    """被试级 BA、16 项探索性检验、逐折运算比值与上板选择。参照取自第二阶段正式结果（合成冒烟时以 SNN-02 自身两个臂互作参照，只验证流程）。"""
    from snn2pipe import config as C2, summary as SM, ops as OP  # SNN-02
    rows = []  # 全部逐试次
    for task, outer in folds:
        for arm in C2.ARM_ORDER:
            rows += read_trials(os.path.join(fold_dir(out, task, outer), f"{arm}_trials.csv"), arm)  # SNN-02
    refs = {}  # 参照逐试次
    if not args.synthetic:
        for task, outer in folds:
            for ref in ("R1-A", "R2-B", "R1-C-DEC", "R1-B"):
                p = os.path.join(args.dl_dir, "folds", f"{task}_s{outer:02d}", f"{ref}_trials.csv")  # 第二阶段逐试次
                rr = read_trials(p, ref); rows += rr; refs[(task, outer, ref)] = rr  # 加入
    else:  # 合成冒烟：用 SNN-02 臂代替参照名，只验证汇总流程
        for (task, outer) in folds:
            for ref, arm in (("R1-A", "S2A-I"), ("R2-B", "S2B-I"), ("R1-C-DEC", "S2C-DEC-I"), ("R1-B", "S2B-II")):
                rr = [dict(r, name=ref) for r in rows if r["name"] == arm and r["task"] == task and int(r["outer_fold"]) == outer]; rows += rr; refs[(task, outer, ref)] = rr  # 代替
    sba = SM.subject_ba(rows)  # 被试级 BA
    fam = SM.family16(sba, args.subjects)  # 16 项
    ratios, choice = {}, {}  # 比值、选择
    for group in ("A", "B", "C"):
        ref = C2.REFERENCE[group]; arms = {}  # 参照
        for arm in [a for a in C2.ARM_ORDER if C2.GROUP[a] == group]:
            v = {}  # 该臂
            for task in ("T1", "T2"):
                inherit = {f: fold_inherit(args, task, f) for t, f in folds if t == task}  # 每折继承
                ref_mult = {f: OP.reference_ops(group, inherit[f], dlp, params)["mult"] for f in inherit}  # 参照每试次乘法
                ref_acc = {(int(r["outer_fold"]), int(r["subject"]), int(r["original_session"]), int(r["trial_ordinal"])): r["accepted"] == 1
                           for (t, f, n), rr in refs.items() if t == task and n == ref for r in rr}  # 参照接受
                per = SM.fold_ratios([r for r in rows if r["name"] == arm and r["task"] == task], ref_mult, ref_acc)  # 逐折
                r_t, n_used = SM.task_ratio(per)  # 任务内
                ratios[(arm, task)] = {"per_fold": per, "ratio": r_t, "n_folds_used": n_used}  # 记录
                v["r_" + task] = r_t; v["BA_" + task] = float(np.mean(list(sba[(task, arm)].values())))  # 比值与平均 BA
                pr = []  # 部署参数量
                for t, f in folds:
                    if t == task:
                        names = [arm] if arm in C2.TRAINED else list(C2.DEC[arm])  # DEC = 两路之和
                        pr.append(sum(json.load(open(os.path.join(fold_dir(out, t, f), f"{n}_model.json"), encoding="utf-8"))["n_parameters"] for n in names))  # 参数量
                v["params_" + task] = float(np.mean(pr))  # 任务内折均值
            v["params"] = (v["params_T1"] + v["params_T2"]) / 2  # T1、T2 等权
            arms[arm] = v  # 加入
        choice[group] = dict(SM.choose_deploy(group, arms), arms=arms)  # 上板选择（有问题时不自动选择，交用户）
    rep = {"code_version": SNN2_CODE_VERSION, "plan_sha256": PLAN_SHA256, "synthetic": args.synthetic, "statistics": fam,
           "ratios": {f"{a}|{t}": v for (a, t), v in ratios.items()}, "deploy_choice": choice,
           "subject_BA": {f"{t}|{n}": v for (t, n), v in sba.items()},
           "notes": ["上板选择是看到测试分数之后的部署选择（事后选择）", "乘法次数少不等于毛能量下降，是否省电以 HW-01 实测为准",
                     "路线一超参数逐折继承第二阶段开发数据上的选择（两阶段选择）", "对照结构已取消：参考窗信息的贡献未单独检验（局限）"]}  # 报告
    RT.write_durable(os.path.join(out, "summary.json"), json.dumps(rep, ensure_ascii=False, indent=1, default=float))  # 写出
    return rep  # 返回


def deadline_passed(out):
    """该输出目录登记的墙钟上限是否已到（起点 + 上限 − 提前量）。没有登记返回 False。"""
    p = os.path.join(out, "deadline.json")  # 起算记录
    if not os.path.exists(p):
        return False  # 尚未开跑或没有上限
    dl = json.load(open(p, encoding="utf-8"))  # 读取
    margin = min(600, int(os.environ.get("SNN2_STOP_MARGIN_SECONDS", "600")))  # 提前量
    return time.time() >= dl["start_at"] + dl["limit_hours"] * 3600 - margin  # 是否到点


# ---------------------------------------------------------------- 调度
def scheduler_pause_point(on_status, past_deadline=lambda: False):
    """调度器唯一的暂停安全点：调用时没有正在进行的提交或派发。有暂停请求就写本次请求的确认并等待（期间按时更新状态），
    请求变化时重新确认；标志撤掉后返回。确认之后、恢复之前不提交、不派发。"""
    req, last = RT.read_pause(), None  # 当前请求
    while req is not None:
        if past_deadline():
            return True  # 暂停期间到达墙钟上限：交给统一的未完成停止路径（D1）
        if req != last and CT.write_ack("scheduler", req):
            last = req  # 已确认
        on_status(); time.sleep(1.0); req = RT.read_pause()  # 等待
    return False  # 未到点


def run_loop(submit, todo, n_workers, commit, on_status, past_deadline=lambda: False):
    """派发与提交循环（可单独测试）。submit(折) → future；commit(结果) 提交一折；on_status(force, failure) 写状态。
    每轮先过安全点；等任一 future 完成后，若此时出现暂停请求，已完成的结果留到恢复后再提交（不在确认前后做提交）；
    完成几个补派几个；任一提交失败即停止派发，等进行中的完成后返回失败说明。"""
    pending, it, failure = {}, iter(todo), None  # 进行中、待派发、故障
    for f in it:
        pending[submit(f)] = f  # 先派满
        if len(pending) >= n_workers:
            break
    while pending:
        if scheduler_pause_point(on_status, past_deadline) or past_deadline():  # 安全点（暂停等待中也检查截止）
            return "DEADLINE"  # 到达墙钟上限：在安全点停止（不提交未完成的折，已提交的拟合单元保留）
        fin, _ = wait(pending, timeout=2.0, return_when=FIRST_COMPLETED)  # 等任一完成
        if not fin:
            on_status(); continue  # 继续等待
        if RT.read_pause() is not None:
            continue  # 新的暂停请求：先回到安全点确认并等待，已完成的结果恢复后再提交
        for fu in fin:
            f = pending.pop(fu)  # 折
            try:
                commit(fu.result())  # 核验后提交
            except Exception as exc:  # 故障即停止派发
                failure = failure or f"{f[0]}_s{f[1]:02d}: {type(exc).__name__}: {exc}"; print("故障：" + failure, flush=True)
        on_status(True, failure)  # 状态
        if failure is None:
            for _ in range(len(fin)):  # 完成几个补派几个
                f = next(it, None)
                if f is not None:
                    pending[submit(f)] = f  # 派发
    return failure  # 返回


# ---------------------------------------------------------------- 主程序
def main():
    ap = argparse.ArgumentParser(description="SNN-02 正式运行")
    ap.add_argument("--out", required=True); ap.add_argument("--budget", required=True)
    ap.add_argument("--dl-dir", default=None, help="第二阶段 R1R2 正式结果目录（正式运行必填）")
    ap.add_argument("--subjects", default=",".join(str(s) for s in range(1, 30))); ap.add_argument("--tasks", default="T1,T2")
    ap.add_argument("--workers", type=int, default=None, help="只能等于获准预算的进程数（默认取预算）")
    ap.add_argument("--approval", default=None, help="正式运行必填：用户批准记录（绑定预算文件哈希与进程数）")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    args.subjects = [int(s) for s in args.subjects.split(",")]; tasks = args.tasks.split(",")  # 解析
    from mlpipe import params as P, data_io  # 参数
    from dlpipe import config as DCF  # 第二阶段参数
    from snn2pipe import config as C2  # 预算
    params, chmap, dlp = P.load_params(), data_io.load_channel_map(), DCF.load_dl_params()  # 冻结参数
    plan = os.path.join(os.path.dirname(HERE), "项目规划", "SNN-02_第三阶段补充方案_草案v0.3_20261028.md")  # 方案正文
    if sha_file(plan) != PLAN_SHA256:
        raise SystemExit("方案正文哈希与代码绑定的版本不一致，拒绝运行")  # 停止
    budget, approval = C2.load_budget(args.budget, args.synthetic, args.approval)  # 类型、合规、批准记录逐项核对
    workers = budget["workers"]  # 进程数由获准预算决定
    if args.workers is not None and args.workers != workers:
        raise SystemExit(f"--workers {args.workers} 与获准预算的进程数 {workers} 不一致，拒绝运行")  # 停止
    if not args.synthetic and not (args.dl_dir and os.path.isdir(args.dl_dir)):
        raise SystemExit("正式运行需要 --dl-dir（第二阶段 R1R2 正式结果目录）")  # 停止
    os.makedirs(args.out, exist_ok=True); cache_dir = os.path.join(args.out, "cache")  # 目录
    policy_none = bool(approval and approval.get("deadline_policy") == "none")  # 显式“无墙钟限制”策略（旧批准缺省为 limit）
    if not policy_none and deadline_passed(args.out):  # 旧 limit 策略：已超过墙钟上限，在登记实例、取锁之前就拒绝
        print("已超过墙钟上限，未完成，不再续跑", flush=True); raise SystemExit(3)
    import psutil  # 进程信息
    inst = RT.new_instance_id(); os.environ[RT.ENV_INSTANCE] = inst  # 本次运行实例（工作进程继承）
    lock = RT.RunLock(args.out).acquire(inst)  # 独占锁：同一输出目录只允许一个运行实例
    idir = os.path.join(RT.control_dir(), "instances", inst); os.makedirs(idir, exist_ok=True)  # 实例登记目录
    CT.write_retry(os.path.join(idir, "main.json"), json.dumps({"role": "scheduler", "pid": os.getpid(), "create_time": psutil.Process().create_time(),
                                                                 "out": os.path.abspath(args.out)}))  # 登记调度进程
    if live_instances(exclude=inst):
        raise SystemExit("本项目（control\EFF）已有另一个运行实例存活，拒绝启动：同一项目同一时刻只允许一个运行实例（控制范围闭合）")  # 停止
    CT.write_retry(os.path.join(args.out, "instance.json"), json.dumps({"instance": inst, "pid": os.getpid(), "create_time": psutil.Process().create_time()}))  # 供控制入口找到当前实例；create_time 防 PID 重用
    cache = check_cache(args, params, cache_dir) if os.path.exists(os.path.join(cache_dir, "cache_identity.json")) else build_cache(args, params, chmap, cache_dir)  # 缓存
    eff = {"dlp": dlp, "budget": {"max_epochs": budget["max_epochs"], "checkpoint_every": budget["checkpoint_every"]}, "dl_dir": args.dl_dir, "synthetic": args.synthetic}  # 有效设置
    folds = [(t, s) for t in tasks for s in args.subjects]  # 全部外层折
    pool = load_pool(cache_dir)  # 主进程核验用的数据池
    refs = {} if args.synthetic else check_references(args, pool, params, folds)  # 训练前核对第二阶段参照来源
    inherits = {f"{t}_s{o:02d}": fold_inherit(args, t, o) for t, o in folds}  # 训练前读出并核对全部折的继承（错折、缺字段即拒绝）
    identity = build_identity(args, params, dlp, cache, eff, tasks, folds, inherits, refs, workers, approval)  # 运行身份（纯函数，检查工具共用）
    id_path = os.path.join(args.out, "run_identity.json")  # 身份文件
    if not os.path.exists(id_path) and (MG.scan_folds(args.out) or MG.scan_units(args.out)):
        raise SystemExit("输出目录已有折/单元但没有 run_identity.json，拒绝写入新身份（先恢复身份或按固定清单迁移）")
    if os.path.exists(id_path) and canon(json.load(open(id_path, encoding="utf-8"))) != canon(identity):
        raise SystemExit("输出目录中已有另一次运行（身份不一致），拒绝混用")  # 停止
    RT.write_durable(id_path, json.dumps(identity, ensure_ascii=False, indent=1))  # 写出
    identity_sha = hashlib.sha256(canon(identity).encode()).hexdigest()  # 身份哈希
    migration = load_migration(args.out, identity, approval, args.approval)  # 一次性迁移：固定清单/审核签字/旧产物/新单元来源
    unit_run = migration["unit_key"]  # 单元缓存命名空间：迁移时沿用旧身份（有逐单元来源记录），否则用本次身份
    todo = [f for f in folds if not committed(args, args.out, *f, identity_sha, pool, params, dlp, eff["budget"], migration)]  # 未完成（旧折按固定清单核验）
    done = len(folds) - len(todo)  # 已完成
    main_rec = json.load(open(os.path.join(idir, "main.json"), encoding="utf-8")); main_rec["expected_workers"] = min(workers, len(todo))  # 进程池会起的工作进程数
    CT.write_retry(os.path.join(idir, "main.json"), json.dumps(main_rec))  # 控制入口据此判断工作进程是否都已登记
    write_status(args.out, "running", done, len(folds))  # 状态
    print(f"SNN-02 {SNN2_CODE_VERSION}：外层折 {len(folds)}，已完成 {done}，待运行 {len(todo)}，进程 {workers}", flush=True)
    def on_status(force=False, failure=None, _t=[0.0]):  # 状态文件：强制或距上次 ≥ 10 秒时写
        if force or time.time() - _t[0] >= 10:
            ws = proc_states(inst); write_status(args.out, "failed" if failure else overall_state(ws), done_box[0], len(folds), failure, ws); _t[0] = time.time()

    def commit(res):  # 核验后提交一折
        commit_fold(args, args.out, res, identity_sha, pool, params, dlp, eff["budget"]); done_box[0] += 1  # 提交
        print(f"  {res['task']} 外层折 {res['outer']} 完成（{done_box[0]}/{len(folds)}）", flush=True)

    if policy_none:  # 显式无墙钟限制：不创建/不修改/不删除 deadline.json，只写一次取代记录
        dl = None  # 没有生效中的截止
        dl_path = os.path.join(args.out, "deadline.json")  # 旧截止文件（保留作证据）
        if os.path.exists(dl_path):
            sup_path = os.path.join(args.out, MG.DEADLINE_SUPERSEDED)
            rec = MG.deadline_supersede_record(args.out, migration.get("manifest") if migration.get("active") else None, approval, sha_file(args.approval))
            if os.path.exists(sup_path):
                if MG.read_json(sup_path) != rec:
                    raise SystemExit("deadline_superseded.json 已存在但与本次批准/旧截止不符，拒绝启动")
            else:
                MG.write_json(sup_path, rec)
        past_deadline = lambda: False  # 无限制
    else:  # 旧 limit 策略：完全保持原行为
        limit_h = (approval or budget).get("wall_clock_limit_hours")  # 墙钟上限（正式：批准记录；合成：可选）
        dl_path = os.path.join(args.out, "deadline.json")  # 起算记录（首次正式开跑写入，续跑继承同一起点）
        if limit_h is not None and not os.path.exists(dl_path):
            CT.write_retry(dl_path, json.dumps({"start_at": time.time(), "start_iso": datetime.datetime.now().astimezone().isoformat(), "limit_hours": limit_h,
                                                "rule": "墙钟时间，从首次开跑起算；暂停、断电、续跑都计入；到点在安全点停止并报告未完成"}, ensure_ascii=False))  # 起点
        dl = json.load(open(dl_path, encoding="utf-8")) if limit_h is not None else None  # 起算记录
        if dl is not None and dl["limit_hours"] != limit_h:
            raise SystemExit("墙钟上限与首次开跑时登记的不一致，拒绝运行")  # 停止
        STOP_MARGIN = min(600, int(os.environ.get("SNN2_STOP_MARGIN_SECONDS", "600")))  # 提前 10 分钟停止，留出安全保存与核验时间（自检可调短）
        past_deadline = (lambda: time.time() >= dl["start_at"] + dl["limit_hours"] * 3600 - STOP_MARGIN) if dl else (lambda: False)  # 是否到点
        if past_deadline():
            write_status(args.out, "stopped", done, len(folds), "已超过墙钟上限，未完成，不再续跑"); lock.release()  # 报告
            raise SystemExit(3)  # 未完成
    done_box = [done]  # 已完成数（闭包内更新）
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init, initargs=(cache_dir, identity, eff, args.out, identity_sha, unit_run, migration)) as ex:
        failure = run_loop(lambda f: ex.submit(run_fold_job, *f), todo, workers, commit, on_status, past_deadline)  # 调度
        if failure == "DEADLINE":  # 到点：结束本实例的工作进程（只损失进行中的那次拟合；已提交的拟合单元与外层折保留）
            for name, rec in RT.instance_records(inst):
                pr = RT.verify_proc(rec)  # 核验
                if pr is not None and rec.get("role") == "worker":
                    pr.terminate()  # 结束
            done = done_box[0]
            pf = os.path.join(RT.control_dir(), "PAUSE")  # 暂停标志
            try:
                if os.path.exists(pf) and json.load(open(pf, encoding="utf-8")).get("instance") == inst:
                    CT.remove_retry(pf)  # 本实例的暂停标志随实例结束撤掉（否则下次启动会一开始就暂停，且别的实例无权撤）
            except ValueError:
                pass  # 标志损坏：保留，交控制入口按故障报告
            write_status(args.out, "stopped", done, len(folds), f"达到墙钟上限（{dl['limit_hours']} 小时），在安全点停止；未完成 {len(folds) - done} 个外层折，没有汇总")  # 报告
            lock.release(); print(f"达到墙钟上限，未完成（{done}/{len(folds)}）", flush=True); os._exit(3)  # 未完成：退出码 3（不等待已结束的工作进程）
    done = done_box[0]  # 已完成数
    if failure:
        write_status(args.out, "failed", done, len(folds), failure); lock.release(); sys.exit(2)  # 非零退出
    for f in folds:  # 汇总前全部折再核验一次（统一走同一核验）
        if not committed(args, args.out, *f, identity_sha, pool, params, dlp, eff["budget"], migration):
            raise SystemExit(f"{f} 未完成，不能汇总")  # 停止
    rep = summarize(args, args.out, folds, params, dlp)  # 汇总
    summary_path = os.path.join(args.out, "summary.json")  # 实际汇总文件（若入口将来改名，这里按实际路径记录，不预设格式）
    prov = {"schema": 1, "generated_at": datetime.datetime.now().astimezone().isoformat(),
            "run_identity_sha256": identity_sha, "code_version": SNN2_CODE_VERSION,
            "deadline_policy": "none" if policy_none else "limit",
            "unit_cache_namespace": unit_run,
            "migration": None if not migration.get("active") else {
                "manifest_sha256": migration["manifest"]["manifest_sha256"],
                "old_identity_sha256": migration["old_identity_sha256"],
                "reviewed_by": migration["review"].get("reviewed_by"),
                "accepted_old_folds": len(migration["manifest"].get("accepted_old_folds", [])),
                "accepted_old_units": len(migration["manifest"].get("accepted_old_units", [])),
                "unit_provenance_dir": MG.PROVENANCE_DIR.replace("\\", "/")},
            "summary_file": MG.relpath_ref(summary_path, args.out, "汇总文件"),
            "summary_sha256": sha_file(summary_path) if os.path.isfile(summary_path) else None}  # 汇总来源（独立文件，不改科学统计表）
    MG.write_json(os.path.join(args.out, "provenance.json"), prov)  # 写出汇总来源
    write_status(args.out, "completed", done, len(folds)); lock.release()  # 完成
    print("全部完成。汇总：" + os.path.join(args.out, "summary.json"))
    print(json.dumps({g: {"arm": v["arm"], "meets_proxy": v["meets_proxy"], "problems": v["problems"]} for g, v in rep["deploy_choice"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
