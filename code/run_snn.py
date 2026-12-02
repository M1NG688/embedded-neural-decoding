"""第三阶段（SNN-01 v1.2）的运行入口。运行机制沿用第二阶段 run_dl.py（已审核）：
- 若干 CPU 工作进程同时训练（融合循环层是 CPU 实现；每个进程 PyTorch、numba、BLAS 各 1 线程）；S-C 在同折 S-A、S-B 完成后提交；
- 按外层折存盘：临时目录写完 → 按协议独立核对 → 清单与原子重命名；中断后只复用身份一致、核对通过的已完成折；
- 数据池存为内存映射的 .npy，工作进程共享同一份物理内存；
- 全部外层折完成后从核对过的外层折重新汇总：逐试次、模型记录、被试级与结构级指标、6 项非劣效检验、探索性比较、运算代理与资源记录。
默认拒绝在真实数据上训练，必须加用户批准的开关。"""
import os  # 环境变量（必须在导入 numpy/torch/numba 之前设置线程数）
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # 每个进程 1 线程（结果确定、不争抢）
import argparse  # 命令行
import concurrent.futures as cf  # 进程池
import glob  # 列文件
import hashlib  # 哈希
import io  # 字节流
import json  # JSON
import math  # 有限性
import shutil  # 目录
import sys  # 退出码
import time  # 计时

HERE = os.path.dirname(os.path.abspath(__file__))  # 代码目录
sys.path.insert(0, HERE)  # 找到包
import snnpipe  # 版本与环境变量（导入时按代码实际位置完成路径迁移，见 snnpipe/runtime.py）
from snnpipe import runtime as RT  # 平台适配：暂停开关、独占锁、进度文件、防睡眠
import numpy as np  # 数组
import run_dl as R  # 复用已审核的工具函数（哈希、规范化、写 CSV/JSON、ABC 参照核对、被试级与汇总计算、数据缓存）

_W = {}  # 工作进程内的全局对象
R1_REFERENCE_SHA256 = "aea5df9d7105650282093afce3546f58a29ef737b2ba85faf967621fc58643f8"  # 第二阶段合并结果 subject_metrics.csv（SNN-01 参数 statistics.R1_source）
PHASE2_CONFIGS = ["R1-A", "R1-B", "R1-C-FEAT", "R2-A", "R2-B", "R2-C-FEAT", "R3-A", "R3-B", "R3-C-FEAT"]  # 需要的第二阶段结构
LADDER = [(300, 25), (150, 15)]  # SNN-01 第 8 节允许的本机预算（第 3 档为云端，仍按 300/25）
REGISTERED_BUDGET = (300, 25)  # 2026-10-21 按第 8 节规则登记：合成数据实测估计 E300 约 31 小时，落在约 2 天以内，取第 1 档（见 snn_budget_check.py 与登记记录）


# ---------------------------------------------------------------- 数据缓存（内存映射）
def write_mmap_cache(cache_dir):
    """把 run_dl.build_cache 生成的（已核验的）pool.npz 拆成逐数组的 .npy，供工作进程只读映射共享。
    R3：写出后逐数组重新读回，与 pool.npz 核对键集合、形状、dtype 与内容；返回逐数组哈希，由调用方写进运行身份（不信任副本旁边的清单）。"""
    z = np.load(os.path.join(cache_dir, "pool.npz"))  # 读取
    d = os.path.join(cache_dir, "npy"); os.makedirs(d, exist_ok=True)  # 目录
    for k in z.files:  # 逐数组
        np.save(os.path.join(d, k + ".npy"), z[k])  # 保存
    if sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(d, "*.npy"))) != sorted(z.files):  # 键集合
        raise RuntimeError("内存映射副本的数组集合与 pool.npz 不一致")  # 停止
    for k in z.files:  # 逐数组核对内容
        a, b = np.load(os.path.join(d, k + ".npy"), mmap_mode="r"), z[k]  # 副本与原件
        if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b):  # 不一致
            raise RuntimeError(f"内存映射副本 {k}.npy 与 pool.npz 不一致")  # 停止
    hashes = mmap_hashes(cache_dir)  # 逐数组哈希（从文件实算）
    R.dump_json(os.path.join(d, "npy_sha256.json"), hashes)  # 仅作信息记录，核验以运行身份中的值为准
    return hashes  # 返回


def mmap_hashes(cache_dir):
    """从磁盘实际文件计算全部 .npy 的哈希（键为数组名）。"""
    d = os.path.join(cache_dir, "npy")  # 目录
    return {os.path.basename(p)[:-4]: R.sha_file(p) for p in sorted(glob.glob(os.path.join(d, "*.npy")))}  # 返回


def check_mmap_cache(cache_dir, expected):
    """R3：副本的实际文件集合与逐数组哈希必须等于运行身份中绑定的值（缺键、多键、缺文件、内容改动都拒绝）。"""
    got = mmap_hashes(cache_dir)  # 实算
    if got != expected:  # 不一致
        miss, extra = sorted(set(expected) - set(got)), sorted(set(got) - set(expected))  # 差异
        bad = sorted(k for k in set(got) & set(expected) if got[k] != expected[k])  # 内容不同
        raise RuntimeError(f"内存映射缓存与运行身份不符：缺 {miss}，多 {extra}，内容不同 {bad}")  # 停止
    return got  # 返回


def load_pool_mmap(cache_dir):
    """以只读内存映射读回数据池（与 run_dl.load_pool 相同的结构）。"""
    from dlpipe import evaluate as DE  # 数据池类
    d = os.path.join(cache_dir, "npy")  # 目录
    pool = DE.Pool.__new__(DE.Pool)  # 不重新拼接
    pool.t, pool.x = {}, {}  # 表与输入
    for p in sorted(glob.glob(os.path.join(d, "*.npy"))):  # 逐数组
        k = os.path.basename(p)[:-4]  # 名称
        arr = np.load(p, mmap_mode="r")  # 只读映射
        (pool.t if k.startswith("t__") else pool.x)[k[3:]] = arr if k.startswith("x__") else np.asarray(arr)  # 表读入内存（小）；输入保持映射
    pool.subjects = sorted(int(s) for s in np.unique(pool.t["subject"]))  # 被试
    return pool  # 返回


# ---------------------------------------------------------------- 工作进程
def _idle_ack_loop():
    """工作进程的后台线程：本进程空闲（没有在跑单元）时，若本项目暂停标志存在，就写本次请求的确认。
    忙碌时由训练循环的安全点写确认（runtime.wait_if_paused）。run_unit 开始时先置忙、再检查暂停，所以空闲确认之后不会再开始计算。"""
    last = None  # 已确认的请求
    while True:
        req = RT.read_pause()  # 当前请求
        if req is not None and req != last and _W.get("idle", True):  # 空闲且有新请求
            RT.write_ack("worker-idle", req); last = req  # 写确认
        if req is None:
            last = None  # 暂停结束
        time.sleep(1.0)  # 每秒一次


def worker_init(cache_dir, cfg_path, cfg_sha, npy_expected, out_dir=None, run_identity=None):
    """工作进程初始化：核对有效设置哈希；核对内存映射缓存等于运行身份中绑定的逐数组哈希（R3）；读冻结参数；1 线程。
    平台适配：out_dir 与 run_identity 给出时，按单次拟合提交与复用；在本项目实例登记目录写本进程信息；启动空闲确认线程。"""
    import torch  # 张量
    torch.set_num_threads(1)  # 1 线程
    from mlpipe import params as P  # 参数
    eff = json.load(open(cfg_path, encoding="utf-8"))  # 有效设置
    got = hashlib.sha256(R.canon(eff).encode()).hexdigest()  # 实际读到的
    if got != cfg_sha:  # 与核验值不符
        raise RuntimeError("工作进程读到的有效设置与运行身份不一致，拒绝训练")  # 停止
    check_mmap_cache(cache_dir, npy_expected)  # 缓存等于运行身份绑定的值
    _W.update({"pool": load_pool_mmap(cache_dir), "params": P.load_params(), "snn": eff["snn"], "dlp": eff["dlp"], "budget": eff["budget"],
               "out": out_dir, "run_identity": run_identity, "idle": True})  # 保存
    if out_dir:  # 正式调度下：实例登记与空闲确认
        import threading, psutil  # 线程、进程信息
        inst = os.environ.get(RT.ENV_INSTANCE, "none")  # 运行实例
        d = os.path.join(RT.control_dir(), "instances", inst); os.makedirs(d, exist_ok=True)  # 实例登记目录
        RT.write_durable(os.path.join(d, f"worker_{os.getpid()}.json"), json.dumps({"role": "worker", "pid": os.getpid(), "create_time": psutil.Process().create_time()}))  # 登记本进程
        threading.Thread(target=_idle_ack_loop, daemon=True).start()  # 空闲确认线程


def run_unit(task, outer, struct, inherited):
    """在工作进程中运行一个（任务、外层被试、结构）。"""
    import torch  # 张量
    from snnpipe import evaluate as SE  # 第三阶段
    _W["idle"] = False  # 先置忙
    RT.wait_if_paused("worker")  # 再检查暂停（暂停中则确认并等待，不开始计算）
    try:
        unit_dir = os.path.join(_W["out"], "units", fold_name(task, outer), struct) if _W.get("out") else None  # 拟合单元目录
        rows, mrec, p, acc, weights = SE.run_fold(_W["pool"], struct, task, outer, _W["snn"], _W["dlp"], _W["params"], _W["budget"], inherited,
                                                  unit_dir=unit_dir, run_identity=_W.get("run_identity"))  # 运行
    finally:
        _W["idle"] = True  # 空闲
    buf = io.BytesIO(); torch.save(weights, buf)  # 权重
    return {"task": task, "outer": outer, "struct": struct, "rows": rows, "model": mrec, "p": p.tolist(), "acc": acc.tolist(), "weights": buf.getvalue()}  # 返回


# ---------------------------------------------------------------- 外层折：按协议独立核对
def fold_name(task, outer):
    """外层折目录名。"""
    return f"{task}_s{int(outer):02d}"  # 返回


def expected_files(structs):
    """一个外层折应有的全部文件（不含 MANIFEST.json）。"""
    fs = []  # 结果
    for st in structs:  # 训练的结构
        fs += [f"{st}_trials.csv", f"{st}_model.json", f"{st}_weights.pt"]  # 三个文件
    if "S-A" in structs and "S-B" in structs:  # C-DEC
        fs.append("S-C-DEC_trials.csv")  # 只有逐试次
    return sorted(fs)  # 返回


def verify_fold(d, task, outer, structs, params, pool, snn, budget, identity_sha=None):
    """按协议核对一个外层折目录（与第二阶段 verify_fold 的核对项相同，结构定义换成 S 路线）：文件集合、逐试次身份与解释字段、接受条件、
    分数合法与一致、拒绝原因、模型记录与权重一一对应、C-DEC 组合、S-C 继承同折 S-A/S-B 的选择；identity_sha 不为 None 时核对完成清单。"""
    import torch  # 读权重
    from mlpipe import evaluate as EV  # 接受条件
    from mlpipe.featuretable import take_rows  # 表
    from dlpipe import evaluate as DE  # 划分
    from snnpipe import config as SC  # 结构
    name = fold_name(task, outer)  # 名称
    want = expected_files(structs)  # 应有文件
    have = sorted(set(os.listdir(d)) - {"MANIFEST.json"})  # 实有
    if have != want:  # 不符
        raise RuntimeError(f"{name} 文件集合与协议不符：缺 {sorted(set(want) - set(have))}，多 {sorted(set(have) - set(want))}")  # 停止
    if identity_sha is not None:  # 完成清单
        m = json.load(open(os.path.join(d, "MANIFEST.json"), encoding="utf-8")) if os.path.exists(os.path.join(d, "MANIFEST.json")) else None  # 读取
        if m is None or m.get("fold") != name or m.get("identity_sha256") != identity_sha or m.get("structures") != list(structs) or sorted(m.get("files", {})) != want:  # 不符
            raise RuntimeError(f"{name} 完成清单缺失或与协议不符")  # 停止
        for f, h in m["files"].items():  # 哈希
            if R.sha_file(os.path.join(d, f)) != h:
                raise RuntimeError(f"{name} 文件哈希不符：{f}")  # 停止
    _, test_rows = DE.outer_rows(pool, task, outer, params)  # 测试行
    ttab = take_rows(pool.t, test_rows)  # 测试表
    ROWF = ["subject", "original_session", "trial_ordinal", "label", "target_session", "pair_id", "position_in_pair", "n_valid_eeg", "n_valid_nirs", "n_valid_eog"]  # 身份与解释字段
    ident = [tuple(int(ttab[k][i]) for k in ROWF) for i in range(len(test_rows))]  # 应有
    probs, models = {}, {}  # 记录
    order = list(structs) + (["S-C-DEC"] if "S-C-DEC_trials.csv" in want else [])  # 核对顺序
    for st in order:  # 逐结构
        rr = R.read_csv(os.path.join(d, f"{st}_trials.csv"))  # 逐试次
        try:
            got = [tuple(int(x[k]) for k in ROWF) for x in rr]  # 实有
        except (KeyError, ValueError):
            raise RuntimeError(f"{name} {st} 的逐试次身份或解释字段缺失或非法")  # 停止
        if got != ident:  # 不符
            raise RuntimeError(f"{name} {st} 的逐试次身份、标签或解释字段与数据池不符")  # 停止
        if [x["reject_reason"] for x in rr] != [str(r) for r in EV.reject_reasons(ttab, SC.NEED[st], params)]:  # 拒绝原因
            raise RuntimeError(f"{name} {st} 的拒绝原因与协议不符")  # 停止
        if any(x["task"] != task or x["config_id"] != st or int(x["outer_fold"]) != int(outer) for x in rr):  # 错组
            raise RuntimeError(f"{name} {st} 的任务、结构或外层折不符")  # 停止
        acc = EV.accept_mask(ttab, SC.NEED[st], params)  # 接受
        ps = []  # 概率
        for x, a in zip(rr, acc):  # 逐行
            if int(x["accepted"]) != int(a):  # 接受标记
                raise RuntimeError(f"{name} {st} 的接受标记与协议不符")  # 停止
            if a:  # 接受：概率、分数、预测合法一致
                p_, s_, pr = float(x["p_MA"]), float(x["score"]), int(x["prediction"])  # 取值
                if not (math.isfinite(p_) and 0.0 <= p_ <= 1.0 and abs(s_ - (p_ - 0.5)) <= 1e-12 and pr == int(s_ > 0)):  # 非法
                    raise RuntimeError(f"{name} {st} 有接受试次的概率、分数或预测非法")  # 停止
                if st != "S-C-DEC":  # 运算计数：非负整数、U 按结构独立重算、c = AC + U、AC 与编码器计数不超过理论上限（R4）
                    check_trial_ops(name, st, x, n_in_of(pool, st))  # 核对
                ps.append(p_)  # 记录
            else:  # 拒绝：不得有分数，运算计数保持缺省（不当作零成本观测）
                if x["score"] != "" or x["p_MA"] != "" or x["prediction"] != "":
                    raise RuntimeError(f"{name} {st} 有拒绝试次带分数")  # 停止
                if st != "S-C-DEC" and any(x.get(f, "") != "" for f in OPS_FIELDS):  # 拒绝试次带计数
                    raise RuntimeError(f"{name} {st} 有拒绝试次带运算计数")  # 停止
                ps.append(None)  # 记录
        probs[st] = (rr, ps)  # 保存
        if st == "S-C-DEC":  # 组合：与 S-A、S-B 一致
            pa, pb = probs["S-A"][1], probs["S-B"][1]  # 两路
            for x, p_, a_, b_ in zip(rr, ps, pa, pb):
                if p_ is not None and (a_ is None or b_ is None or float(x["p_MA_A"]) != a_ or float(x["p_MA_B"]) != b_ or p_ != 0.5 * (a_ + b_)):
                    raise RuntimeError(f"{name} S-C-DEC 与 S-A、S-B 的概率不一致")  # 停止
            continue  # 无模型
        mrec = json.load(open(os.path.join(d, f"{st}_model.json"), encoding="utf-8"))  # 模型记录
        if mrec.get("task") != task or mrec.get("config_id") != st or int(mrec.get("outer_fold", -1)) != int(outer) or int(mrec.get("n_test", -1)) != len(test_rows):  # 身份
            raise RuntimeError(f"{name} {st} 的模型记录身份不符")  # 停止
        if any(x["model_sha"] != mrec["model_sha256"][:16] or int(x["chosen_candidate"]) != int(mrec["chosen_candidate"]["index"]) or int(x["chosen_epochs"]) != int(mrec["chosen_epochs"]) for x in rr):  # 对应
            raise RuntimeError(f"{name} {st} 的逐试次记录与模型记录不对应")  # 停止
        sd = torch.load(os.path.join(d, f"{st}_weights.pt"), weights_only=False)  # 权重
        if R.state_sha(sd) != mrec["model_sha256"]:  # 权重哈希
            raise RuntimeError(f"{name} {st} 的权重与模型记录不符")  # 停止
        verify_model_record(name, st, mrec, rr, acc, task, outer, pool, params, snn, budget, models, sd)  # R2/R4：训练记录、选择、种子、裁剪、权重合法性、计数均值
        models[st] = mrec  # 保存
    if "S-C" in models:  # S-C 须继承同折 S-A、S-B 的选择（索引与逐字段设置）
        inh = models["S-C"].get("inherited")  # 记录
        if inh != [models["S-A"]["chosen_candidate"]["index"], models["S-B"]["chosen_candidate"]["index"]]:
            raise RuntimeError(f"{name} S-C 未继承同折 S-A、S-B 的选择")  # 停止
        cc = models["S-C"]["chosen_candidate"]  # S-C 设置
        for br, src in (("eeg", "S-A"), ("nirs", "S-B")):  # 逐字段
            if any(cc.get(br, {}).get(f) != models[src]["chosen_candidate"].get(f) for f in ("theta", "tau0", "lambda")):
                raise RuntimeError(f"{name} S-C 的 {br} 分支设置与同折 {src} 选中的 theta/tau0/lambda 不一致")  # 停止


# ---------------------------------------------------------------- R2/R4：训练记录与运算计数的独立核对
OPS_FIELDS = ("ops_AC", "ops_U", "ops_c", "enc_compares", "enc_add_sub")  # 逐试次计数字段


def n_in_of(pool, struct):
    """各分支的网络输入数（2 × 数据池中的路数）。"""
    from snnpipe import config as SC  # 结构
    return {br: 2 * int(pool.x[v[0]].shape[1]) for br, v in SC.BRANCHES[struct].items()}  # 返回


def _nonneg_int(v):
    """字符串或数值是否为非负整数；是则返回整数，否则返回 None。"""
    try:
        f = float(v)  # 数值
    except (TypeError, ValueError):
        return None  # 非法
    return int(f) if math.isfinite(f) and f >= 0 and f == int(f) else None  # 返回


def check_trial_ops(name, st, x, n_in):
    """接受试次的计数：全部为非负整数；U 等于按结构与步数独立重算的值；c = AC + U；AC 不超过理论上限；
    编码器比较 ≤ 2 × Σ(路数 × 步数)、加减 ≤ Σ(路数 × 步数)。"""
    from snnpipe import config as SC  # 结构
    v = {f: _nonneg_int(x.get(f, "")) for f in OPS_FIELDS}  # 解析
    if any(val is None for val in v.values()):  # 缺失、负数或非整数
        raise RuntimeError(f"{name} {st} 有接受试次的运算计数缺失、为负或非整数")  # 停止
    if v["ops_U"] != SC.expected_U(st) or v["ops_c"] != v["ops_AC"] + v["ops_U"] or v["ops_AC"] > SC.max_AC(st, n_in):  # U、c、AC 范围
        raise RuntimeError(f"{name} {st} 的运算计数与结构不符（U 应为 {SC.expected_U(st)}，c = AC + U，AC 不超过理论上限）")  # 停止
    paths = sum(n // 2 * SC.BRANCHES[st][br][3] for br, n in n_in.items())  # Σ 路数 × 步数
    if v["enc_compares"] > 2 * paths or v["enc_add_sub"] > paths:  # 编码器上限
        raise RuntimeError(f"{name} {st} 的编码器计数超出上限")  # 停止


def _int_exact(v):
    """严格整数（JSON 中的整数，不接受布尔、浮点或字符串，避免 int() 截断后误通过）；否则返回 None。"""
    return v if isinstance(v, int) and not isinstance(v, bool) else None  # 返回


def _finite(v):
    """有限实数（不接受布尔与字符串）。"""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)  # 返回


def _clip_ok(g, steps):
    """裁剪记录：阈值正确、总步数严格等于由划分推出的应有步数、0 ≤ 被裁剪步数 ≤ 总步数（均为严格整数）、最大范数有限且非负。"""
    from snnpipe import train as ST  # 训练
    if not isinstance(g, dict):  # 缺失
        return False  # 非法
    st_, cl_ = _int_exact(g.get("steps")), _int_exact(g.get("clipped_steps"))  # 步数
    mx = g.get("max_grad_norm_before_clip")  # 最大范数
    return (g.get("max_norm") == ST.GRAD_CLIP_NORM and st_ is not None and st_ == steps and cl_ is not None and 0 <= cl_ <= st_
            and _finite(mx) and mx >= 0)  # 返回


def _expected_batches(n_expected):
    """由独立算出的训练试次数构造应有的批序列（与 train.fit 相同：批大小上限 32、保留尾批）。"""
    from dlpipe.train import batch_bounds  # 批边界
    return [b - a for a, b in batch_bounds(int(n_expected), 32, False)]  # 返回


def _n_accepted(pool, rows, st, params):
    """该结构在给定行上的被接受试次数（训练部分的实际训练试次数）。"""
    from mlpipe import evaluate as EV  # 接受条件
    from mlpipe.featuretable import take_rows  # 表
    from snnpipe import config as SC  # 结构
    return int(EV.accept_mask(take_rows(pool.t, rows), SC.NEED[st], params).sum())  # 返回


def _fit_counts_ok(rec, n_expected, epochs):
    """拟合记录的 n_train 与批序列严格等于由划分和接受集合独立推出的值，裁剪总步数 = 轮数 × 应有批数。"""
    bs = _expected_batches(n_expected)  # 应有批序列
    return (_int_exact(rec.get("n_train")) == n_expected and rec.get("batch_sizes") == bs
            and _clip_ok(rec.get("grad_clip"), epochs * len(bs)))  # 返回


def verify_model_record(name, st, mrec, rows, acc, task, outer, pool, params, snn, budget, models, sd):
    """R2：从冻结设置、预算与折身份独立核对候选内容、内层组 × 候选完整性、种子、检查点与成绩、选择结果（重算）、最终拟合与裁剪统计、
    权重键名/形状/dtype/有限性（按协议建模型严格载入）；R4：测试计数的折均值与逐试次一致、分支明细与总数一致、零脉冲比例的分母与 NA。"""
    import torch  # 权重
    from dlpipe import evaluate as DE  # 划分
    from snnpipe import config as SC, evaluate as SE, nets  # 第三阶段
    E, C = int(budget["max_epochs"]), int(budget["checkpoint_every"])  # 预算
    if mrec.get("budget") != {"max_epochs": E, "checkpoint_every": C}:  # 预算一致
        raise RuntimeError(f"{name} {st} 的预算记录与本次运行不符")  # 停止
    inh = (models["S-A"]["chosen_candidate"], models["S-B"]["chosen_candidate"]) if st == "S-C" else None  # S-C 的继承
    cands = SC.candidates(snn, st, inh)  # 冻结候选
    chosen = mrec.get("chosen_candidate")  # 选中
    if chosen not in cands:  # 必须逐字段等于某个冻结候选
        raise RuntimeError(f"{name} {st} 的选中设置不是冻结候选之一")  # 停止
    ep = _int_exact(mrec.get("chosen_epochs"))  # 轮数（严格整数）
    if ep is None:  # 非整数
        raise RuntimeError(f"{name} {st} 的选中轮数不是整数")  # 停止
    ck = list(range(C, E + 1, C))  # 检查点
    dev_rows, _ = DE.outer_rows(pool, task, outer, params)  # 外层开发行（最终拟合的训练部分）
    if st in SC.CONTROLS:  # 对照：固定设置、E/2 轮、不做内层
        if ep != E // 2 or mrec.get("inner") != [] or mrec.get("selection") is not None:
            raise RuntimeError(f"{name} {st} 的对照训练记录不符（应为 E_max/2 轮、无内层）")  # 停止
    else:  # 主模型：内层组 × 候选完整、种子正确、成绩合法，并重算选择
        if ep not in ck:  # 轮数须为检查点
            raise RuntimeError(f"{name} {st} 的选中轮数不是检查点")  # 停止
        splits = DE.inner_splits(pool, task, outer, None, params)  # 内层划分（与训练时相同）
        groups = [sp[0] for sp in splits]  # 内层组号
        n_inner = {sp[0]: _n_accepted(pool, sp[1], st, params) for sp in splits}  # 各内层组应有的训练试次数（由划分与接受集合独立推出）
        inner = mrec.get("inner")  # 明细
        try:
            pairs = sorted((int(r["inner"]), int(r["candidate"])) for r in inner)  # 实有
        except (KeyError, TypeError, ValueError):
            raise RuntimeError(f"{name} {st} 的内层记录缺失或非法")  # 停止
        if pairs != sorted((g, c["index"]) for g in groups for c in cands):  # 完整、不重复
            raise RuntimeError(f"{name} {st} 的内层组 × 候选记录不完整或重复")  # 停止
        table = {c["index"]: {} for c in cands}  # 成绩表
        for r in inner:  # 逐项
            ci, gi = _int_exact(r.get("candidate")), _int_exact(r.get("inner"))  # 候选与组（严格整数）
            if ci is None or gi is None or _int_exact(r.get("seed")) != SC.fit_seed(st, task, outer, ci, gi):  # 种子
                raise RuntimeError(f"{name} {st} 内层拟合种子不符")  # 停止
            sc = {int(k): v for k, v in (r.get("scores") or {}).items()}  # 成绩
            if sorted(sc) != ck:  # 检查点齐全
                raise RuntimeError(f"{name} {st} 内层检查点不齐")  # 停止
            for e_, v in sc.items():  # 成绩合法
                ba, cst = v.get("BA") if isinstance(v, dict) else None, v.get("c") if isinstance(v, dict) else None  # 取值
                if not (_finite(ba) and 0 <= ba <= 1 and _finite(cst) and cst >= 0):
                    raise RuntimeError(f"{name} {st} 内层成绩非法")  # 停止
                table[ci].setdefault(e_, []).append({"BA": ba, "c": cst})  # 加入
            if not _fit_counts_ok(r, n_inner[gi], E):  # 训练试次数、批序列、裁剪步数（由划分独立推出）
                raise RuntimeError(f"{name} {st} 内层拟合的训练试次数、批序列或梯度裁剪记录与数据划分不符")  # 停止
        c2, ep2, info2 = SE.select(cands, table, len(groups))  # 重算选择
        sel = mrec.get("selection") if isinstance(mrec.get("selection"), dict) else {}  # 记录
        stats_ok = all(_finite(sel.get(k)) for k in ("B_star", "chosen_inner_BA", "chosen_inner_c")) \
            and 0 <= sel["B_star"] <= 1 and 0 <= sel["chosen_inner_BA"] <= 1 and sel["chosen_inner_c"] >= 0  # 先验证有限与合法范围（NaN 不能绕过比较）
        if not stats_ok:
            raise RuntimeError(f"{name} {st} 的选择摘要缺失、非有限或超出合法范围")  # 停止
        if c2 != chosen or ep2 != ep or abs(sel["B_star"] - info2["B_star"]) > 1e-12 or abs(sel["chosen_inner_BA"] - info2["chosen_inner_BA"]) > 1e-12 \
                or abs(sel["chosen_inner_c"] - info2["chosen_inner_c"]) > 1e-9 * max(1.0, abs(info2["chosen_inner_c"])) \
                or [list(x) for x in info2["shortlist"]] != [list(x) for x in sel.get("shortlist", [])]:
            raise RuntimeError(f"{name} {st} 的选择结果与内层成绩重算不一致")  # 停止
    seed = SC.fit_seed(st, task, outer, chosen["index"], 0)  # 最终拟合种子
    ff = mrec.get("final_fit") or {}  # 最终拟合
    if _int_exact(ff.get("seed")) != seed or _int_exact(ff.get("epochs")) != ep or any(str(x.get("final_seed")) != str(seed) for x in rows):
        raise RuntimeError(f"{name} {st} 最终拟合的种子或轮数不符")  # 停止
    if not _fit_counts_ok(ff, _n_accepted(pool, dev_rows, st, params), ep):  # 训练试次数、批序列、裁剪步数（由外层划分与接受集合独立推出）
        raise RuntimeError(f"{name} {st} 最终拟合的训练试次数、批序列或梯度裁剪记录与数据划分不符")  # 停止
    model = nets.build(st, SC.branch_settings(st, chosen), n_in_of(pool, st))  # 按协议建模型
    want = model.state_dict()  # 应有
    if not isinstance(sd, dict) or set(sd) != set(want) or any(
            (not torch.is_tensor(sd[k])) or tuple(sd[k].shape) != tuple(want[k].shape) or sd[k].dtype != torch.float32 or not bool(torch.isfinite(sd[k]).all()) for k in want):
        raise RuntimeError(f"{name} {st} 的权重键名、形状、dtype 或有限性不合法")  # 停止
    model.load_state_dict(sd, strict=True)  # 严格载入
    for a in [b.a for b in model.branch.values()] + [model.a_o]:  # k ∈ (0,1)
        k = float(torch.sigmoid(a.detach()))  # k
        if not (0.0 < k < 1.0):
            raise RuntimeError(f"{name} {st} 权重中的 k 超出 (0,1)")  # 停止
    om = mrec.get("test_operation_means") or {}  # 测试计数均值（R4）
    acc_rows = [x for x, a in zip(rows, acc) if a]  # 接受试次
    if int(om.get("n_accepted_test", -1)) != len(acc_rows):  # 分母
        raise RuntimeError(f"{name} {st} 的测试计数分母与接受试次数不符")  # 停止
    if not acc_rows:  # 没有接受试次：记 NA
        if om.get("zero_spike_trial_fraction") != "NA":
            raise RuntimeError(f"{name} {st} 无接受试次时零脉冲比例应记 NA")  # 停止
        return  # 结束
    mean = lambda f: sum(int(x[f]) for x in acc_rows) / len(acc_rows)  # 逐试次均值
    close = lambda a, b: abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))  # 容差
    want_log = SC.logical_counts(st)  # 第 7 节逻辑计数的应有值（由冻结结构独立构造）
    try:
        log_ok = om.get("logical_readout") == want_log["readout"] and all(_int_exact(v) is not None for v in om["logical_readout"].values())  # 读出部分：齐全、严格整数、数值正确
        log_ok = log_ok and all(all(_int_exact(om["branches"][br].get(f)) == v for f, v in want_log["branches"][br].items()) for br in want_log["branches"])  # PLIF 各分支
        log_ok = log_ok and om.get("zero_spike_fraction_denominator") == "accepted test trials of this structure"  # 零脉冲比例的分母字段
    except (KeyError, TypeError, AttributeError):
        log_ok = False  # 缺字段
    if not log_ok:
        raise RuntimeError(f"{name} {st} 的第 7 节逻辑计数缺失、非整数、为负或与冻结结构不符，或零脉冲比例缺少分母")  # 停止
    try:
        ok = (close(om["AC"], mean("ops_AC")) and int(om["U"]) == SC.expected_U(st) and close(om["c"], mean("ops_c"))
              and close(om["encoder_compares"], mean("enc_compares")) and close(om["encoder_add_sub"], mean("enc_add_sub")))  # 均值一致
        br_ac = sum(float(b["ac_input"]) + float(b["ac_recurrent"]) + float(b["ac_readout"]) for b in om["branches"].values())  # 分支明细合计
        ok = ok and close(br_ac, om["AC"]) and set(om["branches"]) == set(SC.BRANCHES[st]) and all(
            int(om["branches"][br]["plif_updates"]) == SC.HIDDEN[SC.kind_of(br)] * SC.BRANCHES[st][br][3]
            and 0.0 <= float(om["branches"][br]["zero_input_spike_trial"]) <= 1.0 and 0.0 <= float(om["branches"][br]["zero_hidden_spike_trial"]) <= 1.0
            for br in SC.BRANCHES[st])  # 明细合法
    except (KeyError, TypeError, ValueError):
        ok = False  # 缺字段
    if not ok:
        raise RuntimeError(f"{name} {st} 的测试计数均值、分支明细或零脉冲比例与逐试次记录不一致")  # 停止


def commit_fold(out, task, outer, results, structs, params, pool, identity_sha, snn, budget):
    """写临时目录 → C-DEC → 独立核对 → 清单 → 原子重命名。"""
    from snnpipe import evaluate as SE  # 第三阶段
    name = fold_name(task, outer)  # 名称
    tmp = os.path.join(out, "folds", name + ".tmp")  # 临时目录
    if os.path.exists(tmp): shutil.rmtree(tmp)  # 清掉残留
    os.makedirs(tmp)  # 新建
    for st in structs:  # 逐结构
        r = results[st]  # 结果
        R.write_csv(os.path.join(tmp, f"{st}_trials.csv"), r["rows"])  # 逐试次
        R.dump_json(os.path.join(tmp, f"{st}_model.json"), r["model"])  # 模型记录
        with open(os.path.join(tmp, f"{st}_weights.pt"), "wb") as f: f.write(r["weights"])  # 权重
    if "S-A" in structs and "S-B" in structs:  # C-DEC
        R.write_csv(os.path.join(tmp, "S-C-DEC_trials.csv"), SE.dec_rows(pool, task, outer, np.asarray(results["S-A"]["p"]), np.asarray(results["S-B"]["p"]), params))  # 写出
    verify_fold(tmp, task, outer, structs, params, pool, snn, budget)  # 核对
    files = sorted(os.listdir(tmp))  # 文件
    for f in files:
        RT.fsync_file(os.path.join(tmp, f))  # 数据文件落盘
    RT.write_durable(os.path.join(tmp, "MANIFEST.json"), json.dumps({"fold": name, "identity_sha256": identity_sha, "structures": list(structs),
                     "files": {f: R.sha_file(os.path.join(tmp, f)) for f in files}, "committed_at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False, indent=1))  # 清单最后写，并落盘
    os.replace(tmp, os.path.join(out, "folds", name))  # 原子重命名


def check_committed(out, task, outer, structs, params, pool, identity_sha, snn, budget):
    """已完成折是否可复用。"""
    try:
        verify_fold(os.path.join(out, "folds", fold_name(task, outer)), task, outer, structs, params, pool, snn, budget, identity_sha)  # 核对
    except Exception as exc:
        return False, str(exc)  # 不复用
    return True, ""  # 可复用


# ---------------------------------------------------------------- 参照：第二阶段 R1 等
def verify_phase2_reference(path, expected_subjects):
    """第二阶段合并结果 subject_metrics.csv：哈希等于 SNN-01 登记值；需要的 9 个结构 × 2 任务 × 29 人唯一完整；BA 有限且在 [0,1]。"""
    sha = R.sha_file(path)  # 哈希
    if sha != R1_REFERENCE_SHA256:  # 不是规定的文件
        raise RuntimeError(f"第二阶段参照文件哈希 {sha[:16]}… 与登记值 {R1_REFERENCE_SHA256[:16]}… 不一致")  # 停止
    rows = [r for r in R.read_csv(path) if r["config_id"] in PHASE2_CONFIGS]  # 需要的结构
    keys = [(r["task"], r["config_id"], int(r["subject"])) for r in rows]  # 身份
    want = {(t, c, s) for t in ("T1", "T2") for c in PHASE2_CONFIGS for s in expected_subjects}  # 应有
    if len(keys) != len(set(keys)) or set(keys) != want:  # 不完整或重复
        raise RuntimeError("第二阶段参照不是唯一完整的 2 任务 × 9 结构 × 29 人")  # 停止
    for r in rows:  # 类型与范围
        r["subject"] = int(r["subject"]); r["all_trial_BA"] = float(r["all_trial_BA"])  # 转换
        if not (math.isfinite(r["all_trial_BA"]) and 0.0 <= r["all_trial_BA"] <= 1.0):
            raise RuntimeError("第二阶段参照的 BA 非法")  # 停止
    return rows, {"source": os.path.abspath(path), "sha256": sha}  # 返回


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="第三阶段 SNN（SNN-01 v1.2）")  # 命令行
    ap.add_argument("--out", required=True); ap.add_argument("--resume", action="store_true")  # 输出与续跑
    ap.add_argument("--tasks", nargs="+", default=["T1", "T2"], choices=["T1", "T2"])  # 任务
    ap.add_argument("--subjects", nargs="+", type=int, default=None)  # 被试
    ap.add_argument("--structs", nargs="+", default=None, help="只运行部分结构（非正式，须加 --non-formal-subset；合成模式不受限）")  # 结构子集
    ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--syn-eeg-effect", type=float, default=0.5); ap.add_argument("--syn-nirs-effect", type=float, default=0.5)  # 合成
    ap.add_argument("--budget", type=int, nargs=2, required=True, metavar=("E_MAX", "CHECKPOINT"), help="真实训练前登记的预算：300 25 或 150 15；合成模式另可用任意值（非正式）")  # 预算
    ap.add_argument("--workers", type=int, default=12, help="CPU 工作进程数（每个 1 线程）")  # 进程数
    ap.add_argument("--window", type=int, default=12, help="同时打开的外层折数")  # 窗口
    ap.add_argument("--power-grace-seconds", type=int, default=300); ap.add_argument("--no-power-guard", action="store_true")  # 断电保护
    ap.add_argument("--abc-results", default=None, help="ABC 正式结果目录（真实数据时用于跨阶段比较）")  # 第一阶段
    ap.add_argument("--phase2-results", default=None, help="第二阶段合并结果目录（真实数据时用于非劣效检验与探索性比较）")  # 第二阶段
    ap.add_argument("--user-approved-real-training", action="store_true"); ap.add_argument("--non-formal-subset", action="store_true")  # 安全开关
    ap.add_argument("--raw-root", default=None, help="原始数据目录（不给则用 TRAIN-01 参数中的位置）")  # 平台适配
    ap.add_argument("--task-id", default="", help="训练机任务号（写进进度文件与实例登记）")  # 平台适配
    ap.add_argument("--gate-result", default=None, help="合并执行包的门控结果（真实数据正式训练必需，见协议 v1.1 §8A）")  # 平台适配
    args = ap.parse_args()  # 解析

    if args.raw_root:
        RT.relocate(raw_root=args.raw_root)  # 指定原始数据目录（只改内存中的 raw_root）
    os.environ["SNN_TASK_ID"] = args.task_id  # 任务号（进度文件用）
    from mlpipe import params as P, data_io  # 第一阶段
    from dlpipe import config as DCF, train as DTR, power  # 第二阶段
    from snnpipe import config as SC, train as ST  # 第三阶段
    params = P.load_params(); chmap = data_io.load_channel_map(); dlp = DCF.load_dl_params()  # 冻结参数
    try:
        snn = SC.load_params()  # SNN-01 冻结参数（v1.3）
        ST.check_params(snn)  # 训练修订与代码一致
    except RuntimeError as exc:
        R.refuse(str(exc))  # 拒绝
    frozen = list(params["data"]["subjects"])  # 29 人
    args.subjects = sorted(args.subjects or (list(range(1, 6)) if args.synthetic else frozen))  # 被试
    structs = args.structs or list(SC.TRAINED)  # 结构
    if "S-C" in structs and not ("S-A" in structs and "S-B" in structs):  # 依赖
        R.refuse("运行 S-C 需要同时运行 S-A 与 S-B。")  # 拒绝
    real = not args.synthetic  # 真实数据
    if real and not args.user_approved_real_training:
        R.refuse("在真实数据上训练需要代码审核通过和用户批准，并加上 --user-approved-real-training。")  # 拒绝
    if real and os.environ.get(power.OVERRIDE_ENV):
        R.refuse(f"环境变量 {power.OVERRIDE_ENV} 只供自检，真实数据运行时必须清除。")  # 拒绝
    if real and tuple(args.budget) not in LADDER:  # 预算须为方案允许的档位
        R.refuse(f"真实数据的预算必须是 SNN-01 第 8 节的档位之一：{LADDER}。")  # 拒绝
    if real and tuple(args.budget) != REGISTERED_BUDGET:  # 且必须是已登记的那一档（全部结构同一方案）
        R.refuse(f"真实数据的预算必须是已登记的 {REGISTERED_BUDGET}；改档须重新登记并送审。")  # 拒绝
    full = args.subjects == sorted(frozen) and args.tasks == ["T1", "T2"] and structs == list(SC.TRAINED)  # 完整范围
    if real and not full and not args.non_formal_subset:
        R.refuse("真实数据只跑部分范围时必须加 --non-formal-subset。")  # 拒绝
    if real:  # 协议 v1.1 §8A：真实数据正式训练必须有通过的门控结果，且绑定当前代码与参数
        try:
            check_gate_result(args.gate_result, SC.load_params()["_sha256"], args, sys.argv[1:], real=True)  # 核对（完整结构、任务、环境、执行参数、获准资源）
        except RuntimeError as exc:
            R.refuse(str(exc))  # 拒绝（门控失败或不匹配时不进入正式训练）
    if real and not (args.abc_results and args.phase2_results):
        R.refuse("真实数据需要 --abc-results 与 --phase2-results。")  # 拒绝
    abc_sha = p2_sha = None  # 参照身份
    if real:  # 训练开始前核对两个参照
        try:
            abc_sha = R.verify_abc_reference(args.abc_results, params, dlp)[1]["subject_metrics_sha256"]  # 第一阶段
            p2_sha = verify_phase2_reference(os.path.join(args.phase2_results, "subject_metrics.csv"), frozen)[1]["sha256"]  # 第二阶段
        except RuntimeError as exc:
            R.refuse(str(exc))  # 拒绝
    if args.resume:
        if not os.path.exists(os.path.join(args.out, "run_identity.json")): R.refuse("--resume 需要已有的输出目录。")  # 拒绝
    elif os.path.exists(args.out) and os.listdir(args.out):
        R.refuse("输出目录非空。续跑请加 --resume。")  # 拒绝
    os.makedirs(args.out, exist_ok=True)  # 输出目录
    inst = RT.new_instance_id(); os.environ[RT.ENV_INSTANCE] = inst  # 本次运行实例（工作进程继承）
    os.environ[RT.ENV_CONTROL] = RT.control_dir()  # 本项目控制目录（工作进程继承）
    try:
        lock = RT.RunLock(args.out).acquire(inst)  # 独占锁：确认输出目录后立即原子取得，之后才建缓存、写身份或训练（两次同时启动只有一个能继续）
    except RuntimeError as exc:
        R.refuse(str(exc))  # 拒绝
    import psutil  # 进程信息
    idir = os.path.join(RT.control_dir(), "instances", inst); os.makedirs(idir, exist_ok=True)  # 实例登记目录
    RT.write_durable(os.path.join(idir, "main.json"), json.dumps({"role": "scheduler", "pid": os.getpid(), "create_time": psutil.Process().create_time(),
                     "out": os.path.abspath(args.out), "task": args.task_id, "workers": args.workers}))  # 取锁后立即登记调度进程（R1：暂停时可核验，不会出现空集合）
    try:
        left = RT.leftover_procs(os.path.abspath(args.out), inst)  # 同一输出目录的旧实例中仍存活的登记进程（R2）
    except RT.Unverifiable as exc:
        R.refuse(f"旧实例的登记无法核验（{exc}），不开始训练")  # 拒绝（不按"没有遗留"处理）
    if left:
        R.refuse(f"同一输出目录的旧实例仍有 {len(left)} 个登记进程在运行（调度进程已退出的遗留工作进程），先用 pause-exit 或 restart 清理后再续跑")  # 拒绝
    budget = {"max_epochs": int(args.budget[0]), "checkpoint_every": int(args.budget[1])}  # 预算
    eff = {"snn": snn, "dlp": dlp, "budget": budget}  # 工作进程消费的完整有效设置
    eff_sha = hashlib.sha256(R.canon(eff).encode()).hexdigest()  # 哈希
    cache_dir, cfg_path = os.path.join(args.out, "cache"), os.path.join(args.out, "effective_config.json")  # 路径
    if args.resume and (not os.path.exists(cfg_path) or R.canon(json.load(open(cfg_path, encoding="utf-8"))) != R.canon(eff)):
        R.refuse("effective_config.json 与本次构造的有效设置不一致（或缺失），不续跑。")  # 拒绝
    os.makedirs(os.path.join(args.out, "folds"), exist_ok=True)  # 目录

    import torch  # 版本
    import numba  # 版本
    env = DTR.environment(); env.update({"numba": numba.__version__, "impl_snn": ST.IMPL, "threads_per_worker": 1, "torch_threads_main": torch.get_num_threads()})  # 环境
    code = current_code_hashes()  # 代码哈希
    print("一、数据缓存", flush=True)  # 阶段
    if args.resume and os.path.exists(os.path.join(cache_dir, "cache_identity.json")):  # 续跑：核对
        cache_id = R.check_cache(args, params, cache_dir)  # 核对缓存身份
        npy_hashes = mmap_hashes(cache_dir)  # 实算副本哈希；下面并入运行身份，与原运行身份比对（R3）
    else:  # 新建（复用第二阶段的输入构造，数值完全相同）
        cache_id = R.build_cache(args, params, chmap, cache_dir); npy_hashes = write_mmap_cache(cache_dir)  # 建立并与 pool.npz 逐数组核对
    identity = {"code_files_sha256": code, "snn_params_sha256": snn["_sha256"], "dl_params_sha256": dlp["_sha256"], "train01_params_sha256": params["_sha256"],
                "channel_map_sha256": chmap["_sha256"], "cache": cache_id, "cache_npy_sha256": npy_hashes, "environment": env, "workers": args.workers, "tasks": args.tasks,
                "structs": structs, "subjects": args.subjects, "synthetic": args.synthetic, "budget": budget, "effective_config_sha256": eff_sha,
                "abc_reference_sha256": abc_sha, "phase2_reference_sha256": p2_sha, "snn_code_version": snnpipe.SNN_CODE_VERSION,
                "abc_results_path": os.path.abspath(args.abc_results) if args.abc_results else None,
                "phase2_results_path": os.path.abspath(args.phase2_results) if args.phase2_results else None}  # 运行身份
    identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()  # 身份哈希
    if args.resume:  # 续跑：身份一致
        if json.load(open(os.path.join(args.out, "run_identity.json"), encoding="utf-8"))["identity_sha256"] != identity_sha:
            R.refuse("本次运行身份与原运行不一致（代码、参数、数据、环境、预算或实现已改变），不续跑。")  # 拒绝
    else:
        R.dump_json(os.path.join(args.out, "run_identity.json"), {"identity_sha256": identity_sha, "identity": identity, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")})  # 写出
        R.dump_json(cfg_path, eff)  # 写出

    pool = load_pool_mmap(cache_dir)  # 数据池
    folds = [(t, s) for t in args.tasks for s in args.subjects]  # 外层折
    done, attempts = set(), os.path.join(args.out, "attempts.jsonl")  # 已完成
    for t, s in folds:  # 核对已完成折
        name = fold_name(t, s)  # 名称
        if os.path.exists(os.path.join(args.out, "folds", name)):  # 已有
            ok, why = check_committed(args.out, t, s, structs, params, pool, identity_sha, snn, budget)  # 核对
            if not ok: R.refuse(f"已完成折 {name} 不能复用：{why}。请人工检查，不混用旧文件。")  # 拒绝
            done.add((t, s))  # 复用
        tmp = os.path.join(args.out, "folds", name + ".tmp")  # 残留
        if os.path.exists(tmp):
            ab = tmp[:-4] + f".abandoned_{time.strftime('%Y%m%d_%H%M%S')}"; os.rename(tmp, ab)  # 标为废弃
            with open(attempts, "a", encoding="utf-8") as f:
                f.write(json.dumps({"fold": name, "event": "abandoned_incomplete_tmp", "moved_to": os.path.basename(ab), "at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")  # 记录
    todo = [f for f in folds if f not in done]  # 待运行
    print(f"二、训练：共 {len(folds)} 折，复用 {len(done)} 折，待运行 {len(todo)} 折", flush=True)  # 阶段
    RT.keep_awake(True)  # 运行期间请求系统不睡眠
    _W["progress"] = {"folds_total": len(folds), "folds_done": len(done), "units_root": os.path.join(args.out, "units"), "t0": time.time(), "units_start": UN_count(args.out)}  # 进度基准
    write_status(args.out, "running")  # 进度文件
    power_info = {"guard_enabled": not args.no_power_guard, "grace_seconds": args.power_grace_seconds}  # 断电保护
    if todo:
        guard = None if args.no_power_guard else power.PowerGuard(args.out, grace=args.power_grace_seconds).start()  # 启动
        try:
            run_folds(args, todo, structs, cache_dir, cfg_path, eff_sha, params, pool, identity_sha, attempts, npy_hashes, snn, budget)  # 训练
        finally:
            if guard: guard.stop(); power_info["paused_seconds_this_invocation"] = guard.paused_total  # 收尾
    print("三、汇总", flush=True)  # 阶段
    finalize(args, structs, params, dlp, snn, pool, real, full, identity_sha, power_info)  # 汇总
    write_status(args.out, "completed")  # 进度文件
    RT.keep_awake(False); lock.release()  # 收尾


def UN_count(out):
    """已提交的拟合单元数。"""
    from snnpipe import units as UN  # 拟合单元
    return UN.count_committed(os.path.join(out, "units"))  # 返回


def write_status(out, status, throttle=0, **extra):
    """写进度文件（协议 §5.4）：折与拟合单元的完成数、状态、是否暂停、预计剩余时间；不含数据内容与详细路径。"""
    pr = _W.get("progress")  # 进度基准
    if pr is None:
        return  # 尚未进入训练阶段
    now = time.time()  # 现在
    if throttle and now - pr.get("last_write", 0) < throttle:
        return  # 限频
    pr["last_write"] = now  # 记录
    units = UN_count(out)  # 已提交拟合单元
    rate = (units - pr["units_start"]) / max(now - pr["t0"], 1.0)  # 本次启动以来的速度（单元/秒）
    folds_left = pr["folds_total"] - pr["folds_done"]  # 剩余折
    RT.write_progress(out, status=status, paused=RT.read_pause() is not None, folds_done=pr["folds_done"], folds_total=pr["folds_total"],
                      fit_units_committed=units, fit_units_per_hour=round(rate * 3600, 2), folds_left=folds_left,
                      eta="NA", eta_reason="各结构每轮耗时不同，内层候选与检查点选出的轮数也不同，暂不能可靠估计剩余时间；拟合速度只供参考，不是剩余时间", **extra)  # 写出（协议 §5.4）


def check_gate_result(path, snn_sha, args, argv, real=True):
    """协议 v1.1 §8A（SNN-PLAT-01 审核 R3）：真实数据正式训练必须有门控结果，并逐项核对：
    状态为通过；模式为 formal（真实数据）；该模式必需的全部步骤都在且都通过、没有失败步骤；任务号与本次一致；
    代码哈希（含门控、控制、自检脚本与控制模板）、SNN 参数哈希、实际环境与当前一致；本次执行参数与门控时一致；进程数不超过获准资源。"""
    import snn_gate as G  # 门控的同一口径
    if not path or not os.path.exists(path):
        raise RuntimeError("真实数据正式训练需要 --gate-result 指向通过的门控结果（协议 v1.1 §8A），已拒绝")  # 拒绝
    try:
        g = json.load(open(path, encoding="utf-8"))  # 读取
    except (OSError, ValueError):
        raise RuntimeError("门控结果不可读，不进入正式训练")  # 拒绝
    if g.get("status") != "pass":
        raise RuntimeError("门控结果不是通过状态，不进入正式训练")  # 拒绝
    mode = g.get("mode")  # 模式
    if mode not in G.MODES or (real and mode != "formal"):
        raise RuntimeError("门控结果的模式不允许真实数据训练（平台验收模式只允许合成数据），不进入正式训练")  # 拒绝
    steps = g.get("steps") or []  # 步骤
    if [s.get("step") for s in steps if s.get("passed")] != G.REQUIRED_STEPS[mode] or any(not s.get("passed") for s in steps):
        raise RuntimeError("门控结果缺少必需步骤或含未通过步骤，不进入正式训练")  # 拒绝
    if not args.task_id or g.get("task") != args.task_id:
        raise RuntimeError("门控结果属于另一个任务（任务号不一致），不进入正式训练")  # 拒绝
    if g.get("code_files_sha256") != current_code_hashes() or g.get("snn_params_sha256") != snn_sha:
        raise RuntimeError("门控结果与当前代码或参数不一致（门控未绑定本次执行身份），不进入正式训练")  # 拒绝
    if g.get("env") != G.env_versions():
        raise RuntimeError("门控结果记录的环境与当前实际环境不一致，不进入正式训练")  # 拒绝
    if g.get("formal_args_sha256") != G.formal_args_sha256(argv):
        raise RuntimeError("本次执行参数与门控时的正式参数不一致，不进入正式训练")  # 拒绝
    cap = (g.get("approved_resources") or {}).get("workers_max")  # 获准上限
    if not isinstance(cap, int) or not 1 <= args.workers <= cap <= G.WORKERS_CAP:
        raise RuntimeError("进程数超出门控记录的获准资源，不进入正式训练")  # 拒绝
    if real and not (g.get("data_sha256") and g.get("platform_record_sha256") and g.get("package_sha256") and g.get("manifest_sha256")):
        raise RuntimeError("门控结果缺少包、MANIFEST、数据或平台验收记录的绑定，不进入正式训练")  # 拒绝
    return g  # 返回


def current_code_hashes():
    """当前代码文件哈希（与运行身份中的 code_files_sha256 同一口径）。"""
    return {os.path.relpath(f, HERE).replace(os.sep, "/"): R.sha_file(f) for f in sorted(glob.glob(os.path.join(HERE, "mlpipe", "*.py")) + glob.glob(os.path.join(HERE, "dlpipe", "*.py"))
            + glob.glob(os.path.join(HERE, "snnpipe", "*.py"))) + [os.path.join(HERE, f) for f in ("run_snn.py", "run_dl.py", "snn_gate.py", "snn_control.py", "selfcheck_snn.py")]
            + sorted(glob.glob(os.path.join(os.path.dirname(HERE), "control_templates", "EFF", "*.bat")))}  # 返回（snn-0.2.1：纳入门控、控制、门控所跑的自检脚本与控制模板，R3）


def run_folds(args, todo, structs, cache_dir, cfg_path, eff_sha, params, pool, identity_sha, attempts, npy_expected, snn, budget):
    """调度：CPU 进程池；同时打开 window 个外层折；S-C 在同折 S-A、S-B 完成后提交；每折完成即核对并提交。"""
    import multiprocessing as mp  # 多进程
    ex = cf.ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=worker_init,
                                initargs=(cache_dir, cfg_path, eff_sha, npy_expected, os.path.abspath(args.out), identity_sha))  # 进程池（拟合单元提交与实例登记）
    queue, open_, futs, t0 = list(todo), {}, {}, time.time()  # 状态
    # 长单元先提交，减少尾部等待：S-A 最慢，其次 S-B、对照
    first = [s for s in ("S-A", "S-B", "S-EOG", "S-EEG-REF", "S-NIRS-REF") if s in structs]  # 不依赖其他结构的

    def submit(fold, st, inh=None):
        futs[ex.submit(run_unit, fold[0], fold[1], st, inh)] = (fold, st)  # 提交

    def wait_resume():  # 调度器的安全点：本项目暂停时不打开新折、不提交新单元，写调度器确认
        RT.wait_if_paused("scheduler")  # 暂停中则确认并等待

    def open_next():
        wait_resume()  # 暂停期间不打开新折
        fold = queue.pop(0); open_[fold] = {}  # 打开
        with open(attempts, "a", encoding="utf-8") as f:
            f.write(json.dumps({"fold": fold_name(*fold), "event": "started", "at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")  # 记录
        for st in first: submit(fold, st)  # 提交

    try:
        while queue and len(open_) < args.window: open_next()  # 初始窗口
        while futs:  # 直到全部完成
            dn, _ = cf.wait(list(futs), timeout=5, return_when=cf.FIRST_COMPLETED)  # 等任一完成（最多 5 秒，便于响应暂停与更新进度）
            if RT.read_pause() is not None:  # 本项目暂停：调度器写确认；正在运行的单元在各自的安全点暂停
                RT.write_ack("scheduler", RT.read_pause())  # 确认
            write_status(args.out, "paused" if RT.read_pause() is not None else "running", throttle=30)  # 进度（最多 30 秒写一次）
            for fu in dn:
                fold, st = futs.pop(fu); res = fu.result(); open_[fold][st] = res  # 保存（失败在此抛出）
                if st in ("S-A", "S-B") and "S-C" in structs and "S-A" in open_[fold] and "S-B" in open_[fold] and "S-C" not in open_[fold] and \
                        not any(v == (fold, "S-C") for v in futs.values()):  # 两个分支都完成：提交 S-C（继承选中设置）
                    wait_resume()  # 暂停期间不提交新单元
                    submit(fold, "S-C", (open_[fold]["S-A"]["model"]["chosen_candidate"], open_[fold]["S-B"]["model"]["chosen_candidate"]))  # 提交
                if set(open_[fold]) == set(structs):  # 该折全部完成
                    commit_fold(args.out, fold[0], fold[1], open_.pop(fold), structs, params, pool, identity_sha, snn, budget)  # 核对并提交
                    _W["progress"]["folds_done"] += 1; write_status(args.out, "running")  # 进度
                    print(f"  已提交 {fold_name(*fold)}（用时 {time.time() - t0:.0f} 秒）", flush=True)  # 进度
                    if queue: open_next()  # 下一折
    except Exception as exc:  # 失败
        for fold in open_:
            with open(attempts, "a", encoding="utf-8") as f:
                f.write(json.dumps({"fold": fold_name(*fold), "event": "failed_uncommitted", "error": str(exc), "at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")  # 记录
        R.dump_json(os.path.join(args.out, "FAILED.json"), {"error": str(exc), "at": time.strftime("%Y-%m-%d %H:%M:%S")})  # 失败记录（完整信息，受控查看）
        write_status(args.out, "failed", **RT.error_summary(exc))  # 进度文件只写脱敏的错误类别与错误码
        ex.shutdown(cancel_futures=True); print("已停止：" + str(exc), flush=True); sys.exit(3)  # 退出
    ex.shutdown()  # 关闭


def finalize(args, structs, params, dlp, snn, pool, real, full, identity_sha, power_info):
    """汇总：先重新核对全部外层折，再从中计算全部输出；run_info.json 最后写。"""
    from snnpipe import stats as SS, config as SC  # 统计与结构
    out = args.out  # 输出
    for t in args.tasks:  # 先核对
        for s in args.subjects:
            ok, why = check_committed(out, t, s, structs, params, pool, identity_sha, snn, dict(json.load(open(os.path.join(out, "effective_config.json"), encoding="utf-8"))["budget"]))  # 核对
            if not ok: raise RuntimeError(f"汇总前核对失败：{fold_name(t, s)}：{why}")  # 停止
    configs = list(structs) + (["S-C-DEC"] if "S-A" in structs and "S-B" in structs else [])  # 全部结构
    for sub in ("trials", "models", "weights"): os.makedirs(os.path.join(out, sub), exist_ok=True)  # 目录
    subject_rows, model_recs = [], {}  # 结果
    for task in args.tasks:  # 逐任务
        for cid in configs:  # 逐结构
            rows, ms = [], []  # 合并
            for s in args.subjects:
                d = os.path.join(out, "folds", fold_name(task, s)); rows += R.read_csv(os.path.join(d, f"{cid}_trials.csv"))  # 逐试次
                if cid != "S-C-DEC":
                    ms.append(json.load(open(os.path.join(d, f"{cid}_model.json"), encoding="utf-8")))  # 模型记录
                    shutil.copy2(os.path.join(d, f"{cid}_weights.pt"), os.path.join(out, "weights", f"{task}_{cid}_s{s:02d}.pt"))  # 权重副本
            R.write_csv(os.path.join(out, "trials", f"{task}_{cid}.csv"), rows)  # 写出
            if ms: R.dump_json(os.path.join(out, "models", f"{task}_{cid}.json"), ms); model_recs[(task, cid)] = ms  # 写出
            subject_rows += R.subject_rows_of(rows, task, cid, params)  # 被试级
    R.write_csv(os.path.join(out, "subject_metrics.csv"), subject_rows)  # 写出
    R.write_csv(os.path.join(out, "summary.csv"), R.summary_rows(subject_rows, args.tasks, configs, params))  # 结构级
    expected = list(params["data"]["subjects"]) if real else args.subjects  # 应有被试
    if real:  # 参照：再次完整核对
        abc_rows, abc_src = R.verify_abc_reference(args.abc_results, params, dlp)  # 第一阶段
        p2_rows, p2_src = verify_phase2_reference(os.path.join(args.phase2_results, "subject_metrics.csv"), expected)  # 第二阶段
    else:  # 合成：第一阶段参照当场计算；第二阶段参照不可用（确认性族标为不完整）
        abc_rows, abc_src = R.abc_reference_rows(None, params, pool, False, dlp); p2_rows, p2_src = [], {"source": "unavailable_in_synthetic"}  # 参照
    R.write_csv(os.path.join(out, "reference_subject_metrics.csv"), abc_rows + p2_rows)  # 保存参照
    allrows = subject_rows + abc_rows + p2_rows  # 合并
    fam = SS.confirmatory_family(allrows, expected); fam.update({"phase2_reference": p2_src, "formal_preset_analysis": bool(real and full)})  # 非劣效检验
    R.dump_json(os.path.join(out, "noninferiority_tests.json"), fam)  # 写出
    ex = SS.exploratory(allrows, expected, params); ex.update({"phase1_reference": abc_src, "phase2_reference": p2_src})  # 探索性
    R.dump_json(os.path.join(out, "exploratory_comparisons.json"), ex)  # 写出
    res = {"by_task": {}}  # 运算代理与资源
    for (task, cid), ms in model_recs.items():  # 逐任务、结构
        def avg(key):  # 跨外层折平均（无接受试次的折不参与）
            vals = [m["test_operation_means"].get(key) for m in ms if m["test_operation_means"].get(key) is not None]  # 各折
            return float(np.mean(vals)) if vals else None  # 平均

        def pooled_zero(br, f):  # 零脉冲比例：按各折接受试次数加权合并（分母 = 全部接受试次）
            num = sum(m["test_operation_means"]["branches"][br][f] * m["test_operation_means"]["n_accepted_test"] for m in ms if m["test_operation_means"].get("branches"))
            den = sum(m["test_operation_means"]["n_accepted_test"] for m in ms)  # 分母
            return float(num / den) if den else "NA"  # 返回

        # 逻辑计数每试次固定：直接由冻结结构构造；各折记录在汇总前都已逐折核验与此一致（verify_model_record），不从任一折挑选
        res["by_task"].setdefault(task, {})[cid] = {
            "operation_proxy_mean_over_folds": {k: avg(k) for k in ("AC", "U", "c", "encoder_compares", "encoder_add_sub")},
            "logical_counts_per_trial": SC.logical_counts(cid),
            "zero_spike_trial_fraction_pooled": {br: {f: pooled_zero(br, f) for f in ("zero_input_spike_trial", "zero_hidden_spike_trial")} for br in SC.BRANCHES[cid]},
            "n_accepted_test_total": int(sum(m["test_operation_means"]["n_accepted_test"] for m in ms)),
            "n_parameters_by_fold": {int(m["outer_fold"]): m["n_parameters"] for m in ms},
            "chosen_candidate_by_outer": {int(m["outer_fold"]): m["chosen_candidate"]["index"] for m in ms},
            "chosen_epochs_by_outer": {int(m["outer_fold"]): m["chosen_epochs"] for m in ms},
            "learned_tau_by_outer": {int(m["outer_fold"]): m["learned_tau"] for m in ms},
            "unit_wall_seconds_sum": float(sum(m["seconds_inner_selection"] + m["seconds_final_fit"] for m in ms)),
            "recorded_pause_seconds_sum": float(sum(m["paused_seconds_inner_selection"] + m["paused_seconds_final_fit"] for m in ms))}  # 记录
    res["note"] = ("运算代理 c = AC + U 与第 7 节的分项（PLIF 偏置加法、漏电乘法、加减、比较；LI 偏置加法、乘法、加减；窗口平均加法与乘法）都是冻结的逐步、事件驱动算法在推理模式下的逻辑计数（v1.3），"
                   "不是能量，也不是 CPU/GPU 实际指令数；编码器的比较与加减按实际执行另报；零脉冲试次比例的分母为测试接受试次。"
                   "训练历时为各单元墙钟之和，含排队与并行争用，不能用来比较架构效率。能量以 HW-01 板上实测为准。")  # 说明
    R.dump_json(os.path.join(out, "resources.json"), res)  # 写出
    info = json.load(open(os.path.join(out, "run_identity.json"), encoding="utf-8"))  # 身份
    info.update({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "formal_preset_analysis": bool(real and full), "synthetic": not real, "power_guard": power_info})  # 运行信息
    R.dump_json(os.path.join(out, "run_info.json"), info)  # 写出（成功标记）
    print(f"完成。结果在 {out}", flush=True)  # 提示


if __name__ == "__main__":  # 作为脚本运行时
    main()  # 进入主流程
