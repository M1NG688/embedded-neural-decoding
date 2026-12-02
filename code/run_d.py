"""D 路线（EEG → 生成 fNIRS）的运行入口，按 DGEN-01 v1.2。
用法见本目录的《运行说明.md》。默认拒绝在真实数据上训练生成器或分类器，必须显式加上用户批准的开关才会运行。"""
import argparse  # 命令行参数
import copy  # 复制训练设置
import csv  # 读取 ABC 的被试级指标
import json  # 写 JSON
import os  # 路径与目录
import platform  # 记录环境
import sys  # 退出码
import time  # 计时
import numpy as np  # 数值计算

HERE = os.path.dirname(os.path.abspath(__file__))  # 代码所在目录
sys.path.insert(0, HERE)  # 让 Python 找到同目录下的 mlpipe 包
import mlpipe  # 本项目的流水线包
from mlpipe import params as P, data_io, featuretable, structures, evaluate, metrics  # ABC 共用模块
from mlpipe import nirs as nirsmod  # N3 模板
from mlpipe import dgen_data as DD, dgen_model as GM, dgen_eval as DE, dgen_fidelity as DF, dgen_synthetic as DS  # D 模块
from mlpipe.models import ModelFailure  # 训练失败的类型
from run_abc import write_csv, dump_json  # 与 ABC 相同的写文件方式


def code_identity():
    """实际运行的代码文件哈希。"""
    import glob  # 列文件
    files = sorted(glob.glob(os.path.join(HERE, "mlpipe", "*.py"))) + [os.path.join(HERE, "run_d.py"), os.path.join(HERE, "run_abc.py")]  # 包内文件与入口
    return {os.path.relpath(f, HERE).replace(os.sep, "/"): P.file_sha256(f) for f in files}  # 相对路径 → 哈希


def _jsonable(o):
    """把 numpy 类型转成 JSON 能写的类型。"""
    if isinstance(o, (np.integer,)):  # 整数
        return int(o)  # 转换
    if isinstance(o, (np.floating,)):  # 浮点
        return float(o)  # 转换
    if isinstance(o, (np.bool_,)):  # 布尔
        return bool(o)  # 转换
    if isinstance(o, np.ndarray):  # 数组
        return o.tolist()  # 转换
    raise TypeError(type(o))  # 其他类型报错


def timing_only(cfg, out, n_per_list, n_own):
    """只用训练一侧形状相同的随机数组，测量单个生成器的训练耗时（不读取任何数据）。"""
    rng = np.random.default_rng(0)  # 固定种子

    def fake(n, first):  # 形状与真实训练样本相同的随机数组
        ids = np.stack([np.repeat(np.arange(n // 36 + 1), 36)[:n] + first, np.zeros(n, int), np.zeros(n, int), np.tile(np.arange(36), n // 36 + 1)[:n]], 1)  # 稳定编号
        return rng.normal(size=(n, 6, 20)), rng.normal(size=(n, 2, 100)) * 0.3, rng.normal(size=(n, 2)), ids  # 输入、目标、坐标、编号

    t0 = time.perf_counter()  # 计时
    model, consts, rec = GM.train_from_scratch(fake(n_per_list, 0), fake(n_per_list, 10 ** 6), cfg, 1)  # 一个完整训练（预训练 + 微调）
    t_full = time.perf_counter() - t0  # 耗时
    t0 = time.perf_counter()  # 计时
    _, _, rec2 = GM.finetune_copy(model, consts, fake(n_own, 2 * 10 ** 6), cfg, 2, "timing_base")  # 一个本人续训
    t_short = time.perf_counter() - t0  # 耗时
    X = rng.normal(size=(36, 6, 20)); xy = rng.normal(size=(36, 2))  # 一次试验的 36 个通道
    t0 = time.perf_counter()  # 计时
    for _ in range(200):  # 重复 200 次
        GM.generate(model, consts, X, xy)  # 生成
    t_gen = (time.perf_counter() - t0) / 200  # 单次试验的平均生成耗时
    vol = {"full": 464, "short": 203}  # DGEN-01 第 15 节的运行量
    res = {"note": "随机数组、形状与真实训练清单相同；只测训练一侧耗时，不含数据读取、特征和分类",
           "samples_per_list": n_per_list, "samples_own_finetune": n_own, "threads": rec["threads"],
           "updates_full": rec["stage_pretrain"]["n_updates"] + rec["stage_finetune"]["n_updates"], "updates_short": rec2["stage_own_finetune"]["n_updates"],
           "seconds_one_full_training": t_full, "seconds_one_short_finetune": t_short, "seconds_generate_one_trial_36ch_pc": t_gen,
           "estimated_hours_all_generators": (vol["full"] * t_full + vol["short"] * t_short) / 3600, "run_volume": vol}  # 结果
    dump_json(os.path.join(out, "timing.json"), res)  # 写出
    print(json.dumps(res, ensure_ascii=False, indent=1))  # 打印


def load_data(args, params, chmap):
    """读取或合成每名被试的心算段与运动想象段，提取 ABC 特征表和 D 输入。"""
    tables, ddict, hashes, ampl = {}, {}, {}, {}  # 特征表、D 数据、文件哈希、合成强度
    montage = DS.synthetic_montage() if args.synthetic else DD.load_montage(args.data_root, params, args.subjects)  # 位置
    W, nb_names = DD.neighbour_matrix(montage, params)  # 4 近邻权重
    for s in args.subjects:  # 逐名被试
        if args.synthetic:  # 合成数据
            ma, mi = DS.make_d_subject(s, params, 2000 + s, montage, coupling=args.syn_coupling, class_shift=args.syn_class_shift)  # 合成
        else:  # 真实数据（只读）
            ma = data_io.load_subject(args.data_root, s, params, sessions=[2, 4, 6])  # 心算段
            mi = data_io.load_subject(args.data_root, s, params, sessions=[1, 3, 5])  # 运动想象段
            d = params["data"]  # 路径模板
            for mod, tpl in (("EEG", d["eeg_path_template"]), ("NIRS", d["nirs_path_template"])):  # 两种信号
                for name in ("cnt.mat", "mrk.mat", "mnt.mat"):  # 连续数据、标记、位置
                    hashes[f"subject{s:02d}_{mod}_{name}"] = P.file_sha256(os.path.join(args.data_root, tpl.format(subject=s), name))  # 哈希
        tables[s], _ = featuretable.build_subject_table(ma, params, chmap)  # 与 ABC 完全相同的特征表
        ddict[s] = DE.DData(DD.build_d_subject(ma, params, chmap), DD.build_d_subject(mi, params, chmap), W, montage)  # D 输入
        print(f"  被试 {s:02d}：心算 {len(tables[s]['label'])} 次、运动想象 {len(ddict[s].mi['label'])} 次，D 输入已提取", flush=True)  # 进度
    return tables, ddict, montage, W, nb_names, hashes  # 返回


def subject_rows_of(rows, task, cid, params, extra=None):
    """由逐试验记录算被试级指标（与 ABC 相同）。"""
    by = {}  # 按被试分组
    for r in rows:  # 逐行
        by.setdefault(r["subject"], []).append(r)  # 归组
    out = []  # 结果
    for s, rs in sorted(by.items()):  # 逐名被试
        y = np.array([r["label"] for r in rs])  # 标签
        acc = np.array([r["accepted"] for r in rs]).astype(bool)  # 是否接受
        sc = np.array([r["score"] if r["score"] != "" else np.nan for r in rs], dtype=np.float64)  # 分数
        pos = np.array([r["position_in_pair"] for r in rs])  # 对内位置
        m = metrics.subject_metrics(y, sc, acc, pos, params)  # 指标
        m.update({"task": task, "config_id": cid, "subject": s, **(extra or {})})  # 身份
        out.append(m)  # 加入
    return out  # 返回


SUMMARY_COLS = ["all_trial_BA", "all_trial_accuracy", "all_trial_macro_F1", "coverage_BL", "coverage_MA",
                "all_trial_BA_position1", "all_trial_BA_position2",
                "position1_coverage_BL", "position1_coverage_MA", "position2_coverage_BL", "position2_coverage_MA"]  # 与 ABC 汇总相同的 11 个指标


def summarize_rows(subject_rows, shuf_rows, params):
    """结构级汇总：正式与打乱两条链分别汇总，指标与 ABC 相同（含按对内位置分层的四项覆盖率）。"""
    summary = []  # 结果
    for chain, rows_ in (("formal", subject_rows), ("shuf", shuf_rows)):  # 两条链
        for task, cid in sorted({(m["task"], m["config_id"]) for m in rows_}):  # 逐组
            ms = [m for m in rows_ if m["task"] == task and m["config_id"] == cid]  # 被试级
            for col in SUMMARY_COLS:  # 逐指标
                sm = metrics.summarize([m.get(col, np.nan) for m in ms], params)  # 均值、标准差、中位数、四分位距、区间
                sm.update({"chain": chain, "task": task, "config_id": cid, "metric": col})  # 身份
                summary.append(sm)  # 加入
    return summary  # 返回


def abc_reference_rows(args, params, chmap, tables, frozen_subjects):
    """D 检验族的参照（A-E1-LDA、B-N1-LDA）和 D2 探索性比较的参照（C-E1-N1-FEAT-LDA）。
    真实数据：读取 ABC 正式结果并核对来源；合成数据：当场用 ABC 代码计算。"""
    need = ["A-E1-LDA", "B-N1-LDA", DE.D2_VS_C[1]]  # 三个参照
    if args.synthetic:  # 合成数据
        structs = [s for s in structures.load_structures()[0] if s["id"] in need]  # 两个结构
        rows = []  # 结果
        for task, runner in (("T1", evaluate.run_t1), ("T2", evaluate.run_t2)):  # 两个任务
            for st in structs:  # 两个结构
                r, _ = runner(st, tables, params)  # 运行
                rows += subject_rows_of(r, task, st["id"], params)  # 被试级指标
        return rows, {"source": "synthetic_in_process"}  # 返回
    d = args.abc_results  # ABC 正式结果目录
    info = json.load(open(os.path.join(d, "run_info.json"), encoding="utf-8"))  # 运行信息
    if info["params_sha256"] != params["_sha256"] or info["channel_map_sha256"] != chmap["_sha256"] or not info["formal_preset_analysis"] \
            or sorted(info["subjects"]) != sorted(frozen_subjects):  # 来源不符
        raise RuntimeError("ABC 结果的冻结参数、通道映射、正式标记或被试与本次不一致，不能作为 D 检验族的参照")  # 停止
    path = os.path.join(d, "subject_metrics.csv")  # 被试级指标
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8-sig")) if r["config_id"] in need]  # 两个参照
    for r in rows:  # 类型转换
        r["subject"] = int(r["subject"]); r["all_trial_BA"] = float(r["all_trial_BA"])  # 转换
    return rows, {"source": d, "subject_metrics_sha256": P.file_sha256(path), "abc_code_version": info["code_version"]}  # 返回


def main():
    ap = argparse.ArgumentParser(description="D 路线：EEG → 生成 fNIRS（DGEN-01 v1.2）")  # 命令行说明
    ap.add_argument("--out", required=True, help="输出目录（必须是新目录，不覆盖旧结果）")  # 输出目录
    ap.add_argument("--data-root", default=None, help="真实数据根目录；默认取冻结参数里的位置")  # 数据位置
    ap.add_argument("--params", default=P.DEFAULT_PARAM_PATH, help="TRAIN-01 冻结参数文件")  # 参数文件
    ap.add_argument("--tasks", nargs="+", default=["T1", "T2"], choices=["T1", "T2"], help="要运行的任务")  # 任务
    ap.add_argument("--structures", nargs="+", default=["all"], help="D 结构编号列表，或 all")  # 结构
    ap.add_argument("--subjects", nargs="+", type=int, default=None, help="被试编号；默认全部 29 人")  # 被试
    ap.add_argument("--inputs-only", action="store_true", help="只读取数据、核对位置、提取 D 输入并写概况，不训练任何东西")  # 只做输入
    ap.add_argument("--timing", action="store_true", help="只用随机数组测量单个生成器的训练耗时，不读取任何数据")  # 计时
    ap.add_argument("--synthetic", action="store_true", help="使用合成数据，不读取真实文件")  # 合成模式
    ap.add_argument("--syn-coupling", type=float, default=1.0, help="合成数据里脑电与 fNIRS 的耦合（0 表示无关）")  # 合成耦合
    ap.add_argument("--syn-class-shift", type=float, default=0.5, help="合成数据里强度的类别平移")  # 合成类别差
    ap.add_argument("--nonformal-epochs", nargs=3, type=int, default=None, metavar=("PRE", "FT", "OWN"),
                    help="只在合成模式下允许：缩短三个阶段的轮数，结果标为非正式")  # 缩短轮数
    ap.add_argument("--no-shuffle-control", action="store_true", help="不运行类别内打乱配对对照（结果标为非正式）")  # 跳过对照
    ap.add_argument("--abc-results", default=None, help="ABC 正式结果目录（真实数据时用于 D 检验族的参照）")  # ABC 结果
    ap.add_argument("--user-approved-real-training", action="store_true",
                    help="只有 D 代码审核通过、用户明确批准后才能加；不加时拒绝在真实数据上训练")  # 安全开关
    ap.add_argument("--non-formal-subset", action="store_true", help="真实数据只用部分被试或部分结构时必须加；结果标为非正式")  # 子集标记
    ap.add_argument("--outer-subjects", nargs="+", type=int, default=None,
                    help="分组并行用：读取全部被试的数据，但只跑这些被试的外层折；输出为“部分结果”，由 merge_d.py 合并")  # 分组并行
    args = ap.parse_args()  # 解析

    params = P.load_params(args.params)  # TRAIN-01 冻结参数
    chmap = data_io.load_channel_map()  # 冻结的通道映射
    dparams = DE.load_dgen_params()  # DGEN-01 冻结参数（核对哈希）
    cfg = copy.deepcopy(dparams["training"])  # 生成器训练设置
    if args.nonformal_epochs:  # 缩短轮数
        if not args.synthetic:  # 只在合成模式下允许
            print("已拒绝：--nonformal-epochs 只能用于合成数据。")  # 说明
            sys.exit(2)  # 退出
        cfg["pretrain"]["epochs"], cfg["finetune"]["epochs"], cfg["t2_own_finetune"]["epochs"] = args.nonformal_epochs  # 覆盖
    frozen_subjects = list(params["data"]["subjects"])  # 冻结的 29 名被试
    if args.subjects is None:  # 没指定被试
        args.subjects = list(range(1, 6)) if args.synthetic else frozen_subjects  # 合成默认 5 人（留一后 4 人可分成 4 组）
    if args.data_root is None:  # 没指定数据位置
        args.data_root = params["data"]["raw_root"]  # 冻结位置
    if os.path.exists(args.out) and os.listdir(args.out):  # 输出目录已有内容
        print("已拒绝：输出目录非空。请换一个新目录，旧结果不覆盖。")  # 说明
        sys.exit(2)  # 退出
    os.makedirs(args.out, exist_ok=True)  # 建目录
    if args.timing:  # 只计时
        timing_only(cfg, args.out, 28 * 60 * 36, 36 * 100)  # 跨被试：28 人 × 60 次 × 36 通道；续训：36 通道 × 100 次（运动想象 60 + 心算 40）
        return  # 结束
    training_real = not args.synthetic and not args.inputs_only  # 是否要在真实数据上训练
    if training_real and not args.user_approved_real_training:  # 没有批准开关
        print("已拒绝：在真实数据上训练 D 需要 D 代码审核通过和用户批准，并加上 --user-approved-real-training。")  # 说明
        sys.exit(2)  # 退出
    all_d, ml01_sha = structures.load_d_structures()  # 42 个 D 结构（核对清单哈希与合法性）
    chosen = all_d if args.structures == ["all"] else [s for s in all_d if s["id"] in args.structures]  # 选定的结构
    if not chosen:  # 没有匹配
        print("已拒绝：没有匹配的 D 结构编号。")  # 说明
        sys.exit(2)  # 退出
    full = sorted(args.subjects) == sorted(frozen_subjects) and len(chosen) == 42 and args.tasks == ["T1", "T2"] and not args.no_shuffle_control  # 是否完整
    formal = training_real and full  # 正式预设分析
    if training_real and not formal and not args.non_formal_subset:  # 子集但没有声明
        print("已拒绝：真实数据只跑部分被试、结构或任务时必须加 --non-formal-subset，结果将标为非正式。")  # 说明
        sys.exit(2)  # 退出
    if args.outer_subjects is not None and not set(args.outer_subjects) <= set(args.subjects):  # 外层折必须在被试范围内
        print("已拒绝：--outer-subjects 必须是 --subjects 的子集。")  # 说明
        sys.exit(2)  # 退出
    if training_real and not args.abc_results:  # 真实数据需要 ABC 参照
        print("已拒绝：真实数据需要 --abc-results 指向 ABC 正式结果目录（D 检验族的参照）。")  # 说明
        sys.exit(2)  # 退出
    if not args.inputs_only:  # 需要训练时才建结果子目录
        for sub in ("trials", "models", "generators", "fidelity"):  # 输出子目录
            os.makedirs(os.path.join(args.out, sub), exist_ok=True)  # 建立

    import scipy, sklearn, torch  # 记录版本
    info = {"code_version": mlpipe.CODE_VERSION, "code_files_sha256": code_identity(),
            "params_sha256": params["_sha256"], "dgen_params_sha256": dparams["_sha256"], "ml01_list_sha256": ml01_sha,
            "channel_map_sha256": chmap["_sha256"], "synthetic": bool(args.synthetic), "inputs_only": bool(args.inputs_only),
            "formal_preset_analysis": bool(formal), "non_formal": not formal, "nonformal_epochs": args.nonformal_epochs,
            "training_config": cfg, "subjects": list(args.subjects), "tasks": args.tasks, "structures": [s["id"] for s in chosen],
            "shuffle_control": not args.no_shuffle_control,
            "part": args.outer_subjects is not None, "outer_subjects": sorted(args.outer_subjects) if args.outer_subjects else None,
            "full_scope": bool(full), "training_real": bool(training_real), "synthetic_settings": None,
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "torch": torch.__version__, "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "test_set_access_note": "每个模型的测试部分在本次运行中只运行一次；重跑须换新目录并在协作记录写明原因和是否看过测试成绩",
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # 运行信息
    if args.synthetic:  # 合成模式的设置
        info["synthetic_settings"] = {"coupling": args.syn_coupling, "class_shift": args.syn_class_shift}  # 记录

    print("一、读取数据并提取 ABC 特征与 D 输入", flush=True)  # 阶段提示
    t0 = time.perf_counter()  # 计时
    tables, ddict, montage, W, nb_names, hashes = load_data(args, params, chmap)  # 数据
    info["seconds_data_and_inputs"] = time.perf_counter() - t0  # 耗时
    if hashes:  # 真实数据的文件哈希
        dump_json(os.path.join(args.out, "data_files_sha256.json"), hashes)  # 写出
    phys = [n[:-5] for n in chmap["nirs_intensity_names"][:36]]  # 物理通道名
    dump_json(os.path.join(args.out, "neighbours.json"), {"nirs_physical": phys, "neighbour_names": nb_names, "weights_36x30": W.tolist(),
                                                          "eeg_names": montage["eeg_names"], "nirs_xy": np.asarray(montage["nirs_xy"]).tolist(),
                                                          "montage_nirs_names": list(montage["nirs_names"]),
                                                          "eeg_pos_nonfinite": montage.get("eeg_pos_nonfinite", [])})  # 近邻与位置
    if list(montage["nirs_names"]) != phys:  # 位置文件的物理通道名须与冻结的通道映射一致
        raise RuntimeError("位置文件的物理通道名与冻结的通道映射不一致，已停止")  # 停止
    summ = [{"subject": s, "n_MA_trials": int(len(dd.ma["label"])), "n_MI_trials": int(len(dd.mi["label"])),
             "min_valid_gen_MA": int(dd.gv_ma.sum(1).min()), "min_valid_gen_MI": int(dd.gv_mi.sum(1).min()),
             "min_valid_nirs_MA": int(dd.ma["nirs_valid"].sum(1).min()), "min_valid_nirs_MI": int(dd.mi["nirs_valid"].sum(1).min()),
             "MA_trials_below_29_gen": int((dd.gv_ma.sum(1) < 29).sum()), "MI_trials_below_29_gen": int((dd.gv_mi.sum(1) < 29).sum()),
             "env_finite": bool(np.isfinite(dd.Xma).all() and np.isfinite(dd.Xmi).all())} for s, dd in ddict.items()]  # 每人概况
    write_csv(os.path.join(args.out, "d_input_summary.csv"), summ)  # 写出
    if args.inputs_only:  # 只做输入
        info["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")  # 结束时间
        dump_json(os.path.join(args.out, "run_info.json"), info)  # 写运行信息
        print("只读取数据并提取了 D 输入，没有训练任何生成器或分类器。", flush=True)  # 提示
        return  # 结束

    template = nirsmod.hrf_template(10.0, params)  # N3 模板
    rec_path = os.path.join(args.out, "generators", "records.jsonl")  # 生成器记录

    def on_trained(model, consts, rec):  # 每训练完一个生成器：保存权重、常数和记录
        GM.save_generator(os.path.join(args.out, "generators", rec["id"].replace("/", "__") + ".pt"), model, consts)  # 权重与常数
        rec["deployed_parameters"] = GM.deployed_parameter_count(model)  # 部署参数量
        with open(rec_path, "a", encoding="utf-8") as f:  # 追加记录
            f.write(json.dumps(rec, ensure_ascii=False, default=_jsonable) + "\n")  # 一行一个生成器
        print(f"    生成器 {rec['id']} 已训练（{rec['seconds']:.1f} 秒）", flush=True)  # 进度

    fid_rows, curve_rows, topo_rows = [], [], []  # 生成效果的结果
    lam = dparams["fidelity_verification_outer_test_only"]["comparators"]["ridge"]["lambda"]  # 岭回归正则系数

    def fidelity_cb(task, s, runner):  # 生成效果：只在外层测试数据上、只用最终生成器
        dd = runner.dd[s]  # 测试被试
        if task == "T1":  # 跨被试
            gen = runner.t1_final(s)  # 最终生成器
            rows = DE._rows_of(dd, "MA")  # 全部心算试验
            train, _ = runner.t1_split(s)  # 训练被试
            mc_parts = [(runner.dd[k].ma["YT"], runner.dd[k].ma["nirs_valid"]) for k in train]  # 28 名训练被试的心算段
            plan = [(k, "MI", DE._rows_of(runner.dd[k], "MI")) for k in train] + [(k, "MA", DE._rows_of(runner.dd[k], "MA")) for k in train]  # 最终生成器见过的全部数据
        else:  # 被试内
            gen = runner.t2_variant(s, "final")  # 最终变体
            rows = DE._rows_of(dd, "MA", [params["splits"]["T2_outer"]["test_original_session"]])  # 测试段
            dev = DE._rows_of(dd, "MA", params["splits"]["T2_outer"]["development_original_sessions"])  # 两个开发段
            mc_parts = [(dd.ma["YT"][dev], dd.ma["nirs_valid"][dev])]  # 本人两个心算开发段
            train, _ = runner.t1_split(s)  # 基础生成器的训练被试
            plan = [(k, "MI", DE._rows_of(runner.dd[k], "MI")) for k in train] + [(k, "MA", DE._rows_of(runner.dd[k], "MA")) for k in train] \
                + runner.t2_plan(s, "final")[1]  # 另外 28 人 + 本人续训数据
        G, gv = DE.generate_curves(dd, gen, rows)  # 网络
        nt = len(rows)  # 试验数
        ridge = DF.RidgeComparator(gen[1], lam).fit(DF.ridge_samples(runner.dd, plan))  # 岭回归（常数与最终生成器相同）
        Gr = ridge.predict(dd.Xma[rows].reshape(-1, 6, 20), np.tile(dd.xy, (nt, 1))).reshape(nt, 36, 2, 100)  # 预测
        Gr = np.concatenate([Gr[:, :, 0], Gr[:, :, 1]], axis=1)  # 72 通道
        mc, _ = DF.mean_curve(mc_parts)  # 平均曲线
        T = dd.ma["YT"][rows]  # 真实目标
        nv = dd.ma["nirs_valid"][rows]  # 真实有效性
        common = np.concatenate([nv & gv, nv & gv], axis=1)  # 共同有效集合
        curves = {"network": G, "mean_curve": np.broadcast_to(mc, G.shape).copy(), "ridge": Gr}  # 三种方法
        fid_rows.extend(DF.channel_rows(task, s, curves, T, common, dd.ma["label"][rows], mc, phys))  # 逐通道指标
        c, t = DF.class_curves(task, s, curves, T, common, dd.ma["label"][rows])  # 类别平均曲线与头皮分布
        curve_rows.extend(c); topo_rows.extend(t)  # 累积

    def progress(task, s):  # 进度
        print(f"  {task} 被试 {s:02d} 完成", flush=True)  # 打印

    subject_rows, shuf_rows, model_bytes = [], [], {}  # 被试级指标、打乱对照指标、模型文件体积
    outer = args.outer_subjects  # 只跑哪些外层折（None 表示全部）
    runner = srun = None  # 两条链的评估器
    try:
        print("二、正式链：生成器训练与 D 评估（每个模型的测试部分只运行一次）", flush=True)  # 阶段提示
        runner = DE.DRunner(tables, ddict, params, cfg, template, "formal", on_trained)  # 正式链
        for task in args.tasks:  # 逐个任务
            res = (runner.run_t1 if task == "T1" else runner.run_t2)(chosen, fidelity_cb, progress, outer)  # 运行
            for st in chosen:  # 逐结构写出
                rows, models = res[st["id"]]  # 结果
                write_csv(os.path.join(args.out, "trials", f"{task}_{st['id']}.csv"), rows)  # 逐试验
                mpath = os.path.join(args.out, "models", f"{task}_{st['id']}.json")  # 模型文件
                dump_json(mpath, models, indent=None)  # 写出
                model_bytes[f"{task}_{st['id']}"] = os.path.getsize(mpath)  # 体积
                subject_rows += subject_rows_of(rows, task, st["id"], params, {"chain": "formal"})  # 被试级指标
                vals = [m["all_trial_BA"] for m in subject_rows if m["task"] == task and m["config_id"] == st["id"]]  # 各被试成绩
                print(f"  {task} {st['id']}: 全体试验平衡准确率 均值 {np.nanmean(vals):.3f}（{len(vals)} 名被试）", flush=True)  # 进度
        if not args.no_shuffle_control:  # 类别内打乱配对对照
            print("三、打乱链：类别内整次试验置换的对照（只评估 D1-N1-LDA、D3-E1-N1-FEAT-LDA）", flush=True)  # 阶段提示
            ctrl = [s for s in all_d if s["id"] in structures.D_CONTROLS]  # 两个结构
            srun = DE.DRunner(tables, ddict, params, cfg, template, "shuf", on_trained)  # 打乱链
            for task in args.tasks:  # 逐个任务
                res = (srun.run_t1 if task == "T1" else srun.run_t2)(ctrl, None, progress, outer)  # 运行
                for st in ctrl:  # 逐结构写出
                    rows, models = res[st["id"]]  # 结果
                    write_csv(os.path.join(args.out, "trials", f"SHUF_{task}_{st['id']}.csv"), rows)  # 逐试验
                    dump_json(os.path.join(args.out, "models", f"SHUF_{task}_{st['id']}.json"), models, indent=None)  # 模型
                    shuf_rows += subject_rows_of(rows, task, st["id"], params, {"chain": "shuf"})  # 被试级指标
                    vals = [m["all_trial_BA"] for m in shuf_rows if m["task"] == task and m["config_id"] == st["id"]]  # 成绩
                    print(f"  打乱对照 {task} {st['id']}: 均值 {np.nanmean(vals):.3f}", flush=True)  # 进度
    except ModelFailure as exc:  # 训练不足、非有限值等
        dump_json(os.path.join(args.out, "FAILED.json"), {"failure": str(exc), "run_info": info})  # 失败记录
        print("已停止：" + str(exc) + "。未汇总结果，请先报告。", flush=True)  # 按协议停下
        sys.exit(3)  # 退出

    ref_rows, ref_src = abc_reference_rows(args, params, chmap, tables, frozen_subjects)  # D 检验族与 D2 探索性比较的参照
    m0, c0, _ = runner.bank.models[next(iter(runner.bank.models))]  # 任意一个生成器（结构相同），用于计时
    X1, xy1 = ddict[args.subjects[0]].Xma[0], ddict[args.subjects[0]].xy  # 一次试验的输入
    t0 = time.perf_counter()  # 计时
    for _ in range(100):  # 重复 100 次
        GM.generate(m0, c0, X1, xy1)  # 生成一次试验的 36 个通道
    gen_seconds = (time.perf_counter() - t0) / 100  # 单次试验的生成耗时（电脑端）
    if outer is not None:  # 分组并行的一部分：只保存本部分的中间结果，由 merge_d.py 合并后再汇总
        info.update({"formal_preset_analysis": False, "model_file_bytes": model_bytes, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})  # 本部分不是完整结果
        dump_json(os.path.join(args.out, "run_info.json"), info)  # 运行信息
        payload = {"subject_rows": subject_rows, "shuf_rows": shuf_rows, "fid_rows": fid_rows, "curve_rows": curve_rows, "topo_rows": topo_rows,
                   "ref_rows": ref_rows, "ref_src": ref_src, "nirs_xy": np.asarray(montage["nirs_xy"]).tolist(), "gen_seconds": gen_seconds}  # 中间结果
        with open(os.path.join(args.out, "part_payload.json"), "w", encoding="utf-8") as f:  # 写出（缺失值写成 NaN，读回仍是 NaN）
            json.dump(payload, f, ensure_ascii=False, default=_jsonable)  # 保存
        print(f"本部分完成（外层折 {sorted(outer)}）。请用 merge_d.py 合并全部部分。", flush=True)  # 提示
        return  # 结束
    recs = runner.records() + (srun.records() if srun is not None else [])  # 全部生成器记录
    expected = frozen_subjects if not args.synthetic else args.subjects  # 检验族应有的被试
    finalize(args.out, info, subject_rows, shuf_rows, fid_rows, curve_rows, topo_rows, ref_rows, ref_src,
             np.asarray(montage["nirs_xy"]), params, dparams, expected, formal, recs, gen_seconds, model_bytes)  # 汇总与写出


def finalize(out, info, subject_rows, shuf_rows, fid_rows, curve_rows, topo_rows, ref_rows, ref_src, nirs_xy,
             params, dparams, expected, formal, recs, gen_seconds, model_bytes):
    """全部外层折完成之后的汇总：被试级与结构级指标、打乱对照比较、D 检验族、D2 探索性比较、生成效果、资源记录、运行信息。
    串行运行时由 main 调用；分组并行时由 merge_d.py 在合并全部部分后调用。"""
    write_csv(os.path.join(out, "subject_metrics.csv"), subject_rows + shuf_rows)  # 被试级指标（含 chain 字段）
    write_csv(os.path.join(out, "summary.csv"), summarize_rows(subject_rows, shuf_rows, params))  # 结构级汇总

    comp = []  # 正式减打乱（描述性，不进入任何检验族）
    for task, cid in sorted({(m["task"], m["config_id"]) for m in shuf_rows}):  # 逐组
        f = {m["subject"]: m["all_trial_BA"] for m in subject_rows if m["task"] == task and m["config_id"] == cid}  # 正式
        s_ = {m["subject"]: m["all_trial_BA"] for m in shuf_rows if m["task"] == task and m["config_id"] == cid}  # 打乱
        subs = sorted(set(f) & set(s_))  # 共同被试
        if subs and sorted(f) == sorted(s_):  # 被试一致
            item = metrics.paired_test([f[k] for k in subs], [s_[k] for k in subs], params)  # 配对差值
            item.update({"task": task, "config_id": cid, "comparison": "formal_minus_shuffled", "subjects": subs,
                         "note": "描述性对照，不进入 D 的 6 项检验族；接近时只能写成“未观察到单次试验配对带来的收益”"})  # 说明
            comp.append(item)  # 加入
    dump_json(os.path.join(out, "shuffle_control_comparison.json"), comp)  # 写出

    fam = DE.d_family(subject_rows, ref_rows, dparams, params, expected)  # 6 项检验族
    fam.update({"formal_preset_analysis": bool(formal), "reference_source": ref_src})  # 记录
    dump_json(os.path.join(out, "d_family_tests.json"), fam)  # 写出
    d2c = DE.d2_vs_c(subject_rows, ref_rows, params, expected)  # D2 与 C 的探索性比较
    d2c.update({"formal_preset_analysis": bool(formal), "reference_source": ref_src})  # 记录参照来源与哈希
    dump_json(os.path.join(out, "d2_vs_c_exploratory.json"), d2c)  # 写出

    if fid_rows:  # 生成效果
        sub, ov = DF.aggregate(fid_rows, params)  # 汇总
        write_csv(os.path.join(out, "fidelity", "fidelity_channels.csv"), fid_rows)  # 逐通道
        write_csv(os.path.join(out, "fidelity", "fidelity_subjects.csv"), sub)  # 被试级
        write_csv(os.path.join(out, "fidelity", "fidelity_overall.csv"), ov)  # 总体
        grand = DF.grand_curves(curve_rows)  # 总平均曲线
        write_csv(os.path.join(out, "fidelity", "class_curves_subject.csv"), curve_rows)  # 各被试类别曲线
        write_csv(os.path.join(out, "fidelity", "class_curves_grand.csv"), grand)  # 总平均
        write_csv(os.path.join(out, "fidelity", "topography_subject.csv"), topo_rows)  # 头皮分布数据
        info["figures"] = DF.plot_figures(grand, topo_rows, nirs_xy, os.path.join(out, "fidelity")) or "已画图"  # 画图

    g = GM.Generator()  # 结构相同的网络，用于计数
    resources = {"deployed_parameters": GM.deployed_parameter_count(g), "fnirs_encoder_training_only_parameters": sum(p.numel() for p in g.enc_n.parameters()),
                 "macs_per_channel_trial": GM.macs_per_channel(), "macs_per_trial_36_channels": 36 * GM.macs_per_channel(),
                 "seconds_generate_one_trial_pc": gen_seconds,
                 "n_generators": {k: sum(1 for r in recs if r["chain"] == ch and r["task"] == tk)
                                  for k, ch, tk in (("formal_full", "formal", "T1"), ("formal_short", "formal", "T2"), ("shuf_full", "shuf", "T1"), ("shuf_short", "shuf", "T2"))},
                 "training_seconds_total": float(sum(r["seconds"] for r in recs)),
                 "note": "电脑端记录，不等于板上耗时或能量；能量为未实测"}  # 资源记录
    dump_json(os.path.join(out, "resources.json"), resources)  # 写出
    info.update({"formal_preset_analysis": bool(formal), "non_formal": not formal, "model_file_bytes": model_bytes,
                 "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})  # 运行信息
    dump_json(os.path.join(out, "run_info.json"), info)  # 写出
    print(f"完成。D 检验族状态：{fam['family_status']}。结果在：{out}", flush=True)  # 提示


if __name__ == "__main__":  # 作为脚本运行时
    main()  # 进入主流程
