"""ABC 流水线的运行入口。
用法见本目录的《运行说明.md》。默认拒绝在真实数据上训练，必须显式加上用户批准的开关才会运行。"""
import argparse  # 命令行参数
import csv  # 写 CSV
import glob  # 列出代码文件
import json  # 写 JSON
import os  # 路径与目录
import platform  # 记录环境
import sys  # 退出码
import time  # 计时
import numpy as np  # 数值计算

HERE = os.path.dirname(os.path.abspath(__file__))  # 代码所在目录
sys.path.insert(0, HERE)  # 让 Python 找到同目录下的 mlpipe 包
import mlpipe  # 本项目的流水线包
from mlpipe import params as P, data_io, featuretable, structures, evaluate, metrics, synthetic  # 各模块
from mlpipe.models import ModelFailure  # 训练失败的类型


def write_csv(path, rows):
    """把字典列表写成 CSV；字段取所有行的并集，按首次出现的顺序。"""
    keys = []  # 字段顺序
    for r in rows:  # 逐行收集字段
        for k in r:  # 逐个字段
            if k not in keys:  # 没见过的
                keys.append(k)  # 加入
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # 带 BOM 的 UTF-8，Excel 能直接打开中文
        w = csv.DictWriter(f, fieldnames=keys)  # 按字段写
        w.writeheader()  # 表头
        w.writerows(rows)  # 内容


def dump_json(path, obj, indent=1):
    """写 JSON 文件（保留中文）。"""
    with open(path, "w", encoding="utf-8") as f:  # 打开
        json.dump(obj, f, ensure_ascii=False, indent=indent)  # 写入


def code_identity():
    """实际运行的代码文件哈希，写进输出，便于核对用的是哪一版代码。"""
    files = sorted(glob.glob(os.path.join(HERE, "mlpipe", "*.py"))) + [os.path.join(HERE, "run_abc.py")]  # 包内文件与入口
    return {os.path.relpath(f, HERE).replace(os.sep, "/"): P.file_sha256(f) for f in files}  # 相对路径 → 哈希


def build_tables(args, params, chmap):
    """读取数据并提取特征。合成模式下不接触任何真实文件。"""
    tables, diag, hashes = {}, [], {}  # 特征表、噪声诊断、真实数据文件哈希
    t_io, t_feat = 0.0, 0.0  # 读文件耗时、特征耗时
    for s in args.subjects:  # 逐名被试
        t0 = time.perf_counter()  # 计时
        if args.synthetic:  # 合成数据
            sess = synthetic.make_subject(s, params, seed=1000 + s, eeg_effect=args.syn_eeg_effect, nirs_effect=args.syn_nirs_effect)  # 生成三段
        else:  # 真实数据
            sess = data_io.load_subject(args.data_root, s, params)  # 只读加载
            d = params["data"]  # 数据路径模板
            for mod, tpl in (("EEG", d["eeg_path_template"]), ("NIRS", d["nirs_path_template"])):  # 两种信号
                for name in ("cnt.mat", "mrk.mat"):  # 连续数据和标记
                    hashes[f"subject{s:02d}_{mod}_{name}"] = P.file_sha256(os.path.join(args.data_root, tpl.format(subject=s), name))  # 记录哈希
        t1 = time.perf_counter()  # 读取结束
        tables[s], dg = featuretable.build_subject_table(sess, params, chmap)  # 核对输入后做固定的因果处理与特征
        t2 = time.perf_counter()  # 特征结束
        diag += dg  # 累积噪声诊断
        t_io += t1 - t0  # 累计读取耗时
        t_feat += t2 - t1  # 累计特征耗时
        print(f"  被试 {s:02d}：{len(tables[s]['label'])} 次试验，特征已提取", flush=True)  # 进度
    if hashes:  # 真实数据时写出文件哈希
        dump_json(os.path.join(args.out, "data_files_sha256.json"), hashes)  # 写出
    return tables, diag, {"seconds_file_io_including_hashing": t_io, "seconds_preprocess_features": t_feat}  # 返回


def main():
    ap = argparse.ArgumentParser(description="ABC 传统机器学习流水线（TRAIN-01 v1.0 + F01）")  # 命令行说明
    ap.add_argument("--out", required=True, help="输出目录（必须是新目录，不覆盖旧结果）")  # 输出目录
    ap.add_argument("--data-root", default=None, help="真实数据根目录；默认取冻结参数里的位置")  # 数据位置
    ap.add_argument("--params", default=P.DEFAULT_PARAM_PATH, help="冻结参数文件")  # 参数文件
    ap.add_argument("--tasks", nargs="+", default=["T1", "T2"], choices=["T1", "T2"], help="要运行的任务")  # 任务
    ap.add_argument("--structures", nargs="+", default=["all"], help="结构编号列表，或 all")  # 结构
    ap.add_argument("--subjects", nargs="+", type=int, default=None, help="被试编号；默认全部 29 人")  # 被试
    ap.add_argument("--features-only", action="store_true", help="只提取特征和噪声诊断，不训练任何模型")  # 只做特征
    ap.add_argument("--synthetic", action="store_true", help="使用合成数据，不读取真实文件")  # 合成模式
    ap.add_argument("--syn-eeg-effect", type=float, default=0.5, help="合成数据里脑电效应的大小")  # 合成脑电效应
    ap.add_argument("--syn-nirs-effect", type=float, default=0.5, help="合成数据里 fNIRS 效应的大小")  # 合成 fNIRS 效应
    ap.add_argument("--user-approved-real-training", action="store_true",
                    help="只有用户明确批准正式训练后才能加这个开关；不加时拒绝在真实数据上训练")  # 安全开关
    ap.add_argument("--non-formal-subset", action="store_true",
                    help="真实数据只训练部分被试时必须加；结果标为非正式，不能当作 29 人的预设分析")  # 子集标记
    args = ap.parse_args()  # 解析

    params = P.load_params(args.params)  # 读取并核对冻结参数
    chmap = data_io.load_channel_map()  # 读取并核对冻结的通道映射
    frozen_subjects = list(params["data"]["subjects"])  # 冻结的 29 名被试
    if args.subjects is None:  # 没指定被试
        args.subjects = frozen_subjects  # 用全部 29 人
    if args.data_root is None:  # 没指定数据位置
        args.data_root = params["data"]["raw_root"]  # 用冻结参数里的位置
    training_real = not args.synthetic and not args.features_only  # 是否要在真实数据上训练
    if training_real and not args.user_approved_real_training:  # 没有批准开关
        print("已拒绝：在真实数据上训练需要用户批准，并加上 --user-approved-real-training。")  # 说明原因
        sys.exit(2)  # 以非零状态退出
    formal = training_real and sorted(args.subjects) == sorted(frozen_subjects)  # 只有 29 人全部参与才是正式的预设分析
    if training_real and not formal and not args.non_formal_subset:  # 子集但没有声明
        print("已拒绝：真实数据只训练部分被试时必须加 --non-formal-subset，结果将标为非正式。")  # 说明原因
        sys.exit(2)  # 退出
    if os.path.exists(args.out) and os.listdir(args.out):  # 输出目录已有内容
        print("已拒绝：输出目录非空。请换一个新目录，旧结果不覆盖。")  # 说明原因
        sys.exit(2)  # 退出
    os.makedirs(os.path.join(args.out, "trials"), exist_ok=True)  # 逐试验结果目录
    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)  # 模型记录目录

    all_structs, abc34_sha = structures.load_structures()  # 34 个结构 + 5 个对照（核对清单哈希与合法性）
    import scipy, sklearn  # 记录版本用
    info = {"code_version": mlpipe.CODE_VERSION, "code_files_sha256": code_identity(),
            "params_path": params["_path"], "params_sha256": params["_sha256"],
            "abc34_list_sha256": abc34_sha, "channel_map_sha256": chmap["_sha256"],
            "synthetic": bool(args.synthetic), "features_only": bool(args.features_only),
            "formal_preset_analysis": bool(formal), "non_formal_subset": bool(training_real and not formal),
            "subjects": list(args.subjects), "tasks": args.tasks,
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "thread_env": {k: os.environ.get(k, "") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "test_set_access_note": "每个模型的测试部分在本次运行中只运行一次；重跑须换新目录并在协作记录写明原因和是否看过测试成绩",
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # 运行信息
    dump_json(os.path.join(args.out, "feature_layout.json"),
              dict(featuretable.feature_layout(params, chmap),
                   structures=[{k: s[k] for k in ("id", "group", "branches", "fusion", "family", "need")} for s in all_structs]))  # 实际的特征、通道与结构顺序

    print("一、读取数据并提取特征", flush=True)  # 阶段提示
    tables, diag, timing = build_tables(args, params, chmap)  # 特征表
    info.update(timing)  # 记录耗时
    write_csv(os.path.join(args.out, "nirs_noise_diagnostic.csv"), diag)  # 噪声诊断：只记录，不参与任何判定
    if args.features_only:  # 只做特征时到此为止
        summary = [{"subject": s, "n_trials": int(len(t["label"])), "min_valid_eeg": int(t["n_valid_eeg"].min()),
                    "min_valid_eog": int(t["n_valid_eog"].min()), "min_valid_nirs": int(t["n_valid_nirs"].min()),
                    "n_MA": int(t["label"].sum()), "max_degenerate": int(t["n_degenerate"].max())} for s, t in tables.items()]  # 每人概况
        write_csv(os.path.join(args.out, "feature_summary.csv"), summary)  # 写出概况
        info["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")  # 结束时间
        dump_json(os.path.join(args.out, "run_info.json"), info)  # 写运行信息
        print("只提取了特征，没有训练任何模型。", flush=True)  # 提示
        return  # 结束

    chosen = all_structs if args.structures == ["all"] else [s for s in all_structs if s["id"] in args.structures]  # 选定要跑的
    if not chosen:  # 没有匹配的结构
        print("已拒绝：没有匹配的结构编号。")  # 说明
        sys.exit(2)  # 退出
    print("二、训练与评估（内层只用训练部分；每个模型的测试部分只运行一次）", flush=True)  # 阶段提示
    subject_rows, model_bytes = [], {}  # 被试级指标、模型文件体积
    try:
        for task in args.tasks:  # 逐个任务
            runner = evaluate.run_t1 if task == "T1" else evaluate.run_t2  # 选择划分方式
            for st in chosen:  # 逐个结构
                rows, models = runner(st, tables, params)  # 运行
                write_csv(os.path.join(args.out, "trials", f"{task}_{st['id']}.csv"), rows)  # 逐试验结果
                mpath = os.path.join(args.out, "models", f"{task}_{st['id']}.json")  # 模型文件
                dump_json(mpath, models, indent=None)  # 模型、内层评分、计数、耗时
                model_bytes[f"{task}_{st['id']}"] = os.path.getsize(mpath)  # 实际文件字节数（含全部外层折）
                by_sub = {}  # 按被试分组
                for r in rows:  # 逐行
                    by_sub.setdefault(r["subject"], []).append(r)  # 归到对应被试
                for s, rs in sorted(by_sub.items()):  # 逐名被试算指标
                    y = np.array([r["label"] for r in rs])  # 标签
                    acc = np.array([r["accepted"] for r in rs]).astype(bool)  # 是否接受
                    sc = np.array([r["score"] if r["score"] != "" else np.nan for r in rs], dtype=np.float64)  # 分数
                    pos = np.array([r["position_in_pair"] for r in rs])  # 对内位置
                    m = metrics.subject_metrics(y, sc, acc, pos, params)  # 该被试的指标
                    m.update({"task": task, "config_id": st["id"], "subject": s})  # 加上身份
                    subject_rows.append(m)  # 累积
                vals = [m["all_trial_BA"] for m in subject_rows if m["task"] == task and m["config_id"] == st["id"]]  # 该结构的各被试成绩
                print(f"  {task} {st['id']}: 全体试验平衡准确率 均值 {np.nanmean(vals):.3f}（{len(vals)} 名被试）", flush=True)  # 进度
    except ModelFailure as exc:  # 训练不足、不收敛等
        dump_json(os.path.join(args.out, "FAILED.json"), {"failure": str(exc), "run_info": info})  # 写失败记录
        print("已停止：" + str(exc) + "。未汇总结果，请先报告。", flush=True)  # 按协议停下，不悄悄跳过
        sys.exit(3)  # 以非零状态退出

    write_csv(os.path.join(args.out, "subject_metrics.csv"), subject_rows)  # 被试级指标
    summary = []  # 结构级汇总
    cols = ["all_trial_BA", "all_trial_accuracy", "all_trial_macro_F1", "coverage_BL", "coverage_MA",
            "all_trial_BA_position1", "all_trial_BA_position2",
            "position1_coverage_BL", "position1_coverage_MA", "position2_coverage_BL", "position2_coverage_MA"]  # 汇总的指标
    for task in args.tasks:  # 逐任务
        for st in chosen:  # 逐结构
            ms = [m for m in subject_rows if m["task"] == task and m["config_id"] == st["id"]]  # 该结构的被试级指标
            for col in cols:  # 逐个指标，同一套汇总方式
                s = metrics.summarize([m.get(col, np.nan) for m in ms], params)  # 均值、标准差、中位数、四分位距、区间
                s.update({"task": task, "config_id": st["id"], "metric": col})  # 身份
                summary.append(s)  # 累积
    write_csv(os.path.join(args.out, "summary.csv"), summary)  # 写汇总

    fam = metrics.confirmatory_family(subject_rows, params, frozen_subjects if not args.synthetic else args.subjects)  # 固定的 4 项检验族
    fam["formal_preset_analysis"] = bool(formal)  # 是否为 29 人的正式预设分析
    dump_json(os.path.join(args.out, "confirmatory_tests.json"), fam)  # 写出
    info["model_file_bytes"] = model_bytes  # 模型文件体积
    info["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")  # 结束时间
    dump_json(os.path.join(args.out, "run_info.json"), info)  # 写运行信息
    print(f"完成。确认性检验族状态：{fam['family_status']}。结果在：{args.out}", flush=True)  # 提示


if __name__ == "__main__":  # 作为脚本运行时
    main()  # 进入主流程
