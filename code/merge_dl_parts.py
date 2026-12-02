"""合并 S1-3 的两段正式运行（路线 1、2 与路线 3），补算路线之间的探索性比较。不训练。
做法：两段的每个外层折都按协议独立核对（与续跑相同的 verify_fold），从核对过的逐试验记录重新计算全部汇总；
各段自己写出的汇总、参照与检验结果须与重算结果完全一致，否则拒绝；全部核对通过后才写出（先写临时目录，再原子改名）。
用法：python merge_dl_parts.py --part-r1r2 目录1 --part-r3 目录2 --out 新目录"""
import argparse  # 命令行
import glob  # 列文件
import hashlib  # 哈希
import json  # JSON
import os  # 路径
import shutil  # 目录操作
import sys  # 退出码
import tempfile  # 临时文件
import time  # 时间

HERE = os.path.dirname(os.path.abspath(__file__))  # 代码目录
sys.path.insert(0, HERE)  # 导入本目录的包与 run_dl
import run_dl as R  # 核对与汇总函数（与续跑、汇总共用同一份实现）

# 两段必须完全相同、且两侧都必须存在的运行身份字段（路线、分段、CPU 进程数与线程数允许不同：路线 3 不含 CPU 结构）
SAME = ["code_files_sha256", "dl_params_sha256", "a1_sha256", "a1_frozen", "s1_sha256", "s1_overrides", "train01_params_sha256", "channel_map_sha256",
        "cache", "environment", "tasks", "effective_training", "effective_controls", "abc_reference_sha256", "abc_results_path", "cpu_structures",
        "dl_code_version", "subjects", "synthetic"]
REQUIRED = SAME + ["routes", "formal_part", "effective_config_sha256"]  # 必需字段


def refuse(msg):
    """拒绝合并：不写任何成功输出。"""
    print("已拒绝合并：" + msg, flush=True); sys.exit(2)  # 退出


def same_csv(path, rows):
    """已有 CSV 与重算结果写出的内容是否逐字节相同。"""
    fd, tmp = tempfile.mkstemp(suffix=".csv"); os.close(fd)  # 临时文件
    try:
        R.write_csv(tmp, rows)  # 写重算结果
        return os.path.exists(path) and open(tmp, "rb").read() == open(path, "rb").read()  # 比较
    finally:
        os.remove(tmp)  # 删除临时文件


def same_json(path, obj):
    """已有 JSON 与重算结果是否相同（规范化后比较）。"""
    return os.path.exists(path) and R.canon(json.load(open(path, encoding="utf-8"))) == R.canon(obj)  # 比较


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # 参数
    ap.add_argument("--part-r1r2", required=True); ap.add_argument("--part-r3", required=True); ap.add_argument("--out", required=True)  # 三个目录
    args = ap.parse_args()  # 解析
    from mlpipe import params as P  # 第一阶段参数
    from dlpipe import config as CF, stats as STS  # 第二阶段
    params = P.load_params(); dlp = CF.load_dl_params()  # 冻结参数
    if os.path.exists(args.out) or os.path.exists(args.out + ".tmp"):  # 须新目录
        refuse("输出目录（或其临时目录）已存在")  # 退出
    parts = {"R1R2": args.part_r1r2, "R3": args.part_r3}  # 两段
    want_routes = {"R1R2": ["R1", "R2"], "R3": ["R3"]}  # 每段应有路线
    info, consumed = {}, {}  # 运行信息、消费文件的哈希
    for k, d in parts.items():  # 逐段核对运行记录
        p = os.path.join(d, "run_info.json")  # 完成后才有
        if not os.path.exists(p) or os.path.exists(os.path.join(d, "FAILED.json")):  # 未完成或失败
            refuse(f"{d} 没有 run_info.json 或有 FAILED.json")  # 退出
        info[k] = json.load(open(p, encoding="utf-8"))  # 读取
        ident = info[k].get("identity", {})  # 身份
        miss = [f for f in REQUIRED if f not in ident]  # 缺字段
        if miss:  # 必需字段缺失不能视为相同
            refuse(f"{d} 的运行身份缺少字段：{miss}")  # 退出
        sha = hashlib.sha256(json.dumps(ident, sort_keys=True, ensure_ascii=False).encode()).hexdigest()  # 重算身份哈希
        first = json.load(open(os.path.join(d, "run_identity.json"), encoding="utf-8"))  # 开始时写下的身份
        if sha != info[k].get("identity_sha256") or first.get("identity_sha256") != sha or R.canon(first.get("identity")) != R.canon(ident):  # 被改
            refuse(f"{d} 的运行身份与其哈希或开始时的记录不一致")  # 退出
        if ident["routes"] != want_routes[k]:  # 路线
            refuse(f"{d} 的路线是 {ident['routes']}，应为 {want_routes[k]}")  # 退出
        if not ident["synthetic"]:  # 真实数据：须为正式分段、完整 29 人与两个任务
            if ident["formal_part"] != k or info[k].get("formal_preset_analysis") is not True or ident["subjects"] != sorted(params["data"]["subjects"]) or ident["tasks"] != ["T1", "T2"]:  # 不完整
                refuse(f"{d} 不是 --formal-part {k} 的完整正式运行")  # 退出
    diff = [f for f in SAME if R.canon(info["R1R2"]["identity"][f]) != R.canon(info["R3"]["identity"][f])]  # 身份差异
    if diff:  # 不一致
        refuse("两段的运行身份不一致：" + "、".join(diff))  # 退出
    ident = info["R1R2"]["identity"]  # 共同身份
    for k, d in parts.items():  # 数据缓存
        if R.sha_file(os.path.join(d, "cache", "pool.npz")) != ident["cache"]["pool_sha256"]:  # 损坏
            refuse(f"{d} 的数据缓存与身份记录不符")  # 退出
    pool = R.load_pool(os.path.join(parts["R1R2"], "cache"))  # 数据池
    tasks, subjects, real = ident["tasks"], ident["subjects"], not ident["synthetic"]  # 范围
    for k, d in parts.items():  # 每个外层折独立核对
        for t in tasks:
            for s in subjects:
                ok, why = R.check_committed(d, t, s, want_routes[k], params, pool, info[k]["identity_sha256"])  # 核对
                if not ok:  # 不符
                    refuse(f"{d} 的外层折 {R.fold_name(t, s)} 未通过核对：{why}")  # 退出
                mf = os.path.join(d, "folds", R.fold_name(t, s), "MANIFEST.json")  # 完成清单
                consumed[os.path.relpath(mf, d).replace(os.sep, "/") + f"@{k}"] = R.sha_file(mf)  # 记录
    if real:  # 参照：真实数据重新完整核对冻结哈希
        ref_rows, ref_src = R.verify_abc_reference(ident["abc_results_path"], params, dlp)  # 核对
        if ref_src["subject_metrics_sha256"] != ident["abc_reference_sha256"]:  # 与运行时核对的不同
            refuse("ABC 参照与运行时核对过的文件不同")  # 退出
    else:  # 合成：当场重算
        ref_rows, ref_src = R.abc_reference_rows(None, params, pool, False, dlp)  # 计算
    recomputed, all_subject_rows = {}, []  # 各段重算结果、全部被试级
    for k, d in parts.items():  # 从核对过的外层折重算各段结果，并与该段自己的输出比较
        _, _, srows = R.collect(d, tasks, want_routes[k], subjects, params)  # 收集
        all_subject_rows += srows  # 合并
        expected = list(params["data"]["subjects"]) if real else subjects  # 应有被试
        checks = {"subject_metrics.csv": srows, "summary.csv": R.summary_rows(srows, tasks, R.configs_of(want_routes[k]), params), "reference_subject_metrics.csv": ref_rows}  # CSV
        for f, rows in checks.items():  # 逐个
            if not same_csv(os.path.join(d, f), rows):  # 不同
                refuse(f"{d} 的 {f} 与从外层折重算的结果不一致")  # 退出
        ex = STS.exploratory(srows + ref_rows, expected, params, want_routes[k]); ex["reference_source"] = ref_src  # 该段的探索性比较
        if not same_json(os.path.join(d, "exploratory_comparisons.json"), ex):  # 不同
            refuse(f"{d} 的 exploratory_comparisons.json 与重算结果不一致")  # 退出
        if k == "R1R2":  # 确认性检验族只来自路线 1
            fam = STS.confirmatory_family(srows + ref_rows, expected, params); fam["reference_source"] = ref_src; fam["formal_preset_analysis"] = bool(info[k]["formal_preset_analysis"])  # 重算
            if not same_json(os.path.join(d, "confirmatory_tests_R1.json"), fam):  # 不同
                refuse(f"{d} 的 confirmatory_tests_R1.json 与重算结果不一致")  # 退出
            recomputed["confirmatory"] = fam  # 保存
        for f in ("subject_metrics.csv", "summary.csv", "reference_subject_metrics.csv", "exploratory_comparisons.json", "run_info.json", "run_identity.json") + (("confirmatory_tests_R1.json",) if k == "R1R2" else ()):  # 消费文件
            consumed[f + f"@{k}"] = R.sha_file(os.path.join(d, f))  # 记录
    expected = list(params["data"]["subjects"]) if real else subjects  # 应有被试
    routes = ["R1", "R2", "R3"]  # 全部路线
    ex_all = STS.exploratory(all_subject_rows + ref_rows, expected, params, routes); ex_all["reference_source"] = ref_src  # 全部路线的探索性比较
    ex_all["merged_from"] = {k: {"dir": os.path.abspath(d), "identity_sha256": info[k]["identity_sha256"]} for k, d in parts.items()}  # 来源
    tmp = args.out + ".tmp"  # 临时目录：全部核对通过后才写
    os.makedirs(tmp)  # 新建
    R.write_csv(os.path.join(tmp, "subject_metrics.csv"), all_subject_rows)  # 被试级
    R.write_csv(os.path.join(tmp, "summary.csv"), R.summary_rows(all_subject_rows, tasks, R.configs_of(routes), params))  # 结构级（重算）
    R.write_csv(os.path.join(tmp, "reference_subject_metrics.csv"), ref_rows)  # 参照
    R.dump_json(os.path.join(tmp, "confirmatory_tests_R1.json"), recomputed["confirmatory"])  # 确认性检验族（重算并与第一段一致）
    R.dump_json(os.path.join(tmp, "exploratory_comparisons.json"), ex_all)  # 探索性比较
    merge = {"merged_at": time.strftime("%Y-%m-%d %H:%M:%S"), "parts": ex_all["merged_from"], "identity_fields_checked_equal": SAME,
             "merge_script_sha256": R.sha_file(os.path.abspath(__file__)), "run_dl_sha256": R.sha_file(os.path.join(HERE, "run_dl.py")),
             "abc_reference": ref_src, "consumed_files_sha256": consumed}  # 合并记录
    R.dump_json(os.path.join(tmp, "merge_info.json"), merge)  # 写出
    os.replace(tmp, args.out)  # 原子改名
    print(f"合并完成：{args.out}")  # 提示


if __name__ == "__main__":  # 作为脚本运行时
    main()  # 进入主流程
