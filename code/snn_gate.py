"""合并执行包的门控启动器（训练平台选择协议 v1.1 §8A；snn-0.2.1 按 SNN-PLAT-01 审核 R3 修订）。
两种模式（写在任务包的 gate_expect.json 的 mode 中）：
  formal               真实数据正式训练：门控 1 核对包哈希、MANIFEST、代码与参数哈希、实际环境、获准资源、原始数据哈希、平台验收记录；
  platform_acceptance  首次平台验收：只允许合成数据（正式参数必须带 --synthetic），不要求平台验收记录与数据哈希（避免循环依赖）。
之后：门控 2 单元自检；门控 3 合成数据短测试（不用真实数据）。
全部通过才写"通过"的门控结果（绑定任务号、模式、代码、参数、环境、获准资源、本次执行参数、包与数据哈希），并调用控制脚本启动；
run_snn.py 在入口再次逐项核对。任何一项不通过：写"未通过"，**不调用正式训练入口**，退出码 1。
用法：python snn_gate.py --task-id 任务号 --expect gate_expect.json --gate-dir 门控输出目录 --package-root 解压后的包目录
       --package-zip 任务包.zip --package-sha256 包外给出的哈希 [--no-start] -- <正式训练时 run_snn.py 的参数>"""
import argparse  # 命令行
import hashlib  # 哈希
import json  # 读写
import os  # 路径
import subprocess  # 子进程
import sys  # 退出
import time  # 时间

HERE = os.path.dirname(os.path.abspath(__file__))  # 代码目录
sys.path.insert(0, HERE)  # 导入本项目包
UNIT_LAST = "合计 75 项，通过 75 项，失败 0 项"  # 单元自检通过时的最后一行（结构化判定）
WORKERS_CAP = 16  # 用户批准的资源规则：SNN 只用 CPU，单独运行时最多 16 个进程（与其他项目同时运行时由任务包把上限写为 14）
MODES = ("formal", "platform_acceptance")  # 模式
STEPS_COMMON = ["门控1：包哈希", "门控1：MANIFEST", "门控1：期望文件与模式", "门控1：代码来源", "门控1：代码哈希", "门控1：SNN 参数哈希",
                "门控1：环境版本", "门控1：获准资源"]  # 两种模式共有的门控 1 步骤（按执行顺序）
REQUIRED_STEPS = {"formal": STEPS_COMMON + ["门控1：原始数据哈希", "门控1：平台验收记录", "门控2：单元自检", "门控3：合成数据短测试"],
                  "platform_acceptance": STEPS_COMMON + ["门控1：只用合成数据", "门控2：单元自检", "门控3：合成数据短测试"]}  # 各模式必需的全部步骤（按执行顺序；通过的步骤必须与之完全相同）
SMOKE_MAX_WORKERS = 3  # 合成短测试最多用 3 个进程，且不超过获准上限与本次进程数（SNN-PLAT-01 复核 R3-F2）
PLATFORM_FILES = ["snnpipe/runtime.py", "snnpipe/units.py", "run_snn.py", "snn_control.py", "snn_gate.py"]  # 平台公共运行代码（平台验收记录绑定这些文件）


def sha_file(path):
    """文件 SHA-256。"""
    h = hashlib.sha256()  # 哈希
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)  # 分块
    return h.hexdigest()  # 返回


def last_line(path):
    """日志最后一个非空行（UTF-8）。"""
    lines = [l.strip() for l in open(path, encoding="utf-8", errors="replace").read().splitlines() if l.strip()]  # 非空行
    return lines[-1] if lines else ""  # 返回


def env_versions():
    """实际环境版本（白名单字段）。"""
    import platform, torch, numpy, scipy, sklearn, numba, psutil  # 版本
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "numba": numba.__version__, "psutil": psutil.__version__}  # 返回


def normalize_formal_args(argv):
    """本次执行参数的规范形式：去掉控制脚本追加的 --task-id、--gate-result（各带一个值）和续跑时追加的 --resume。"""
    out, skip = [], False  # 结果
    for a in argv:
        if skip:
            skip = False; continue  # 跳过值
        if a in ("--task-id", "--gate-result"):
            skip = True; continue  # 跳过键和值
        if a == "--resume":
            continue  # 跳过
        out.append(a)  # 保留
    return out  # 返回


def formal_args_sha256(argv):
    """本次执行参数的哈希（门控结果与 run_snn.py 入口用同一口径）。"""
    return hashlib.sha256(json.dumps(normalize_formal_args(argv), ensure_ascii=False).encode()).hexdigest()  # 返回


def arg_value(argv, key, default=None):
    """从参数列表取某个键的值。"""
    return argv[argv.index(key) + 1] if key in argv and argv.index(key) + 1 < len(argv) else default  # 返回


def safe_rel(p):
    """包内相对路径是否安全：非空、相对、不含 ..、不以盘符或分隔符开头。"""
    q = (p or "").replace(chr(92), "/")  # 统一分隔符
    return bool(q) and not q.startswith("/") and ":" not in q and ".." not in q.split("/")  # 判定


def verify_package(zip_path, package_root, expect_path):
    """以获准 ZIP 为锚核对包（SNN-PLAT-01 复核 R3-F1）：
    ZIP 成员与 ZIP 内 MANIFEST 一一对应、路径安全、成员哈希等于清单；解压目录中每个清单文件的哈希等于清单（解压内容就是获准内容）；
    期望文件必须在清单中，且直接从 ZIP 读取（不信任解压目录中的副本，副本还须与之相同）。返回 (清单 {路径: 哈希}, 期望内容, 问题列表)。"""
    import zipfile  # 压缩包
    problems = []  # 问题
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]  # 文件成员
        if not all(safe_rel(n) for n in names):
            return {}, None, ["ZIP 中有不安全的路径"]  # 拒绝
        man = json.loads(z.read("MANIFEST.json").decode("utf-8"))["files"]  # ZIP 内的清单
        if not all(safe_rel(p) for p in man):
            return {}, None, ["MANIFEST 中有不安全的路径"]  # 拒绝
        if set(names) != set(man) | {"MANIFEST.json"}:
            problems.append("ZIP 成员与 MANIFEST 不一一对应")  # 不一致
        for p, h in man.items():
            if p in names and hashlib.sha256(z.read(p)).hexdigest() != h:
                problems.append(f"ZIP 成员哈希与 MANIFEST 不符：{p}")  # 不一致
        rel = os.path.relpath(os.path.abspath(expect_path), os.path.abspath(package_root)).replace(os.sep, "/")  # 期望文件的包内路径
        exp_bytes = z.read(rel) if rel in man and rel in names else None  # 从 ZIP 读取
    for p, h in man.items():  # 解压目录中的实际文件
        f = os.path.join(package_root, *p.split("/"))  # 路径
        if not os.path.isfile(f) or sha_file(f) != h:
            problems.append(f"解压文件与获准 ZIP 的清单不符：{p}")  # 不一致
    if exp_bytes is None:
        problems.append("期望文件不在获准 ZIP 的清单中")  # 不一致
        return man, None, problems  # 返回
    if not os.path.isfile(expect_path) or open(expect_path, "rb").read() != exp_bytes:
        problems.append("解压目录中的期望文件与 ZIP 中的不同")  # 不一致
    return man, json.loads(exp_bytes.decode("utf-8")), problems  # 返回


def code_origin_problems(man, package_root, code_hashes):
    """当前执行的代码必须就是包内被核验的那份（R3-F1）：代码目录 = 包根目录下的 code；每个受审代码文件（含控制模板）都在清单中且哈希一致。"""
    problems = []  # 问题
    if os.path.normcase(os.path.realpath(HERE)) != os.path.normcase(os.path.realpath(os.path.join(package_root, "code"))):
        problems.append("正在执行的代码目录不是获准包中的 code 目录")  # 从另一代码目录执行
    for k, h in code_hashes.items():
        mp = os.path.normpath(os.path.join("code", k)).replace(os.sep, "/")  # 包内路径（控制模板为 control_templates/EFF/...）
        if man.get(mp) != h:
            problems.append(f"受审代码文件不在清单中或哈希不符：{mp}")  # 不一致
    return problems  # 返回


def smoke_args(task_id, smoke_dir, cap, workers):
    """门控 3 合成短测试的参数：进程数 = min(3, 获准上限, 本次进程数)，窗口同进程数（R3-F2：短测试也不超出获准资源）。"""
    n = max(1, min(SMOKE_MAX_WORKERS, int(cap), int(workers)))  # 进程数
    return ["--out", smoke_dir, "--synthetic", "--tasks", "T2", "--budget", "4", "2", "--workers", str(n), "--window", str(n),
            "--no-power-guard", "--task-id", task_id + "-gate"]  # 参数


def run(cmd, log):
    """运行子进程，输出以 UTF-8 写入日志（不经控制台编码转换），返回退出码。"""
    with open(log, "wb") as f:  # 日志
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=dict(os.environ, PYTHONIOENCODING="utf-8"))  # 退出码


def main():
    raw = sys.argv[1:]  # 原始参数
    formal = raw[raw.index("--") + 1:] if "--" in raw else []  # 正式训练参数
    ap = argparse.ArgumentParser(description="合并执行包的门控启动器")  # 命令行
    ap.add_argument("--task-id", required=True); ap.add_argument("--expect", required=True); ap.add_argument("--gate-dir", required=True)  # 参数
    ap.add_argument("--package-root", required=True, help="解压后的任务包目录（MANIFEST 中的路径相对于它）")  # 包目录
    ap.add_argument("--package-zip", required=True, help="任务包压缩文件")  # 包
    ap.add_argument("--package-sha256", required=True, help="包外单独给出的包哈希（发送方与接收方各算一次）")  # 包哈希
    ap.add_argument("--no-start", action="store_true", help="只做门控，不启动正式训练（用于自检）")  # 自检用
    a = ap.parse_args(raw[:raw.index("--")] if "--" in raw else raw)  # 解析
    import run_snn as S  # 代码哈希的同一口径
    from snnpipe import config as SC  # SNN 参数
    os.makedirs(a.gate_dir, exist_ok=True)  # 门控目录
    steps, ok = [], True  # 记录
    rec = {"task": a.task_id, "formal_args_sha256": formal_args_sha256(formal)}  # 门控结果中绑定的身份字段

    def record(name, passed, **kw):  # 记一步
        nonlocal ok
        steps.append(dict(step=name, passed=bool(passed), at=time.strftime("%Y-%m-%d %H:%M:%S"), **kw)); ok = ok and bool(passed)  # 记录
        print(("通过：" if passed else "未通过：") + name, flush=True)  # 提示
    exp, man = {}, {}  # 期望值与清单（只从获准 ZIP 读取）
    got = sha_file(a.package_zip) if os.path.isfile(a.package_zip) else None; rec["package_sha256"] = got  # 实算包哈希
    record("门控1：包哈希", got is not None and got == a.package_sha256.lower())  # 与包外给出的哈希一致
    if ok:  # MANIFEST：以获准 ZIP 为锚
        try:
            man, exp, probs = verify_package(a.package_zip, a.package_root, a.expect)  # 核对
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            man, exp, probs = {}, None, [f"包无法读取（{type(exc).__name__}）"]  # 读不出
        exp = exp or {}  # 期望值
        rec["manifest_sha256"] = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest() if man else None  # 绑定（获准清单）
        record("门控1：MANIFEST", man and not probs, problems=probs[:5])  # 判定
    mode = exp.get("mode"); rec["mode"] = mode  # 模式
    if ok: record("门控1：期望文件与模式", mode in MODES and exp.get("task_id") == a.task_id and bool(formal), mode=mode)  # 模式合法、任务号一致、给了正式参数
    code = S.current_code_hashes(); snn_sha = SC.load_params()["_sha256"]; env = env_versions()  # 实测
    rec.update({"code_files_sha256": code, "snn_params_sha256": snn_sha, "env": env})  # 绑定
    if ok:  # 代码来源：正在执行的就是包内被核验的代码
        probs = code_origin_problems(man, a.package_root, code)  # 核对
        record("门控1：代码来源", not probs, problems=probs[:5])  # 判定
    if ok: record("门控1：代码哈希", code == exp.get("code_files_sha256"))  # 代码（含门控、控制、自检脚本与控制模板）
    if ok: record("门控1：SNN 参数哈希", snn_sha == exp.get("snn_params_sha256"))  # 参数
    if ok: record("门控1：环境版本", env == exp.get("env"), env=env)  # 环境
    if ok:  # 获准资源：上限不超过用户批准的规则，正式参数的进程数不超过获准上限
        cap = (exp.get("approved_resources") or {}).get("workers_max")  # 获准上限
        workers = int(arg_value(formal, "--workers", 12))  # 本次进程数（run_snn 默认 12）
        rec["approved_resources"] = {"workers_max": cap}  # 绑定
        record("门控1：获准资源", isinstance(cap, int) and 1 <= cap <= WORKERS_CAP and 1 <= workers <= cap, workers=workers, workers_max=cap)  # 判定
    if ok and mode == "platform_acceptance":  # 首次平台验收只用合成数据
        record("门控1：只用合成数据", "--synthetic" in formal and "--user-approved-real-training" not in formal)  # 判定
    if ok and mode == "formal":  # 真实数据：原始数据哈希与平台验收记录
        raw_root = arg_value(formal, "--raw-root")  # 原始数据目录
        want = exp.get("data_sha256") or {}  # {相对 raw_root 的路径: 哈希}
        bad = [p for p, h in want.items() if not raw_root or not os.path.isfile(os.path.join(raw_root, p)) or sha_file(os.path.join(raw_root, p)) != h]  # 不符
        rec["data_sha256"] = want  # 绑定
        record("门控1：原始数据哈希", raw_root and want and not bad, files=len(want), mismatched=len(bad))  # 判定
        if ok:
            pa = exp.get("platform_acceptance") or {}  # 平台验收记录的引用
            try:
                pr = json.load(open(pa["record_path"], encoding="utf-8"))  # 记录
                good = (sha_file(pa["record_path"]) == pa.get("record_sha256") and pr.get("status") == "pass" and pr.get("env") == env
                        and pr.get("platform_files_sha256") == {f: code.get(f) for f in PLATFORM_FILES})  # 记录通过，且环境与平台公共代码与本次一致
                rec["platform_record_sha256"] = pa.get("record_sha256")  # 绑定
            except (OSError, ValueError, KeyError, TypeError):
                good = False  # 缺失或不可读
            record("门控1：平台验收记录", good)  # 判定
    if ok:  # 门控 2：单元自检
        log = os.path.join(a.gate_dir, "gate_unit.log")  # 日志
        rc = run([sys.executable, os.path.join(HERE, "selfcheck_snn.py")], log)  # 运行
        record("门控2：单元自检", rc == 0 and last_line(log) == UNIT_LAST, exit_code=rc, last_line=last_line(log))  # 判定
    if ok:  # 门控 3：合成数据短测试（全部结构、T2、4 轮，进程数在获准资源内；独立的控制目录，不受本项目暂停开关影响也不影响它）
        smoke = os.path.join(a.gate_dir, "gate_smoke")  # 输出
        if os.path.exists(smoke):
            import shutil; shutil.rmtree(smoke)  # 门控重跑时清掉上次的短测试
        log = os.path.join(a.gate_dir, "gate_smoke.log")  # 日志
        envx = dict(os.environ, PYTHONIOENCODING="utf-8", SNN_CONTROL_DIR=os.path.join(a.gate_dir, "control_smoke"))  # 独立控制目录
        sargs = smoke_args(a.task_id, smoke, rec["approved_resources"]["workers_max"], arg_value(formal, "--workers", 12))  # 在获准资源内
        with open(log, "wb") as f:
            rc = subprocess.call([sys.executable, os.path.join(HERE, "run_snn.py")] + sargs, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=envx)  # 运行
        record("门控3：合成数据短测试", rc == 0 and os.path.exists(os.path.join(smoke, "run_info.json")), exit_code=rc, workers=int(arg_value(sargs, "--workers")))  # 判定
    passed = ok and mode in MODES and [s["step"] for s in steps if s["passed"]] == REQUIRED_STEPS[mode]  # 必需步骤全部通过、顺序一致、没有缺步
    result = dict(rec, status="pass" if passed else "fail", steps=steps, at=time.strftime("%Y-%m-%d %H:%M:%S"))  # 门控结果
    gpath = os.path.join(a.gate_dir, "gate_result.json")  # 路径
    from snnpipe import runtime as RT  # 落盘写入
    RT.write_durable(gpath, json.dumps(result, ensure_ascii=False, indent=1))  # 写出
    if not passed:
        print("门控未通过：不启动正式训练。", flush=True); sys.exit(1)  # 失败：绝不调用正式入口
    if a.no_start:
        print("门控通过（--no-start：不启动正式训练）。", flush=True); sys.exit(0)  # 自检用
    rc = subprocess.call([sys.executable, os.path.join(HERE, "snn_control.py"), "start", "--task-id", a.task_id, "--approved-workers", str(rec["approved_resources"]["workers_max"]),
                          "--"] + formal + ["--gate-result", gpath], cwd=HERE)  # 门控通过才启动
    sys.exit(rc)  # 退出码


if __name__ == "__main__":
    main()  # 入口
