"""效能分析项目（EFF）在训练机上的控制脚本（训练平台选择协议 v1.1 + v1.2 修订：各项目独立控制；snn-0.2.1 按 SNN-PLAT-01 审核 R1、R2、R4 修订）。
只作用于本项目：只读写 <项目根目录>\\control\\EFF\\ 下的暂停标志、确认、实例登记与任务登记，只结束经核验（进程号 + 启动时间）属于本项目任务的进程。
用法（在 researcher 账户中）：
  python snn_control.py start --task-id 任务号 --approved-workers N -- <run_snn.py 的参数>   启动并登记（后台独立运行，关闭终端或 DSH 不受影响）
  python snn_control.py pause            暂停：300 秒内全部进程停止计算（超过 240 秒未全部确认则结束本项目进程树并核验）
  python snn_control.py resume           继续
  python snn_control.py pause-exit       暂停并退出（释放内存；之后用 restart 续跑）
  python snn_control.py status           查看进度
  python snn_control.py restart          断电或退出后续跑（逐个核对后才启动）
  python snn_control.py cancel --task-id 任务号   取消一个没有在运行的任务（之后 restart 不再启动它）
退出码：0 成功；1 失败（例如暂停失败、启动失败）；2 拒绝（条件不满足）。"""
import argparse  # 命令行
import json  # 读写
import os  # 路径
import subprocess  # 启动进程
import sys  # 退出
import time  # 计时

HERE = os.path.dirname(os.path.abspath(__file__))  # 代码目录
sys.path.insert(0, HERE)  # 导入本项目包
from snnpipe import runtime as RT  # 控制目录、暂停标志、锁、落盘写入、进程核验

ACK_WAIT = min(240, int(os.environ.get("SNN_ACK_WAIT_SECONDS", "240")))  # 等待全部确认的上限（秒）；环境变量只能调短（供自检模拟超时），不能超过 240
TOTAL_LIMIT = 300  # 从放下暂停标志到全部停止计算的总上限（秒）
START_WAIT = int(os.environ.get("SNN_START_WAIT_SECONDS", "180"))  # 启动后等待新实例取得独占锁的上限（秒；自检可调短）
WORKERS_CAP = 16  # 用户批准的资源规则：SNN 只用 CPU，最多 16 个进程（与 snn_gate.WORKERS_CAP 相同）
RESTARTABLE = ("starting", "running", "stopped")  # restart 会续跑的登记状态；completed、cancelled、failed 不续跑（failed 须项目主管处理）


def cdir():
    """本项目控制目录。"""
    d = RT.control_dir(); os.makedirs(d, exist_ok=True)  # 建立
    return d  # 返回


def registry_path():
    """本项目任务登记表。"""
    return os.path.join(cdir(), "running_tasks.json")  # 返回


def load_registry():
    """读任务登记表（不可读时报错停止，不当作空表）。"""
    p = registry_path()  # 路径
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"tasks": []}  # 返回


class registry_txn:
    """登记表的短事务（SNN-PLAT-01 复核 R4-F1）：全部读—改—写与追加都在 REGISTRY.lock 内完成，持锁只有几毫秒，
    暂停也用它而不会等待启动类命令的长互斥（不影响 300 秒上限）。用法：with registry_txn() as reg: 改 reg；退出时写出。"""

    def __enter__(self):
        deadline = time.time() + 30  # 最多等 30 秒（正常只需毫秒）
        while True:
            try:
                self.lock = RT.RunLock(cdir(), "REGISTRY.lock").acquire("registry"); break  # 取得
            except RuntimeError:
                if time.time() > deadline:
                    raise RuntimeError("登记表事务锁长时间被占用")  # 放弃
                time.sleep(0.05)  # 稍后再试
        self.reg = load_registry()  # 在锁内读最新登记
        return self.reg  # 交给调用方修改

    def __exit__(self, et, ev, tb):
        try:
            if et is None:
                RT.write_durable(registry_path(), json.dumps(self.reg, ensure_ascii=False, indent=1))  # 在锁内写出
        finally:
            self.lock.release()  # 释放
        return False  # 不吞异常


def update_task(task_id, expect_instance=None, **fields):
    """在事务内更新单个任务的登记。给出 expect_instance 时，只有任务的当前实例仍是它才更新（防止旧实例的状态覆盖新实例）。
    返回更新后的任务；因实例不符而未更新时返回 None。"""
    with registry_txn() as reg:
        task = next(t for t in reg["tasks"] if t["task"] == task_id)  # 该任务
        if expect_instance is not None and task.get("current_instance") != expect_instance:
            return None  # 已换成新实例：不覆盖
        task.update(fields, updated=time.strftime("%Y-%m-%d %H:%M:%S"))  # 更新
        return dict(task)  # 返回


def say(msg):
    """输出一行（带时间）。"""
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)  # 打印


def arg_value(argv, key, default=None):
    """从参数列表取某个键的值。"""
    return argv[argv.index(key) + 1] if key in argv and argv.index(key) + 1 < len(argv) else default  # 返回


# ---------------------------------------------------------------- 进程核验（R1、R2）
def task_procs(task):
    """某任务的全部受管进程：启动器进程、该任务历次实例登记的进程（调度、工作），以及它们当前的全部子孙进程（含尚未登记的、正在初始化的工作进程）。
    返回 (kill_set, must_ack, problems, holder)：
      kill_set  {进程号: Process}，暂停超时或退出时要结束并核验的全部进程；
      must_ack  {进程号: (实例, Process)}，必须为本次请求写确认的进程：锁的实际持有者（真正的调度进程）+ 登记的进程 + 调度进程的 python 叶子子孙；
      problems  无法核验的情况（登记损坏或不可读、无权查询、锁被占用但持有者无法核验）。有问题时调用方不得报"全部暂停"；
      holder    (实例, Process)：按锁旁信息文件核验过的锁持有者（进程号、启动时间、实例）；锁未被占用或无法核验时为 None。"""
    import psutil  # 进程
    kill, ack, problems, holder = {}, {}, [], None  # 结果

    def add_leaves(inst, pr):  # 某调度进程的 python 叶子子孙（真正计算的工作进程，含尚未登记的）都必须确认
        try:
            for ch in pr.children(recursive=True):
                if not ch.children() and ch.name().lower().startswith("python"):
                    ack.setdefault(ch.pid, (inst, ch))  # 必须确认（控制台宿主 conhost 等不参与计算，只在结束范围内）
        except psutil.NoSuchProcess:
            pass  # 刚退出
        except psutil.AccessDenied:
            problems.append(f"无权查询进程 {pr.pid} 的子进程")  # 记录
    if RT.lock_is_held(task["out"]):  # 锁的实际持有者就是真正的调度进程（SNN-PLAT-01 复核 R1-F1）：不能用同实例其他进程的确认代替
        try:
            info = json.load(open(os.path.join(task["out"], "RUNNING.lock.info.json"), encoding="utf-8"))  # 持有者自己在取锁后写的信息
            pr = RT.verify_proc(info)  # 核验进程号与启动时间
            if pr is None:
                problems.append("锁被占用，但锁信息中的进程已不存在或启动时间不符")  # 无法核验
            else:
                holder = (info["instance"], pr); kill[pr.pid] = pr; ack[pr.pid] = holder; add_leaves(info["instance"], pr)  # 必须确认并在结束范围内
        except (OSError, ValueError, KeyError, RT.Unverifiable) as exc:
            problems.append(f"锁被占用，但持有者无法核验（{type(exc).__name__}）")  # 无法核验
    launch = task.get("launch")  # 控制脚本启动的进程（Windows 虚拟环境下是 python 转发进程，真正的调度进程是它的子进程）
    if launch:
        try:
            pr = RT.verify_proc(launch)  # 核验
            if pr is not None:
                kill[pr.pid] = pr  # 加入
        except RT.Unverifiable as exc:
            problems.append(str(exc))  # 记录
    for inst in task.get("instances", []):  # 历次实例（遗留工作进程也在这里）
        try:
            recs = RT.instance_records(inst, cdir())  # 登记
        except RT.Unverifiable as exc:
            problems.append(str(exc)); continue  # 记录
        for _, rec in recs:
            try:
                pr = RT.verify_proc(rec)  # 核验
            except RT.Unverifiable as exc:
                problems.append(str(exc)); continue  # 记录
            if pr is None:
                continue  # 已退出
            kill[pr.pid] = pr; ack[pr.pid] = (inst, pr)  # 登记的存活进程都要确认
            if rec.get("role") == "scheduler":
                add_leaves(inst, pr)  # 登记的调度进程的工作进程
    for pr in list(kill.values()):  # 全部子孙都在结束范围内
        try:
            for ch in pr.children(recursive=True):
                kill.setdefault(ch.pid, ch)  # 加入
        except psutil.NoSuchProcess:
            pass  # 已退出
        except psutil.AccessDenied:
            problems.append(f"无权查询进程 {pr.pid} 的子进程")  # 记录
    return kill, ack, problems, holder  # 返回


def current_instance(task):
    """锁旁信息文件中的当前实例标识（锁被占用时）；没有或不可读返回 None。"""
    try:
        return json.load(open(os.path.join(task["out"], "RUNNING.lock.info.json"), encoding="utf-8"))["instance"]  # 实例
    except (OSError, ValueError, KeyError):
        return None  # 没有或不可读


def acked(inst, request, pr):
    """某进程是否已为本次请求、本实例写了确认。"""
    p = os.path.join(cdir(), "ack", f"{inst}_{pr.pid}.json")  # 确认文件
    try:
        a = json.load(open(p, encoding="utf-8"))  # 内容
    except (OSError, ValueError):
        return False  # 没有或不可读
    try:
        return a.get("request") == request and a.get("instance") == inst and abs(a.get("create_time", -1) - pr.create_time()) < 1e-3  # 三者都匹配才算
    except Exception:
        return False  # 进程已退出等


def instance_procs(inst):
    """（自检用）实例登记的存活进程 [(角色, Process)]。"""
    out = []  # 结果
    for _, rec in RT.instance_records(inst, cdir()):
        pr = RT.verify_proc(rec)  # 核验
        if pr is not None:
            out.append((rec.get("role"), pr))  # 加入
    return out  # 返回


def kill_tree(procs, deadline):
    """结束已核验属于本任务的进程（含其子进程），并在 deadline 之前核验全部已停止。procs 为 [(角色, Process)]。返回是否成功。"""
    import psutil  # 进程
    targets = {}  # 进程号 → 进程
    for _, pr in procs:
        try:
            targets[pr.pid] = pr  # 本身
            for ch in pr.children(recursive=True):
                targets[ch.pid] = ch  # 子进程
        except psutil.NoSuchProcess:
            continue  # 已退出
    for pr in targets.values():
        try:
            pr.kill()  # 结束
        except psutil.NoSuchProcess:
            pass  # 已退出
        except psutil.AccessDenied:
            say(f"无权结束进程 {pr.pid}")  # 记录
    gone, alive = psutil.wait_procs(list(targets.values()), timeout=max(0.0, deadline - time.time()))  # 等待
    return not alive  # 全部停止才算成功


def task_active(task):
    """任务是否还有受管进程（锁被占用，或有任何已核验的存活进程）。返回 (是否活动, 无法核验的问题)。"""
    kill, _, problems, _ = task_procs(task)  # 进程
    return RT.lock_is_held(task["out"]) or bool(kill), problems  # 返回


# ---------------------------------------------------------------- 暂停（R1、R2）
def pause_task(task, req, t0, exit_after):
    """暂停一个任务：等它全部受管进程确认；锁被占用但找不到可核验的调度进程、登记不可核验、或 240 秒内未全部确认时，
    结束并核验它的全部受管进程；调度进程已退出、只剩遗留工作进程时，直接结束并核验。返回 (是否成功, 新状态或 None)。"""
    while True:  # 等待确认
        locked = RT.lock_is_held(task["out"]); kill, ack, problems, holder = task_procs(task)  # 现状
        if not locked and not kill and not problems:
            return True, None  # 没有在运行
        if not locked and kill:  # 调度进程已退出（锁已释放），仍有遗留进程：直接清理
            say(f"任务 {task['task']}：调度进程已退出，清理 {len(kill)} 个遗留进程……")  # 提示
            break  # 去结束
        complete = locked and holder is not None and not problems and holder[1].pid in ack and all(acked(inst, req, pr) for inst, pr in ack.values())  # 锁持有者已核验且自己确认、登记可核验、全部确认
        if complete:
            say(f"任务 {task['task']}：{len(ack)} 个进程全部确认暂停，用时 {time.time() - t0:.0f} 秒")  # 成功
            if not exit_after:
                return True, None  # 暂停（进程保留、不计算）
            break  # 暂停并退出：去结束
        if time.time() - t0 >= ACK_WAIT:  # 超时（包括建缓存、汇总阶段不在安全点上，以及登记缺失或不可核验）
            why = ("无法核验：" + problems[0]) if problems else "240 秒内未全部确认"  # 原因
            say(f"任务 {task['task']}：{why}，结束该任务的全部受管进程……")  # 提示
            break  # 去结束
        time.sleep(2)  # 再查
    kill, _, problems, _ = task_procs(task)  # 最新的结束范围
    ok = kill_tree([("p", pr) for pr in kill.values()], t0 + TOTAL_LIMIT + (60 if exit_after else 0))  # 结束并核验
    ok = ok and not RT.lock_is_held(task["out"])  # 锁也必须已释放（证明锁的持有者已停止）
    problems2 = task_procs(task)[2]  # 结束后再核一次
    if ok and not problems2:
        say(f"任务 {task['task']}：进程已全部停止（用时 {time.time() - t0:.0f} 秒），之后用 restart 从已提交的部分续跑")  # 成功
        return True, "stopped"  # 已停止
    say(f"任务 {task['task']}：暂停失败——300 秒内未能核验全部进程停止" + ("（存在无法核验的登记）" if problems2 else "") + "，请立即报告")  # 失败
    return False, None  # 失败


def cmd_pause(exit_after=False):
    """暂停：放下带新请求标识的标志；逐个任务等待确认或结束并核验。"""
    t0 = time.time()  # 起点
    req = RT.new_instance_id()  # 新的请求标识
    RT.write_durable(os.path.join(cdir(), "PAUSE"), json.dumps({"request": req, "at": time.strftime("%Y-%m-%d %H:%M:%S")}))  # 放下标志
    say(f"已放下暂停标志（请求 {req}），等待本项目全部进程确认……")  # 提示
    ok_all = True  # 结论
    for task in load_registry()["tasks"]:  # 逐个本项目任务
        ok, new_status = pause_task(task, req, t0, exit_after)  # 暂停该任务
        ok_all = ok_all and ok  # 汇总
        if new_status and task.get("status") in RESTARTABLE:
            update_task(task["task"], expect_instance=task.get("current_instance"), status=new_status)  # 登记（只在当前实例仍是暂停开始时的那个时更新）
    if exit_after and ok_all:  # 退出后撤下标志，便于以后续跑
        try:
            os.remove(os.path.join(cdir(), "PAUSE"))  # 撤下
        except FileNotFoundError:
            pass  # 已没有
    say("暂停完成" if ok_all else "暂停失败")  # 结论
    return 0 if ok_all else 1  # 退出码


def cmd_resume():
    """继续：撤下本项目暂停标志。"""
    try:
        os.remove(os.path.join(cdir(), "PAUSE")); say("已撤下暂停标志，训练继续")  # 撤下
    except FileNotFoundError:
        say("当前没有暂停")  # 提示
    return 0  # 成功


# ---------------------------------------------------------------- 启动与续跑（R4）
def launch(argv, log_path):
    """以独立进程启动 run_snn.py（关闭终端或 DSH 不受影响），输出写入日志。
    Windows：新的隐藏控制台 + 新进程组，并尽量脱离所属作业对象（不允许脱离时退回普通独立进程）；Linux：新会话。
    不用 DETACHED_PROCESS：那样调度进程没有控制台，它的每个工作进程都会各弹出一个控制台窗口，家人关掉窗口就会结束训练进程。
    隐藏控制台由工作进程继承，不弹窗口。"""
    cmd = [sys.executable, os.path.join(HERE, "run_snn.py")] + argv  # 命令
    log = open(log_path, "ab")  # 日志
    env = dict(os.environ, PYTHONIOENCODING="utf-8")  # 编码
    common = dict(stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=HERE, env=env)  # 共同参数
    if not sys.platform.startswith("win"):
        return subprocess.Popen(cmd, start_new_session=True, **common)  # Linux
    base = 0x00000200 | 0x08000000  # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW（新的隐藏控制台，工作进程继承）
    try:
        return subprocess.Popen(cmd, creationflags=base | 0x01000000, **common)  # 加 CREATE_BREAKAWAY_FROM_JOB
    except OSError:
        return subprocess.Popen(cmd, creationflags=base, **common)  # 不允许脱离作业对象时


def control_mutex(wait=600):
    """本项目控制脚本之间的互斥（start、restart、cancel 用）：同时双击时第二个等第一个做完再核对，不会两个都启动。
    用操作系统文件锁，脚本退出即释放。等待超过 wait 秒则放弃。"""
    deadline = time.time() + wait  # 截止
    while True:
        try:
            return RT.RunLock(cdir(), "CONTROL.lock").acquire("control")  # 取得
        except RuntimeError:
            if time.time() > deadline:
                raise RuntimeError("另一个控制脚本长时间未结束")  # 放弃
            time.sleep(1)  # 稍后再试


def wait_started(pr, out):
    """等新实例取得独占锁，并核对锁的持有者就是本次启动的进程（或其子进程）。返回 (是否成功, 实例标识或失败原因)。"""
    import psutil  # 进程
    deadline = time.time() + START_WAIT  # 截止
    while time.time() < deadline:
        if pr.poll() is not None:
            return False, f"启动进程已退出（退出码 {pr.returncode}），见日志"  # 立即失败（例如被拒绝）
        if RT.lock_is_held(out):
            try:
                info = json.load(open(os.path.join(out, "RUNNING.lock.info.json"), encoding="utf-8"))  # 锁持有者
                holder = psutil.Process(int(info["pid"]))  # 进程
                ours = holder.pid == pr.pid or pr.pid in [p.pid for p in holder.parents()]  # 本次启动的进程或其子进程
                if ours and abs(holder.create_time() - float(info["create_time"])) < 1e-3:
                    return True, info["instance"]  # 成功
                if not ours:
                    return False, "输出目录被另一个进程占用"  # 失败
            except (OSError, ValueError, KeyError, psutil.Error):
                pass  # 信息文件可能正在写入：再等
        time.sleep(1)  # 等待
    return False, f"启动超时（{START_WAIT} 秒内未取得独占锁）"  # 超时


def start_instance(task_id, argv, log):
    """启动一次并如实登记：starting → running（核对锁持有者属于本次启动）或 failed（退出、超时则结束仍存活的启动进程）。返回是否成功。"""
    import psutil  # 进程
    pr = launch(argv, log)  # 启动
    try:
        ct = psutil.Process(pr.pid).create_time()  # 启动时间
    except psutil.NoSuchProcess:
        ct = None  # 已立即退出
    update_task(task_id, status="starting", launch={"pid": pr.pid, "create_time": ct} if ct else None)  # 登记启动器进程（暂停时可核验）
    ok, what = wait_started(pr, os.path.abspath(arg_value(argv, "--out")))  # 等待
    if ok:
        with registry_txn() as reg:  # 在事务内追加实例（不会被并发更新覆盖）
            task = next(t for t in reg["tasks"] if t["task"] == task_id)  # 最新登记
            task.update(status="running", current_instance=what, instances=task.get("instances", []) + [what], updated=time.strftime("%Y-%m-%d %H:%M:%S"))  # 登记
        return True  # 成功
    if pr.poll() is None:  # 超时或占用：结束本次启动的进程树并核验
        kill_tree([("launcher", psutil.Process(pr.pid))], time.time() + 60)  # 结束
    update_task(task_id, status="failed", failure=what)  # 如实登记失败
    say(f"任务 {task_id} 启动失败：{what}")  # 提示
    return False  # 失败


def resources_ok(task):
    """获准资源核对：获准上限在用户批准的规则内，本次进程数不超过获准上限。"""
    cap = (task.get("approved_resources") or {}).get("workers_max")  # 上限
    workers = int(arg_value(task["argv"], "--workers", 12))  # 进程数
    return isinstance(cap, int) and 1 <= cap <= WORKERS_CAP and 1 <= workers <= cap  # 判定


def run_identity_sha(out):
    """输出目录中的运行身份哈希（还没写出时为 None）。"""
    try:
        return json.load(open(os.path.join(out, "run_identity.json"), encoding="utf-8"))["identity_sha256"]  # 返回
    except (OSError, ValueError, KeyError):
        return None  # 没有


def gate_sha(argv):
    """门控结果文件的哈希（没有门控结果时为 None）。"""
    import snn_gate as G  # 同一口径
    p = arg_value(argv, "--gate-result")  # 路径
    return G.sha_file(p) if p and os.path.isfile(p) else None  # 返回


def cmd_start(task_id, argv, approved_workers):
    """启动并登记一个任务（登记字段：任务号、执行身份、当前实例、输出目录、续跑命令、获准资源、状态）。"""
    if os.path.exists(os.path.join(cdir(), "PAUSE")):
        say("本项目处于暂停状态，先运行 resume 再启动"); return 2  # 拒绝
    if "--out" not in argv:
        say("缺少 --out"); return 2  # 拒绝
    out = os.path.abspath(arg_value(argv, "--out"))  # 输出目录
    argv = [a for a in argv if a != "--resume"] + ["--task-id", task_id]  # 首次启动
    task = {"task": task_id, "out": out, "argv": argv, "log": out + ".log", "approved_resources": {"workers_max": approved_workers},
            "execution_identity": {"gate_result_sha256": gate_sha(argv), "run_identity_sha256": None}, "instances": [], "current_instance": None,
            "status": "starting", "started": time.strftime("%Y-%m-%d %H:%M:%S")}  # 登记内容
    if not resources_ok(task):
        say(f"进程数或获准上限超出用户批准的资源规则（每个任务最多 {WORKERS_CAP} 个进程，且不超过获准上限）"); return 2  # 拒绝
    with registry_txn() as reg:  # 核对与追加在同一事务内
        if any(t["task"] == task_id for t in reg["tasks"]):
            say("该任务号已登记；续跑请用 restart"); return 2  # 拒绝（不写出：return 在 with 内，事务照常写回未改动的登记）
        if any(os.path.normcase(t["out"]) == os.path.normcase(out) for t in reg["tasks"]) or RT.lock_is_held(out):
            say("该输出目录已有登记任务或运行实例"); return 2  # 拒绝
        reg["tasks"].append(task)  # 登记
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)  # 上级目录
    if not start_instance(task_id, argv, task["log"]):
        return 1  # 启动失败
    say(f"已启动任务 {task_id}，日志 {task['log']}")  # 提示
    return 0  # 成功


def cmd_restart():
    """断电或退出后续跑：逐个核对——已完成、已取消、失败的不启动；仍有受管进程（锁被占用）的不启动；只剩遗留进程的先清理并核验；
    获准资源、门控结果与运行身份须与登记一致；其余以 --resume 启动并核对启动成功。运行身份能否续跑由 run_snn.py 再核对。"""
    if os.path.exists(os.path.join(cdir(), "PAUSE")):
        say("本项目处于暂停状态，先运行 resume"); return 2  # 拒绝
    started = failed = 0  # 计数
    for task in load_registry()["tasks"]:
        tid = task["task"]  # 任务号
        prog = os.path.join(task["out"], "progress.json")  # 进度
        try:
            st = json.load(open(prog, encoding="utf-8")).get("status") if os.path.exists(prog) else None  # 进度状态
        except (OSError, ValueError):
            st = None  # 不可读
        if st == "completed" or task.get("status") == "completed":
            say(f"任务 {tid} 已完成，不启动"); update_task(tid, status="completed"); continue  # 跳过
        if task.get("status") not in RESTARTABLE:
            say(f"任务 {tid} 状态为 {task.get('status')}，不续跑" + ("（失败须项目主管处理）" if task.get("status") == "failed" else "")); continue  # 跳过
        if RT.lock_is_held(task["out"]):
            say(f"任务 {tid} 已有实例在运行，不启动第二份"); continue  # 跳过
        kill, _, problems, _ = task_procs(task)  # 遗留进程
        if problems:
            say(f"任务 {tid} 的登记无法核验（{problems[0]}），不续跑，请报告"); failed += 1; continue  # 安全失败
        if kill:  # 调度进程已退出、仍有遗留工作进程：先清理并核验
            say(f"任务 {tid}：清理 {len(kill)} 个遗留进程……")  # 提示
            if not kill_tree([("p", pr) for pr in kill.values()], time.time() + 60) or task_procs(task)[0]:
                say(f"任务 {tid}：遗留进程未能全部停止，不续跑，请报告"); failed += 1; continue  # 不重叠运行
        if not resources_ok(task):
            say(f"任务 {tid} 超出获准资源，不续跑"); failed += 1; continue  # 拒绝
        ident = task.get("execution_identity") or {}  # 登记的执行身份
        if ident.get("gate_result_sha256") != gate_sha(task["argv"]):
            say(f"任务 {tid} 的门控结果与登记不一致，不续跑"); failed += 1; continue  # 拒绝
        rid = run_identity_sha(task["out"])  # 当前运行身份
        if ident.get("run_identity_sha256") and rid != ident["run_identity_sha256"]:
            say(f"任务 {tid} 的运行身份与登记不一致，不续跑"); failed += 1; continue  # 拒绝
        if rid and not ident.get("run_identity_sha256"):
            update_task(tid, execution_identity=dict(ident, run_identity_sha256=rid))  # 首次记录运行身份
        argv = [a for a in task["argv"] if a != "--resume"] + ["--resume"]  # 续跑
        if start_instance(tid, argv, task["log"]):
            started += 1; say(f"任务 {tid} 已续跑")  # 成功
        else:
            failed += 1  # 失败
    say(f"共续跑 {started} 个任务" + (f"，{failed} 个未能续跑" if failed else ""))  # 结论
    return 1 if failed else 0  # 退出码


def cmd_cancel(task_id):
    """取消一个任务：仍有受管进程时拒绝（先 pause-exit）；取消后 restart 不再启动它。"""
    reg = load_registry()  # 登记
    task = next((t for t in reg["tasks"] if t["task"] == task_id), None)  # 该任务
    if task is None:
        say("没有这个任务号"); return 2  # 拒绝
    active, problems = task_active(task)  # 是否在运行
    if active or problems:
        say("任务仍有进程在运行或登记无法核验，先运行 pause-exit"); return 2  # 拒绝
    update_task(task_id, status="cancelled"); say(f"任务 {task_id} 已取消")  # 登记
    return 0  # 成功


def cmd_status():
    """查看本项目各任务的进度（只读进度文件与登记，不读数据）。"""
    reg = load_registry()  # 登记
    say("本项目" + ("处于暂停状态" if os.path.exists(os.path.join(cdir(), "PAUSE")) else "未暂停"))  # 暂停状态
    for task in reg["tasks"]:
        prog = os.path.join(task["out"], "progress.json")  # 进度
        try:
            p = json.load(open(prog, encoding="utf-8")) if os.path.exists(prog) else {}  # 内容
        except (OSError, ValueError):
            p = {}  # 不可读
        alive = RT.lock_is_held(task["out"])  # 是否在运行
        say(f"任务 {task['task']}：{'运行中' if alive else '未运行'}；登记状态 {task.get('status')}；进度状态 {p.get('status', '无进度文件')}；折 {p.get('folds_done', '?')}/{p.get('folds_total', '?')}；"
            f"已提交拟合 {p.get('fit_units_committed', '?')}；预计剩余 {p.get('eta', 'NA')}；更新于 {p.get('updated', '?')}"
            + (f"；错误类别 {p.get('error_type')}（码 {p.get('error_code')}）" if p.get("error_type") else ""))  # 摘要
    return 0  # 成功


def main():
    raw = sys.argv[1:]  # 原始参数
    rest = raw[raw.index("--") + 1:] if "--" in raw else []  # "--" 之后的参数原样交给 run_snn.py
    mine = raw[:raw.index("--")] if "--" in raw else raw  # 本脚本自己的参数
    ap = argparse.ArgumentParser(description="效能分析项目（EFF）训练机控制脚本")  # 命令行
    ap.add_argument("command", choices=["start", "pause", "resume", "pause-exit", "status", "restart", "cancel"])  # 子命令
    ap.add_argument("--task-id", default=None)  # 任务号（start、cancel 用）
    ap.add_argument("--approved-workers", type=int, default=None)  # 获准进程数上限（start 用）
    a = ap.parse_args(mine)  # 解析
    if a.command in ("start", "restart", "cancel"):
        mutex = control_mutex()  # 启动类命令互斥（暂停类不等待，保证 300 秒上限）；脚本退出时系统释放
    if a.command == "start":
        if not a.task_id or a.approved_workers is None:
            say("start 需要 --task-id 与 --approved-workers"); sys.exit(2)  # 拒绝
        sys.exit(cmd_start(a.task_id, rest, a.approved_workers))  # 启动
    if a.command == "cancel":
        if not a.task_id:
            say("cancel 需要 --task-id"); sys.exit(2)  # 拒绝
        sys.exit(cmd_cancel(a.task_id))  # 取消
    sys.exit({"pause": lambda: cmd_pause(False), "pause-exit": lambda: cmd_pause(True), "resume": cmd_resume, "status": cmd_status, "restart": cmd_restart}[a.command]())  # 执行


if __name__ == "__main__":
    main()  # 入口
