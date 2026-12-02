"""平台适配（训练平台选择协议 v1.1/v1.2 §5.6）：路径可迁移、独占运行锁、防睡眠、本项目的暂停开关与确认、进度文件。
设计原则：不改动已审核的数值代码；平台相关的差别（路径、文件锁、防睡眠）都集中在这里，同一份代码可以在本机、训练机、云端运行。"""
import json  # 读写 JSON
import os  # 路径与进程号
import sys  # 平台判断
import time  # 时间戳
import uuid  # 运行实例标识

BS = chr(92)  # 反斜杠（避免转义问题）
OLD_ROOT = "D:" + BS + "EEG_fNIRS_Efficiency_Project"  # 前两阶段已审核模块中写死的项目根目录（Windows 写法）
PROJECT_CODE = "EFF"  # 本项目代号（协议 v1.2：控制目录为 control\EFF）
ENV_ROOT = "SNN_PROJECT_ROOT"  # 环境变量：项目根目录（工作进程继承）
ENV_RAW = "SNN_RAW_ROOT"  # 环境变量：原始数据目录（可选）
ENV_CONTROL = "SNN_CONTROL_DIR"  # 环境变量：本项目控制目录
ENV_INSTANCE = "SNN_INSTANCE_ID"  # 环境变量：当前运行实例标识


def default_project_root():
    """默认项目根目录 = 代码目录（code）的上一级。"""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # snnpipe → code → 根目录


def _swap(s, new_root):
    """把以旧根目录开头的路径字符串换成新根目录；其他字符串原样返回。"""
    if isinstance(s, str) and s.startswith(OLD_ROOT):  # 旧路径
        return os.path.join(new_root, *[x for x in s[len(OLD_ROOT):].split(BS) if x])  # 换前缀，并按当前平台的分隔符拼接
    return s  # 原样


def relocate(project_root=None, raw_root=None):
    """把 mlpipe、dlpipe、snnpipe 中写死的旧根目录换成 project_root（模块常量与函数默认参数都换），并可指定原始数据目录。
    只在运行时替换，不改文件；参数文件内容与哈希核对照旧。返回实际使用的 (project_root, raw_root)。"""
    root = os.path.abspath(project_root or os.environ.get(ENV_ROOT) or default_project_root())  # 新根目录
    raw = raw_root or os.environ.get(ENV_RAW) or None  # 原始数据目录（没给就用参数文件里的）
    os.environ[ENV_ROOT] = root  # 写进环境变量，派生的工作进程继承
    if raw:
        os.environ[ENV_RAW] = os.path.abspath(raw)  # 同上
    import mlpipe.params, mlpipe.structures, mlpipe.data_io  # 第一阶段：参数、结构清单、通道映射
    import dlpipe.config  # 第二阶段：DL-01、A1、S1
    from . import config as SC  # 第三阶段
    mods = [m for n, m in list(sys.modules.items()) if n.split(".")[0] in ("mlpipe", "dlpipe", "snnpipe") and m is not None
            and n != __name__]  # 已载入的相关模块（不含本模块，本模块的 OLD_ROOT 常量必须保持不变）
    for m in mods:  # 逐个模块
        for k, v in list(vars(m).items()):  # 模块常量
            if isinstance(v, str) and v.startswith(OLD_ROOT):
                setattr(m, k, _swap(v, root))  # 换掉
            elif callable(v) and getattr(v, "__module__", None) == m.__name__ and getattr(v, "__defaults__", None):  # 本模块定义的函数的默认参数
                v.__defaults__ = tuple(_swap(d, root) for d in v.__defaults__)  # 换掉
    if raw and not getattr(mlpipe.params.load_params, "_raw_wrapped", False):  # 原始数据目录：包装参数读取，只改内存中的 raw_root
        orig = mlpipe.params.load_params  # 原函数

        def load_params(*a, **k):
            p = orig(*a, **k)  # 照常读取并核对哈希
            p["data"]["raw_root"] = os.environ[ENV_RAW]  # 运行时指定的原始数据目录
            return p  # 返回
        load_params._raw_wrapped = True  # 标记
        load_params.__defaults__ = orig.__defaults__  # 保留默认参数
        mlpipe.params.load_params = load_params  # 替换
    return root, os.environ.get(ENV_RAW)  # 返回


def control_dir(project_root=None):
    """本项目的控制目录：<项目根目录>\\control\\EFF（可由环境变量覆盖）。"""
    return os.environ.get(ENV_CONTROL) or os.path.join(project_root or os.environ.get(ENV_ROOT) or default_project_root(), "control", PROJECT_CODE)  # 返回


# ---------------------------------------------------------------- 原子写入与落盘
def write_durable(path, data):
    """持久化写文件：写临时文件 → flush → fsync → 原子替换。data 为 bytes 或 str。"""
    tmp = f"{path}.{os.getpid()}.part"  # 临时文件（按进程号区分，两个进程同时写同一文件时互不冲突）
    with open(tmp, "wb") as f:  # 写入
        f.write(data.encode("utf-8") if isinstance(data, str) else data)  # 内容
        f.flush()  # 刷新缓冲
        os.fsync(f.fileno())  # 落盘
    os.replace(tmp, path)  # 原子替换


def fsync_file(path):
    """对已存在的文件执行落盘。"""
    with open(path, "rb+") as f:  # 以读写方式打开（Windows 上 fsync 需要可写句柄）
        os.fsync(f.fileno())  # 落盘


# ---------------------------------------------------------------- 独占运行锁（操作系统级，进程退出即自动释放）
class RunLock:
    """同一输出目录同一时间只能有一个运行实例。用操作系统文件锁原子取得（Windows：msvcrt.locking；Linux：fcntl.flock），
    不做"先检查再创建"；进程退出（含被强杀）时由系统释放，所以不需要按心跳判断遗留锁。"""

    def __init__(self, out_dir, name="RUNNING.lock"):
        self.path = os.path.join(out_dir, name)  # 锁文件（控制脚本之间互斥时用另一个文件名）
        self.fh = None  # 句柄

    def acquire(self, instance_id):
        """取得锁；已被占用则抛出 RuntimeError。成功后在锁文件中写入实例标识、进程号、启动时间（仅供诊断）。"""
        os.makedirs(os.path.dirname(self.path), exist_ok=True)  # 目录
        fh = open(self.path, "a+b")  # 打开（不截断）
        try:
            if sys.platform.startswith("win"):
                import msvcrt  # Windows 文件锁
                fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)  # 锁第 0 字节，非阻塞
            else:
                import fcntl  # Linux 文件锁
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)  # 独占，非阻塞
        except OSError:
            fh.close()  # 关闭
            raise RuntimeError("同一输出目录已有一个运行实例在运行（独占锁被占用），不启动第二份")  # 拒绝
        self.fh = fh  # 持有到进程结束
        import psutil  # 进程信息
        info = {"instance": instance_id, "pid": os.getpid(), "create_time": psutil.Process().create_time(), "at": time.strftime("%Y-%m-%d %H:%M:%S")}  # 诊断信息
        write_durable(self.path + ".info.json", json.dumps(info, ensure_ascii=False))  # 写在旁边的文件（锁文件本身被锁定）
        return self  # 返回

    def release(self):
        """释放（正常退出时）。"""
        if self.fh:
            try:
                if sys.platform.startswith("win"):
                    import msvcrt
                    self.fh.seek(0); msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)  # 解锁
                else:
                    import fcntl
                    fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)  # 解锁
            finally:
                self.fh.close(); self.fh = None  # 关闭


def lock_is_held(out_dir):
    """试探锁是否被占用（试着取得后立即释放）。用于续跑前的检查。"""
    path = os.path.join(out_dir, "RUNNING.lock")  # 锁文件
    if not os.path.exists(path):
        return False  # 没有锁文件
    fh = open(path, "a+b")  # 打开
    try:
        if sys.platform.startswith("win"):
            import msvcrt
            fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1); msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)  # 取得后释放
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(fh.fileno(), fcntl.LOCK_UN)  # 同上
        return False  # 没被占用
    except OSError:
        return True  # 被占用
    finally:
        fh.close()  # 关闭


# ---------------------------------------------------------------- 实例登记与进程核验（SNN-PLAT-01 审核 R1、R2）
class Unverifiable(Exception):
    """登记存在但无法核验（文件损坏或不可读、无权查询进程）：调用方不得按"没有进程"处理。"""


def verify_proc(rec):
    """按登记的进程号与启动时间核验进程：存活且启动时间一致则返回 psutil.Process；已退出或进程号被重用则返回 None；无权查询则抛 Unverifiable。"""
    import psutil  # 进程
    try:
        pr = psutil.Process(int(rec["pid"]))  # 进程
        return pr if abs(pr.create_time() - float(rec["create_time"])) < 1e-3 else None  # 启动时间一致才是同一个进程
    except psutil.NoSuchProcess:
        return None  # 已退出
    except psutil.AccessDenied:
        raise Unverifiable(f"无权查询进程 {rec.get('pid')}")  # 不可核验
    except (KeyError, TypeError, ValueError):
        raise Unverifiable("登记内容不完整")  # 不可核验


def instance_records(inst, cdir=None):
    """读取某实例登记目录下的全部登记 [(文件名, 内容)]。目录不存在返回 []；任一文件不可读或损坏则抛 Unverifiable（不静默略过）。"""
    d = os.path.join(cdir or control_dir(), "instances", inst)  # 登记目录
    if not os.path.isdir(d):
        return []  # 没有登记
    out = []  # 结果
    for f in sorted(os.listdir(d)):
        if not f.endswith(".json"):
            continue  # 原子写入的临时文件等
        try:
            out.append((f, json.load(open(os.path.join(d, f), encoding="utf-8"))))  # 内容
        except (OSError, ValueError) as exc:
            raise Unverifiable(f"实例 {inst} 的登记 {f} 不可读") from exc  # 不可核验
    return out  # 返回


def leftover_procs(out_dir, current_inst, cdir=None):
    """同一输出目录的其他（旧）实例中仍存活的登记进程（例如调度进程被强杀后遗留的工作进程）。
    run_snn.py 取锁后调用：有遗留则拒绝开始训练。实例归属由两处确定（SNN-PLAT-01 复核 R1-F1）：
    其 main.json 记录的输出目录相同；或本项目任务登记中该输出目录的任务列出了这个实例（缺 main.json 也能识别）。
    登记或任务登记不可核验时抛 Unverifiable（同样拒绝）。"""
    c = cdir or control_dir()  # 控制目录
    same = lambda p: os.path.normcase(os.path.abspath(p or "")) == os.path.normcase(os.path.abspath(out_dir))  # 同一输出目录
    owned = set()  # 属于该输出目录的实例
    reg_path = os.path.join(c, "running_tasks.json")  # 任务登记
    if os.path.exists(reg_path):
        try:
            for t in json.load(open(reg_path, encoding="utf-8")).get("tasks", []):
                if same(t.get("out")):
                    owned.update(t.get("instances") or [])  # 任务登记列出的历次实例
        except (OSError, ValueError, AttributeError) as exc:
            raise Unverifiable("任务登记不可读") from exc  # 不可核验
    root = os.path.join(c, "instances")  # 全部实例
    left = []  # 结果
    for inst in (sorted(os.listdir(root)) if os.path.isdir(root) else []):
        if inst == current_inst:
            continue  # 本实例
        recs = instance_records(inst, c)  # 登记
        main = dict(recs).get("main.json")  # 调度进程登记
        if inst not in owned and not (main and same(main.get("out"))):
            continue  # 不属于该输出目录（既没有任务登记、也没有 main.json 指向它）
        for _, rec in recs:
            pr = verify_proc(rec)  # 核验
            if pr is not None:
                left.append(pr)  # 仍存活
    return left  # 返回


# ---------------------------------------------------------------- 防睡眠（Windows；其他平台无操作）
def keep_awake(on=True):
    """请求系统在运行期间不进入睡眠（不需要管理员权限）。"""
    if sys.platform.startswith("win"):
        import ctypes  # Windows 接口
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001  # 标志
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))  # 设置


# ---------------------------------------------------------------- 本项目的暂停开关与确认（协议 v1.2）
def new_instance_id():
    """新的运行实例标识。"""
    return time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:12]  # 时间 + 随机


def read_pause(cdir=None):
    """读取本项目的暂停标志：存在则返回其请求标识，否则返回 None。"""
    p = os.path.join(cdir or control_dir(), "PAUSE")  # 标志
    if not os.path.exists(p):
        return None  # 没有暂停
    try:
        return json.load(open(p, encoding="utf-8")).get("request") or "unknown"  # 请求标识
    except (OSError, ValueError):
        return "unreadable"  # 正在写入或损坏：按暂停处理


def write_ack(role, request, cdir=None):
    """写暂停确认：本次请求标识、当前运行实例标识、角色（scheduler / worker）、进程号与启动时间、时间戳。"""
    import psutil  # 进程信息
    d = os.path.join(cdir or control_dir(), "ack")  # 确认目录
    os.makedirs(d, exist_ok=True)  # 建目录
    inst = os.environ.get(ENV_INSTANCE, "none")  # 实例
    rec = {"request": request, "instance": inst, "role": role, "pid": os.getpid(), "create_time": psutil.Process().create_time(), "at": time.time()}  # 内容
    write_durable(os.path.join(d, f"{inst}_{os.getpid()}.json"), json.dumps(rec))  # 每个进程一个文件，覆盖为最新请求


def wait_if_paused(role="worker", cdir=None, poll=1.0):
    """安全点：本项目暂停标志存在时写确认并等待，直到标志被删除；返回等待秒数。不读取其他项目的标志。"""
    req = read_pause(cdir)  # 当前请求
    if req is None:
        return 0.0  # 没有暂停
    t0 = time.perf_counter()  # 开始
    last = None  # 已确认的请求
    while req is not None:  # 暂停中
        if req != last:  # 新的请求（包括暂停期间又发了一次）
            write_ack(role, req, cdir); last = req  # 写确认
        time.sleep(poll)  # 等待
        req = read_pause(cdir)  # 再读
    return time.perf_counter() - t0  # 等待时间


def write_progress(out_dir, **fields):
    """进度文件 progress.json（协议 §5.4）：只写进度、计数、状态、错误类别与错误码，不含数据内容、完整堆栈或详细路径。"""
    rec = {"task": os.environ.get("SNN_TASK_ID", ""), "instance": os.environ.get(ENV_INSTANCE, ""), "updated": time.strftime("%Y-%m-%d %H:%M:%S")}  # 基本字段
    rec.update(fields)  # 调用方字段
    write_durable(os.path.join(out_dir, "progress.json"), json.dumps(rec, ensure_ascii=False, indent=1))  # 写出


ERROR_CODES = {"RuntimeError": 10, "ModelFailure": 20, "MemoryError": 30, "OSError": 40, "KeyboardInterrupt": 50}  # 错误类别 → 错误码


def error_summary(exc):
    """脱敏错误摘要：只给错误类别与错误码，不含消息文本（消息可能含路径或数据描述）。完整信息写在受控日志中。"""
    t = type(exc).__name__  # 类别
    return {"error_type": t, "error_code": ERROR_CODES.get(t, 99)}  # 返回
