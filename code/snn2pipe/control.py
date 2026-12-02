"""SNN-02 的可靠发布与暂停确认（在 SNN-01 runtime 之上，不修改 SNN-01 代码）。
受监测的共享写路径（训练中心或控制入口会同时读取）一律走 write_retry：
  <输出>/ming_status.json（状态）、<输出>/instance.json（当前实例）、control\\EFF\\instances\\<实例>\\main.json / worker_*.json（进程登记）、
  control\\EFF\\ack\\*.json（暂停确认）、control\\EFF\\PAUSE（暂停标志，由控制入口写、删）。
  （<输出>\\RUNNING.lock.info.json 由 SNN-01 RunLock 在取锁时写一次，早于 main.json；控制入口只在 main.json 出现后才读它。）
write_retry：每次写用唯一的临时文件（进程号 + 线程号 + 随机后缀），同一目标的写在进程内串行；Windows 读者占用导致替换失败时有界重试
（默认 10 秒，环境变量 SNN2_WRITE_RETRY_SECONDS 只能调短），超时抛出原始异常、目标保持上一份完整记录、临时文件删除，不伪称成功。
write_ack：在同一进程内串行，并且只在"本次请求仍是当前暂停请求"时写，旧请求的确认不能覆盖新请求的确认。"""
import json  # 序列化
import os  # 路径
import threading  # 进程内互斥
import time  # 计时
import uuid  # 唯一后缀
from snnpipe import runtime as RT  # 控制目录、暂停标志读取

RETRY_SECONDS = min(10.0, float(os.environ.get("SNN2_WRITE_RETRY_SECONDS", "10")))  # 共享冲突的重试上限（只能调短）
_LOCKS, _LOCKS_GUARD = {}, threading.Lock()  # 每个目标一把锁
_ACK_LOCK = threading.Lock()  # 确认写入互斥（空闲确认线程与训练主线程）


def _lock_for(path):
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(os.path.normcase(os.path.abspath(path)), threading.Lock())  # 同一目标同一把锁


def write_retry(path, data):
    """原子发布：唯一临时文件 → flush + fsync → 替换；共享冲突时有界重试，超时抛出原始异常（目标不变）。"""
    with _lock_for(path):
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.part"  # 唯一临时文件
        with open(tmp, "wb") as f:
            f.write(data.encode("utf-8") if isinstance(data, str) else data); f.flush(); os.fsync(f.fileno())  # 写入并落盘
        t0 = time.monotonic()  # 开始
        try:
            while True:
                try:
                    os.replace(tmp, path); return  # 原子替换
                except PermissionError:
                    if time.monotonic() - t0 > RETRY_SECONDS:
                        raise  # 超时：保留原始异常
                    time.sleep(0.05)  # 读者很快会关闭文件
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)  # 失败时清掉临时文件（成功时已被替换走）


def remove_retry(path):
    """删除文件；正被读取导致失败时有界重试，超时抛出原始异常。"""
    with _lock_for(path):
        t0 = time.monotonic()  # 开始
        while True:
            try:
                os.remove(path); return  # 删除
            except PermissionError:
                if time.monotonic() - t0 > RETRY_SECONDS:
                    raise  # 超时
                time.sleep(0.05)  # 重试


def write_ack(role, request):
    """写确认（内容同 SNN-01：请求、实例、角色、进程号、启动时间、时刻）。进程内串行；写之前再读一次当前暂停请求，
    本次请求已不是当前请求时不写（返回 False），保证旧请求的确认不会覆盖新请求的确认。"""
    import psutil  # 进程信息
    with _ACK_LOCK:
        if RT.read_pause() != request:
            return False  # 已过时（或暂停已撤销）：不写
        d = os.path.join(RT.control_dir(), "ack"); os.makedirs(d, exist_ok=True)  # 确认目录
        inst = os.environ.get(RT.ENV_INSTANCE, "none")  # 实例
        rec = {"request": request, "instance": inst, "role": role, "pid": os.getpid(), "create_time": psutil.Process().create_time(), "at": time.time()}  # 内容
        write_retry(os.path.join(d, f"{inst}_{os.getpid()}.json"), json.dumps(rec))  # 写入
        return True  # 已写


def wait_if_paused(role="worker", poll=1.0):
    """安全点：本项目暂停标志存在时写确认并等待，直到标志撤掉；请求变化时重新确认。返回等待秒数。"""
    req = RT.read_pause()  # 当前请求
    if req is None:
        return 0.0  # 没有暂停
    t0, last = time.perf_counter(), None  # 开始
    while req is not None:
        if req != last and write_ack(role, req):
            last = req  # 已确认本请求（过时未写则下一轮按新请求再试）
        time.sleep(poll); req = RT.read_pause()  # 等待
    return time.perf_counter() - t0  # 等待时间
