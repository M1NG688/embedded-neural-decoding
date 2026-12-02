"""断电保护：电脑拔掉电源（用电池）持续超过设定时间就暂停训练，插回电源后自动继续。
暂停发生在每一轮训练开始前，进程和内存状态原样保留，所以暂停与否不改变任何数值结果。"""
import ctypes  # 调用 Windows 接口
import json  # 写事件记录
import os  # 路径与环境变量
import threading  # 后台监视线程
import time  # 计时

PAUSE_ENV = "DL_PAUSE_FILE"  # 暂停标志文件的路径（主进程设置，工作进程继承）
OVERRIDE_ENV = "DL_POWER_OVERRIDE"  # 仅供自检：指向一个文本文件，内容为 ac 或 battery，代替真实电源状态


class _SPS(ctypes.Structure):
    """Windows SYSTEM_POWER_STATUS 结构。"""
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte), ("BatteryLifePercent", ctypes.c_ubyte),
                ("SystemStatusFlag", ctypes.c_ubyte), ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


def status():
    """返回 (是否插着电源, 电量百分比或 None)。读不到时按插着电源处理（例如台式机）。"""
    ov = os.environ.get(OVERRIDE_ENV)  # 自检用的替代状态
    if ov:  # 有替代
        try:
            return open(ov, encoding="utf-8").read().strip() != "battery", None  # 文件内容决定
        except OSError:  # 文件暂时不可读
            return True, None  # 按插电处理
    try:
        s = _SPS()  # 结构体
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):  # 调用失败
            return True, None  # 按插电处理
        pct = None if s.BatteryLifePercent == 255 else int(s.BatteryLifePercent)  # 255 表示未知
        return s.ACLineStatus != 0, pct  # 0 = 用电池；1 = 插电；255 = 未知（按插电）
    except (AttributeError, OSError):  # 非 Windows
        return True, None  # 按插电处理


def wait_if_paused():
    """训练每轮开始前调用：暂停标志存在就等待，直到标志被删除。返回本次等待的秒数（没有暂停为 0）。"""
    p = os.environ.get(PAUSE_ENV)  # 标志路径
    t0 = time.perf_counter()  # 开始
    waited = False  # 是否等过
    while p and os.path.exists(p):  # 处于暂停
        waited = True; time.sleep(5)  # 每 5 秒看一次
    return time.perf_counter() - t0 if waited else 0.0  # 本进程实际等待的时间


class PowerGuard:
    """主进程里的后台线程：每 poll 秒查一次电源；用电池持续 grace 秒后写暂停标志；插回电源后删除标志。"""

    def __init__(self, out, grace=300, poll=10):
        self.flag = os.path.join(out, "PAUSED_ON_BATTERY.flag")  # 暂停标志
        self.log = os.path.join(out, "power_events.jsonl")  # 事件记录
        self.grace, self.poll = grace, poll  # 宽限时间、查询间隔
        self.paused_total = 0.0  # 累计暂停秒数
        self._stop = threading.Event()  # 停止信号
        self._th = threading.Thread(target=self._loop, daemon=True)  # 线程

    def _event(self, ev, **kw):
        """写一条事件并打印。"""
        rec = {"event": ev, "at": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}  # 记录
        with open(self.log, "a", encoding="utf-8") as f:  # 追加
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")  # 写入
        print("  [断电保护] " + json.dumps(rec, ensure_ascii=False), flush=True)  # 打印

    def start(self):
        """启动：清掉上次遗留的暂停标志，设置环境变量，开始监视。"""
        if os.path.exists(self.flag):  # 上次运行遗留
            os.remove(self.flag); self._event("stale_flag_removed")  # 清除并记录
        os.environ[PAUSE_ENV] = self.flag  # 之后创建的工作进程会继承
        self._th.start()  # 开始
        return self  # 便于链式调用

    def _loop(self):
        battery_since, paused_at = None, None  # 开始用电池的时刻、开始暂停的时刻
        while not self._stop.is_set():  # 直到停止
            ac, pct = status()  # 当前电源
            now = time.time()  # 当前时刻
            if not ac and battery_since is None:  # 刚拔掉电源
                battery_since = now; self._event("on_battery", battery_percent=pct)  # 记录
            if ac and battery_since is not None:  # 插回电源
                battery_since = None; self._event("on_ac", battery_percent=pct)  # 记录
                if paused_at is not None:  # 之前已暂停
                    os.remove(self.flag); self.paused_total += now - paused_at  # 删除标志，累计暂停时间
                    self._event("resumed", paused_seconds=round(now - paused_at))  # 记录
                    paused_at = None  # 复位
            if battery_since is not None and paused_at is None and now - battery_since >= self.grace:  # 用电池超过宽限时间
                open(self.flag, "w").close(); paused_at = now  # 写暂停标志
                self._event("paused", battery_seconds=round(now - battery_since), battery_percent=pct)  # 记录
            self._stop.wait(self.poll)  # 等下一次

    def stop(self):
        """停止监视（运行结束时调用）。"""
        self._stop.set(); self._th.join(timeout=self.poll + 5)  # 停止线程
