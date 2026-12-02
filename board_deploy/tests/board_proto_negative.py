"""通信协议负例（BOARD-CODE-01 R4）：向开发板发送异常帧，每一种都必须被拒绝，且之后开发板仍能正常应答。
运行（需连接已烧录第二步固件的开发板）：python tests/board_proto_negative.py --board esp32s3_n8r8 --port COM3"""
import argparse  # 命令行
import math  # NaN、Inf
import os  # 路径
import struct  # 打包
import sys  # 导入、退出码
import time  # 等待
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import bci_deploy as BD  # 开发板配置、CRC
from replay import Link, T_SESSION, T_TRIAL, T_EEG  # 数据流协议


def frame(typ, payload, seq=1, length=None):
    """构造一帧；length 可以故意填错。"""
    n = len(payload) if length is None else length
    body = struct.pack("<BBI", typ, seq, n) + payload
    return b"BC" + body + struct.pack("<H", BD.Link.crc(body))


def expect(link, raw, want, name):
    """发送原始字节，等待回复；want 为期望的错误码或确认状态。"""
    link.errors.clear()
    link.s.write(raw)
    t0 = time.time()
    while time.time() - t0 < 2.0 and not link.errors:
        link.poll(0.05)
    msg = "；".join(link.errors)
    ok = any(f" {want}：" in e or f"状态 {want}（" in e for e in link.errors)
    print(f"[{'对' if ok else '错'}] {name}：收到「{msg or '无回复'}」，期望 {want}")
    link.errors.clear(); link.inflight = 0
    time.sleep(0.7)  # 等开发板丢弃残帧（0.5 秒超时复位）
    link.s.reset_input_buffer(); link.buf = b""
    return ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--board", required=True); ap.add_argument("--port", required=True)
    a = ap.parse_args()
    link = Link(a.port, BD.board_profile(a.board)["serial_baud"])
    time.sleep(1.5); link.s.reset_input_buffer()
    results = []
    # 1. 长度 0xFFFFFFFF（帧头合法）：旧代码的 len + 2 会溢出
    results.append(expect(link, b"BC" + struct.pack("<BBI", T_EEG, 1, 0xFFFFFFFF), -13, "超大长度 0xFFFFFFFF"))
    # 2. 0～5 字节的样本帧
    for n in range(6):
        results.append(expect(link, frame(T_EEG, bytes(n)), -35, f"{n} 字节的 EEG 样本帧"))
    # 3. 会话帧负载长度错误
    results.append(expect(link, frame(T_SESSION, b""), -34, "空的会话帧"))
    # 4. 先正常开始一段，再预告 onset 为 NaN / Inf / 负数的试次
    link.s.write(frame(T_SESSION, bytes([7]))); time.sleep(0.3); link.poll(0.3); link.errors.clear(); link.s.reset_input_buffer(); link.buf = b""
    for v, name in ((math.nan, "NaN"), (math.inf, "Inf"), (-1.0, "负数")):
        pay = struct.pack("<Idd", 1, v, 1000.0) + struct.pack("<HH", 1, 0)
        results.append(expect(link, frame(T_TRIAL, pay), -10, f"onset 为 {name} 的试次"))
    # 5. 未知帧类型
    results.append(expect(link, frame(0x55, b""), -15, "未知帧类型"))
    # 6. 校验错误
    bad = bytearray(frame(T_SESSION, bytes([7]))); bad[-1] ^= 0xFF
    results.append(expect(link, bytes(bad), -14, "校验错误"))
    # 7. 之后仍能正常应答
    link.send(0x01); link.poll(3.0)
    alive = bool(getattr(link, "hello", None))
    print(f"[{'对' if alive else '错'}] 异常帧之后开发板仍正常应答 HELLO")
    results.append(alive)
    print("全部负例通过" if all(results) else f"{results.count(False)} 项不符")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
