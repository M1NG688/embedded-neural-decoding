"""通用上板工具：导出模型 → 编译 → 烧录 → 串口核对。换开发板只需在 boards.json 里加一项。

用法示例：
  python tools/bci_deploy.py export                      # 全员模型（部署用）
  python tools/bci_deploy.py export --mode fold --folds T1_s01,T2_s01 --gen build/gen_fold   # 与正式结果比对用
  python tools/bci_deploy.py build --board esp32s3_n8r8
  python tools/bci_deploy.py ports
  python tools/bci_deploy.py flash --board esp32s3_n8r8 --port COM5
  python tools/bci_deploy.py check --board esp32s3_n8r8 --port COM5
  python tools/bci_deploy.py all --board esp32s3_n8r8 --port COM5
"""
import argparse  # 命令行
import csv  # 逐试次记录
import datetime  # 报告时间
import json  # 配置与报告
import os  # 路径
import shutil  # 复制文件
import struct  # 打包二进制
import subprocess  # 调用 arduino-cli
import sys  # 退出码
import time  # 超时
import numpy as np  # 标准答案

HERE = os.path.dirname(os.path.abspath(__file__))  # tools 目录
DEPLOY = os.path.dirname(HERE)  # board_deploy 目录
GEN = os.path.join(DEPLOY, "build", "gen")  # 导出结果
SKETCH_NAME = "BciDeploy"  # Arduino 要求草图目录名与 .ino 同名

# 核对容差：单精度板上计算与双精度/PyTorch 之间的允许误差
TOL_P = 1e-3  # 深度路线心算概率的绝对差
TOL_F = 1e-3  # 传统路线决策值的相对差（相对 max(1, |f|)）


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)  # 读取 JSON


def local_cfg():
    p = os.path.join(DEPLOY, "local_config.json")  # 本机配置
    return load_json(p) if os.path.exists(p) else {}  # 没有就用空配置


def board_profile(name):
    boards = load_json(os.path.join(DEPLOY, "boards.json"))  # 全部开发板
    if name not in boards or name.startswith("_"):  # 不认识
        raise SystemExit(f"boards.json 中没有开发板 {name}；可选：{[k for k in boards if not k.startswith('_')]}")
    return boards[name]  # 该开发板的配置


def cli_base():
    c = local_cfg()  # 本机配置
    exe = c.get("arduino_cli") or shutil.which("arduino-cli")  # arduino-cli 位置
    if not exe or not os.path.exists(exe):
        raise SystemExit("找不到 arduino-cli：请在 local_config.json 里填写 arduino_cli")
    base = [exe]  # 命令
    if c.get("arduino_config"):
        base += ["--config-file", c["arduino_config"]]  # 独立配置
    return base  # 返回


def run(cmd):
    print("> " + " ".join(cmd))  # 显示命令
    r = subprocess.run(cmd)  # 运行，输出直接显示
    if r.returncode != 0:
        raise SystemExit(f"命令失败（退出码 {r.returncode}）")  # 失败就停
    return r


def memory_estimate(manifest):
    """按导出清单估算板上需要的内存（字节）：负载缓冲区 + 推理临时区。"""
    most_in = max(m["n_inputs"] for m in manifest["models"])  # 最大输入
    most_s = max(m.get("scratch_floats", 0) for m in manifest["models"])  # 最大临时区
    return 8 + 4 * most_in + 4 * max(most_s, 1)  # 与 bci_proto_init 相同


# ---------------------------------------------------------------- 子命令
def source_files(gen):
    """决定固件内容的全部文件：板上核心代码、适配层、导出的模型与信号参数、导出清单。"""
    core = os.path.join(DEPLOY, "core")
    files = [os.path.join(core, f) for f in sorted(os.listdir(core))]  # 核心代码
    files.append(os.path.join(DEPLOY, "ports", "arduino", SKETCH_NAME + ".ino"))  # 适配层
    files += [os.path.join(gen, f) for f in ("bci_models_gen.c", "bci_signal_gen.c", "manifest.json")]  # 导出结果
    return files


def resolve_toolchain(prof):
    """向 arduino-cli 查询解析后的实际构建配置：FQBN 全部选项（含默认值，如主频）、开发板核心版本、arduino-cli 版本。"""
    def js(args):
        r = subprocess.run(cli_base() + args + ["--format", "json"], capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            raise SystemExit(f"arduino-cli 查询失败：{' '.join(args)}")
        return json.loads(r.stdout)
    d = js(["board", "details", "-b", prof["fqbn"]])
    opts = {o["option"]: next((v["value"] for v in o["values"] if v.get("selected")), None) for o in d.get("config_options", [])}  # 每个选项的实际取值
    return {"fqbn": prof["fqbn"], "options": opts, "core_version": d.get("version"), "cli_version": js(["version"]).get("VersionString")}


def build_config(board, prof, data_port, tc):
    """固件身份中的构建配置（v3：绑定解析后的实际配置，而不只是开发板代号和通信口）。"""
    uart = data_port == "uart"
    pins = [int(x) for x in (list(prof.get("marker_pins", [-1] * 4)) + [-1] * 4)[:4]]  # 4 个节点的标记引脚
    return {"board": board, "data_port": data_port,
            "fqbn_resolved": tc["fqbn"] + ":" + ",".join(f"{k}={v}" for k, v in sorted(tc["options"].items())),  # FQBN 全串（含默认选项）
            "cpu_freq_mhz": tc["options"].get("CPUFreq"),  # 主频
            "marker_pins": pins,
            "uart_tx": int(prof["uart"]["tx"]) if uart else -1, "uart_rx": int(prof["uart"]["rx"]) if uart else -1,
            "baud": int(prof["uart"]["baud"] if uart else prof["serial_baud"]),
            "core_version": tc["core_version"], "cli_version": tc["cli_version"]}


def build_id(gen, config):
    """固件身份：源码、导出结果与构建配置的 SHA-256 前 16 位（BOARD-CODE-01 R5；v3 绑定实际配置）。"""
    import hashlib
    h = hashlib.sha256()
    for f in source_files(gen):
        h.update(os.path.basename(f).encode()); h.update(open(f, "rb").read())  # 文件名与内容
    h.update(json.dumps(config, sort_keys=True, ensure_ascii=False).encode())  # 构建配置
    return h.hexdigest()[:16]


def check_build(a, info):
    """核对板上固件身份与当前源码、导出目录、本机工具链和开发板配置一致，不一致就停止。"""
    prof = board_profile(a.board); tc = resolve_toolchain(prof)
    ids = {dp: build_id(gen_dir(a), build_config(a.board, prof, dp, tc)) for dp in ("usb", "uart")}  # 两种通信口
    if info.get("build") not in ids.values():
        raise SystemExit(f"板上固件身份 {info.get('build')} 与当前源码、导出目录和构建配置不符（应为 {ids}）：请用同一个 --gen 重新 build、flash")


def gen_dir(a):
    return os.path.abspath(getattr(a, "gen", None) or GEN)  # 用哪一套导出结果（默认 build/gen）


def cmd_export(a):
    sys.path.insert(0, HERE)  # 同目录导入
    import export_models  # 导出工具
    export_models.main(["--mode", a.mode, "--folds", a.folds, "--subjects", a.subjects, "--routes", a.routes, "--out", gen_dir(a)])  # 执行


def cmd_build(a):
    prof = board_profile(a.board)  # 开发板配置
    manifest = load_json(os.path.join(gen_dir(a), "manifest.json"))  # 导出清单
    need = memory_estimate(manifest)  # 内存估算
    print(f"板上需要约 {need / 1024:.1f} KB 内存（输入缓冲 + 推理临时区），开发板配置为 {prof['ram_bytes'] / 1024:.0f} KB")
    if need > 0.8 * prof["ram_bytes"]:  # 留 20% 给系统
        raise SystemExit("内存可能不够：请减少导出的模型，或改用流式输入")
    sk = os.path.join(DEPLOY, "build", a.board + "_" + os.path.basename(gen_dir(a)), "sketch", SKETCH_NAME)  # 组装后的草图目录
    if os.path.exists(sk):
        try:
            shutil.rmtree(sk)  # 清掉旧的组装结果（只在 build 目录内）
        except PermissionError:  # 旧文件夹被其他程序（如 Arduino IDE）占用：换一个新文件夹，不动旧的
            sk = os.path.join(os.path.dirname(os.path.dirname(sk)), "sketch_" + datetime.datetime.now().strftime("%H%M%S"), SKETCH_NAME)
            print(f"旧的组装目录被占用，改用 {sk}")
    os.makedirs(sk)
    shutil.copy(os.path.join(DEPLOY, "ports", "arduino", SKETCH_NAME + ".ino"), sk)  # 适配层
    for f in os.listdir(os.path.join(DEPLOY, "core")):  # 推理核心与协议
        shutil.copy(os.path.join(DEPLOY, "core", f), sk)
    shutil.copy(os.path.join(gen_dir(a), "bci_models_gen.c"), sk)  # 导出的模型
    shutil.copy(os.path.join(gen_dir(a), "bci_signal_gen.c"), sk)  # 信号处理参数（第二步）
    with open(os.path.join(sk, "bci_build_info.h"), "w", encoding="utf-8", newline="\n") as f:  # 构建信息
        f.write("/* 由 bci_deploy.py 生成 */\n#pragma once\n")
        uart = a.data_port == "uart"  # 测能耗时改用普通串口通信
        if uart and not prof.get("uart"):
            raise SystemExit("boards.json 中该开发板没有 uart 设置")
        pins = list(prof.get("marker_pins", [-1, -1, -1, -1]))[:4] + [-1] * 4  # 4 个节点的标记引脚
        tc = resolve_toolchain(prof)  # 解析后的实际构建配置
        bcfg = build_config(a.board, prof, a.data_port, tc)
        bid = build_id(gen_dir(a), bcfg)  # 固件身份
        f.write(f"#define BCI_BUILD_ID \"{bid}\"\n")
        f.write(f"#define BCI_BOARD_NAME \"{a.board}\"\n"
                f"#define BCI_SERIAL_BAUD {int(prof['uart']['baud'] if uart else prof['serial_baud'])}\n"
                f"#define BCI_MARKER_PINS {{{', '.join(str(int(x)) for x in pins[:4])}}}\n"
                f"#define BCI_DATA_UART {1 if uart else 0}\n"
                f"#define BCI_UART_TX {int(prof['uart']['tx']) if uart else -1}\n#define BCI_UART_RX {int(prof['uart']['rx']) if uart else -1}\n")
    out = os.path.join(DEPLOY, "build", a.board + "_" + os.path.basename(gen_dir(a)), "out")  # 编译输出
    run(cli_base() + ["compile", "--fqbn", prof["fqbn"], "--build-path", out, sk])  # 编译
    with open(os.path.join(out, "build_id.json"), "w", encoding="utf-8") as f:  # 记录固件身份与对应的输入
        json.dump({"build_id": bid, "board": a.board, "data_port": a.data_port, "gen": gen_dir(a), "build_config": bcfg,
                   "files": {os.path.basename(x): __import__("hashlib").sha256(open(x, "rb").read()).hexdigest() for x in source_files(gen_dir(a))}},
                  f, ensure_ascii=False, indent=1)
    print(f"固件身份：{bid}")


def cmd_ports(a):
    run(cli_base() + ["board", "list"])  # 列出已连接的开发板


def cmd_flash(a):
    prof = board_profile(a.board)  # 开发板配置
    sk = os.path.join(DEPLOY, "build", a.board + "_" + os.path.basename(gen_dir(a)), "sketch", SKETCH_NAME)  # 草图
    out = os.path.join(DEPLOY, "build", a.board + "_" + os.path.basename(gen_dir(a)), "out")  # 编译输出
    if not os.path.exists(out):
        raise SystemExit("还没有编译：请先运行 build")
    run(cli_base() + ["upload", "-p", a.port, "--fqbn", prof["fqbn"], "--input-dir", out, sk])  # 烧录


class Link:
    """电脑端的帧协议（与 core/bci_proto.c 对应）。"""

    def __init__(self, port, baud):
        import serial  # pyserial
        self.s = serial.Serial(port, baud, timeout=0.2)  # 打开串口
        self.seq = 0  # 序号

    @staticmethod
    def crc(data):
        import binascii  # 标准库
        return binascii.crc_hqx(data, 0xFFFF)  # CRC-16/CCITT-FALSE（初值 0xFFFF、多项式 0x1021），与板上相同

    def send(self, typ, payload=b""):
        self.seq = (self.seq + 1) & 0xFF  # 下一个序号
        body = struct.pack("<BBI", typ, self.seq, len(payload)) + payload  # 类型、序号、长度、负载
        frame = b"BC" + body + struct.pack("<H", self.crc(body))  # 帧头 + 帧体 + 校验
        for k in range(0, len(frame), 512):  # 分块发送：每块 512 字节、间隔 3 毫秒（ESP32-S3 USB 口实测不丢数据的速度）
            self.s.write(frame[k:k + 512])
            self.s.flush()
            if len(frame) > 4096:
                time.sleep(0.003)

    def recv(self, timeout=10.0):
        """读一帧，返回（类型, 负载）；帧外的文本（如初始化失败提示）一并显示。"""
        t0, buf = time.time(), b""  # 计时与缓冲
        while time.time() - t0 < timeout:
            buf += self.s.read(4096)  # 读入
            i = buf.find(b"BC")  # 找帧头
            if i < 0 or len(buf) < i + 8:
                continue  # 还不够
            if i > 0:
                print("[板上文本] " + buf[:i].decode(errors="replace").strip())  # 帧外文本
            typ, seq, n = struct.unpack("<BBI", buf[i + 2:i + 8])  # 帧头
            if len(buf) < i + 10 + n:
                continue  # 负载未收齐
            body = buf[i + 2:i + 8 + n]  # 帧体
            (crc,) = struct.unpack("<H", buf[i + 8 + n:i + 10 + n])  # 校验
            if crc != self.crc(body):
                raise RuntimeError("回复帧校验失败")
            return typ, body[6:]  # 返回
        raise TimeoutError("等待开发板回复超时" + (f"；收到：{buf[:200]!r}" if buf else ""))

    def hello(self):
        self.send(0x01)  # 询问
        typ, pay = self.recv()
        if typ != 0x81:
            raise RuntimeError(f"HELLO 回复类型错误：{typ:#x} {pay!r}")
        return json.loads(pay.decode())  # 开发板信息

    def infer(self, mid, x, retries=3):
        """一次推理；传输出错（超时或校验失败）时自动重发，最多 retries 次。返回（状态, 输出, 耗时微秒, 重发次数）。"""
        x = np.ascontiguousarray(x, dtype="<f4")  # 小端单精度
        payload = struct.pack("<HI", mid, x.size) + x.tobytes()  # 模型号、个数、输入
        for k in range(retries + 1):
            self.send(0x02, payload)
            try:
                typ, pay = self.recv(timeout=10.0)
            except (TimeoutError, RuntimeError):  # 板子没收全（会在 0.5 秒后自动复位）或回复损坏
                time.sleep(0.7); self.s.reset_input_buffer(); continue  # 等板子复位后重发
            if typ == 0xFF:
                code = struct.unpack("<i", pay[:4])[0]
                if code == -14:  # 板子发现校验不符：传输出错，重发
                    continue
                raise RuntimeError(f"开发板报错 {code}：{pay[4:].decode(errors='replace')}")
            st, out, us = struct.unpack("<ifI", pay[:12])  # 状态、输出、耗时
            return st, out, us, k
        raise RuntimeError(f"连续 {retries + 1} 次传输失败")


def cmd_check(a):
    prof = board_profile(a.board)  # 开发板配置
    manifest = load_json(os.path.join(gen_dir(a), "manifest.json"))  # 导出清单
    link = Link(a.port, prof["serial_baud"])  # 打开串口
    time.sleep(1.5)  # 等开发板就绪（有的板打开串口会复位）
    link.s.reset_input_buffer()  # 丢掉启动信息
    info = link.hello()  # 开发板信息
    print("开发板：" + json.dumps({k: v for k, v in info.items() if k != "models"}, ensure_ascii=False))
    check_build(a, info)  # 固件身份
    board_names = [m[0] for m in info["models"]]  # 板上列出的模型（名单可能因长度只列出一部分）
    if info.get("n_models") != len(manifest["models"]):
        raise SystemExit(f"板上模型数 {info.get('n_models')} 与导出清单 {len(manifest['models'])} 不一致")
    rows, ok_all = [], True  # 报告与总结论
    rep_dir = os.path.join(DEPLOY, "reports")  # 报告目录
    os.makedirs(rep_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")  # 时间戳
    trial_csv = os.path.join(rep_dir, f"check_{a.board}_{stamp}_逐试次.csv")  # 逐试次记录，可以边跑边打开看
    fcsv = open(trial_csv, "w", encoding="utf-8-sig", newline="")
    wcsv = csv.writer(fcsv)
    wcsv.writerow(["模型", "试次序号", "被试", "原始段号", "段内序号", "板上输出", "离线标准答案", "误差", "板上判别", "离线判别", "一致", "板上耗时_ms", "重发次数"])
    total = sum((len(np.load(os.path.join(gen_dir(a), "golden", m["golden"]))["expected"]) if a.trials <= 0 else a.trials)
                for m in manifest["models"] if m["index"] >= a.from_model)  # 总试次（估计）
    done, t_start = 0, time.time()  # 进度
    print(f"开始核对：{len(manifest['models'])} 个模型，约 {total} 个试次。逐试次结果实时写入：{trial_csv}", flush=True)
    for m in manifest["models"]:  # 逐个模型
        if m["index"] < a.from_model:
            continue  # 续跑：跳过此前已核对的模型（报告中注明）
        if m["index"] < len(board_names) and board_names[m["index"]] != m["name"]:
            raise SystemExit(f"板上模型与导出清单不一致：{board_names[m['index']]} ≠ {m['name']}，请重新 build、flash")
        g = np.load(os.path.join(gen_dir(a), "golden", m["golden"]))  # 标准答案
        n = len(g["expected"]) if a.trials <= 0 else min(a.trials, len(g["expected"]))  # 核对的试次数
        errs, lat, sign_ok, resent = [], [], 0, 0  # 误差、耗时、判别一致数、重发次数
        for i in range(n):
            st, out, us, k = link.infer(m["index"], g["x"][i])  # 板上推理
            resent += k
            if st != 0:
                raise RuntimeError(f"{m['name']} 第 {i} 个试次推理失败，状态 {st}")
            ref = float(g["expected"][i])  # 标准答案
            if m["kind"] == "LIN":
                errs.append(abs(out - ref) / max(1.0, abs(ref)))  # 相对误差
                sign_ok += int((out > 0) == (ref > 0))  # 判别一致
            else:
                errs.append(abs(out - ref))  # 概率绝对误差
                sign_ok += int((out > 0.5) == (ref > 0.5))
            lat.append(us)  # 耗时
            thr = 0.0 if m["kind"] == "LIN" else 0.5  # 判别阈值
            kk = g["keys"][i]  # 试次身份
            wcsv.writerow([m["name"], i + 1, int(kk[0]), int(kk[1]), int(kk[2]), f"{out:.7g}", f"{ref:.7g}", f"{errs[-1]:.2e}",
                           "心算" if out > thr else "静息", "心算" if ref > thr else "静息", "是" if (out > thr) == (ref > thr) else "否",
                           f"{us / 1000:.3f}", k])
            done += 1
            if done % 50 == 0:  # 每 50 个试次显示一次进度
                fcsv.flush()
                el = time.time() - t_start
                print(f"  进度 {done}/{total}（{100 * done / total:.1f}%），已用 {el / 60:.1f} 分钟，预计还需 {el / done * (total - done) / 60:.1f} 分钟；"
                      f"当前 {m['name']} 第 {i + 1} 个：板上 {out:.5f}，离线 {ref:.5f}", flush=True)
        tol = TOL_F if m["kind"] == "LIN" else TOL_P  # 容差
        ok = max(errs) <= tol and sign_ok == n  # 结论
        ok_all &= ok
        rows.append({"model": m["name"], "trials": n, "max_err": max(errs), "tol": tol, "same_decision": sign_ok,
                     "latency_us_median": float(np.median(lat)), "latency_us_max": int(max(lat)), "resent": resent, "pass": ok})
        print(f"[{'通过' if ok else '失败'}] {m['name']}：{n} 个试次，最大误差 {max(errs):.2e}（容差 {tol}），"
              f"判别一致 {sign_ok}/{n}，板上推理耗时中位数 {np.median(lat) / 1000:.2f} ms" + (f"，传输重发 {resent} 次" if resent else ""), flush=True)
    fcsv.close()
    path = os.path.join(rep_dir, f"check_{a.board}_{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"board": a.board, "board_info": {k: v for k, v in info.items() if k != "models"}, "gen": gen_dir(a), "export_mode": manifest["mode"],
                   "from_model": a.from_model, "results": rows, "pass": ok_all},
                  f, ensure_ascii=False, indent=1)
    print(("全部通过" if ok_all else "存在失败项") + f"，报告：{path}")
    if not ok_all:
        sys.exit(1)


def cmd_all(a):
    cmd_export(a); cmd_build(a); cmd_flash(a); time.sleep(2.0); cmd_check(a)  # 依次执行


def main():
    ap = argparse.ArgumentParser(description="通用上板工具")
    sub = ap.add_subparsers(dest="cmd", required=True)
    def gen_args(p, export=False):
        p.add_argument("--gen", default=None, help="导出结果目录，默认 build/gen")  # 导出目录
        if export:
            p.add_argument("--mode", choices=["full", "fold"], default="full", help="full：全员模型（部署用）；fold：正式运行某折的模型")
            p.add_argument("--folds", default="T1_s01"); p.add_argument("--subjects", default="1")
            p.add_argument("--routes", default="", help="只导出这些路线（逗号分隔），默认全部")
    p = sub.add_parser("export", help="导出模型与标准答案"); gen_args(p, True)
    p = sub.add_parser("build", help="组装并编译"); p.add_argument("--board", required=True); gen_args(p)
    p.add_argument("--data-port", choices=["usb", "uart"], default="usb", help="与电脑通信用 USB 口（默认）或普通串口（测能耗时）")
    sub.add_parser("ports", help="列出已连接的开发板")
    p = sub.add_parser("flash", help="烧录"); p.add_argument("--board", required=True); p.add_argument("--port", required=True); gen_args(p)
    p = sub.add_parser("check", help="串口核对"); p.add_argument("--board", required=True); p.add_argument("--port", required=True); gen_args(p)
    p.add_argument("--trials", type=int, default=0, help="每个模型核对的试次数，0 为全部")
    p.add_argument("--from-model", type=int, default=0, help="续跑：从这个模型号开始（此前的模型已在之前的报告中核对）")
    p = sub.add_parser("all", help="导出 + 编译 + 烧录 + 核对"); p.add_argument("--board", required=True); p.add_argument("--port", required=True)
    gen_args(p, True); p.add_argument("--trials", type=int, default=0); p.add_argument("--from-model", type=int, default=0)
    a = ap.parse_args()
    {"export": cmd_export, "build": cmd_build, "ports": cmd_ports, "flash": cmd_flash, "check": cmd_check, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    main()
