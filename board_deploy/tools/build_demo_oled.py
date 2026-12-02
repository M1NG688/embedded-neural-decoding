"""编译并烧录 OLED 演示固件（ports/arduino_oled/BciDemoOled.ino）。
推理核心与导出结果与正式固件相同；只换适配层，加 OLED 显示。正式测量（能耗、内存、时延）不用这个固件。

用法：
  python tools/build_demo_oled.py --gen build/gen_route_A-E1-LDA [--sda 8 --scl 9] [--oled ssd1306|sh1106] [--port COM3]
不给 --port 只编译。
"""
import argparse  # 命令行
import hashlib  # 固件身份
import json  # 配置
import os  # 路径
import shutil  # 复制
import sys  # 导入

HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import bci_deploy as BD  # 复用开发板配置、工具链查询与命令运行

BOARD = "esp32s3_n8r8"  # 目前只在这块板上演示


def main():
    ap = argparse.ArgumentParser(description="OLED 演示固件")
    ap.add_argument("--gen", required=True, help="导出目录（建议用单路线的 build/gen_route_*）")
    ap.add_argument("--sda", type=int, default=8); ap.add_argument("--scl", type=int, default=9)  # 接线前须对照实物引脚图确认
    ap.add_argument("--oled", choices=["ssd1306", "sh1106"], default="ssd1306", help="0.96 寸多为 ssd1306，1.3 寸多为 sh1106")
    ap.add_argument("--port", default="", help="给出则编译后烧录")
    a = ap.parse_args()
    prof = BD.board_profile(BOARD)
    gen = os.path.abspath(a.gen)
    sk = os.path.join(DEPLOY, "build", "demo_oled_" + os.path.basename(gen), "sketch", "BciDemoOled")  # 组装目录
    if os.path.exists(sk):
        shutil.rmtree(sk)
    os.makedirs(sk)
    ino = os.path.join(DEPLOY, "ports", "arduino_oled", "BciDemoOled.ino")
    srcs = [ino] + [os.path.join(DEPLOY, "core", f) for f in sorted(os.listdir(os.path.join(DEPLOY, "core")))] \
        + [os.path.join(gen, f) for f in ("bci_models_gen.c", "bci_signal_gen.c", "manifest.json")]
    for f in srcs[:-1]:
        shutil.copy(f, sk)  # 适配层、核心、导出结果
    tc = BD.resolve_toolchain(prof)  # 实际构建配置
    cfg = {"demo": "oled", "sda": a.sda, "scl": a.scl, "oled": a.oled, "fqbn": tc["fqbn"], "options": tc["options"],
           "core_version": tc["core_version"], "cli_version": tc["cli_version"], "baud": prof["serial_baud"]}
    h = hashlib.sha256()
    for f in srcs:
        h.update(os.path.basename(f).encode()); h.update(open(f, "rb").read())
    h.update(json.dumps(cfg, sort_keys=True).encode())
    bid = "demo-" + h.hexdigest()[:12]  # 演示固件身份（与正式固件区分）
    with open(os.path.join(sk, "bci_build_info.h"), "w", encoding="utf-8", newline="\n") as f:
        f.write("/* 由 build_demo_oled.py 生成 */\n#pragma once\n"
                f"#define BCI_BUILD_ID \"{bid}\"\n#define BCI_BOARD_NAME \"{BOARD}\"\n#define BCI_SERIAL_BAUD {int(prof['serial_baud'])}\n"
                f"#define BCI_OLED_SDA {a.sda}\n#define BCI_OLED_SCL {a.scl}\n#define BCI_OLED_SH1106 {1 if a.oled == 'sh1106' else 0}\n")
    out = os.path.join(os.path.dirname(os.path.dirname(sk)), "out")
    BD.run(BD.cli_base() + ["compile", "--fqbn", prof["fqbn"], "--build-path", out, sk])
    print(f"演示固件身份：{bid}")
    if a.port:
        BD.run(BD.cli_base() + ["upload", "-p", a.port, "--fqbn", prof["fqbn"], "--input-dir", out, sk])


if __name__ == "__main__":
    main()
