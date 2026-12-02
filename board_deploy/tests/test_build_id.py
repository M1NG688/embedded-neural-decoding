"""固件身份的主机负例（BOARD-CODE-01 v3 第 4 项）：构建配置 7 项逐项改动，build_id 都必须变化；配置完全相同时必须相同。
不连接开发板，不调用 arduino-cli（工具链信息用固定的样例）。用法：python tests/test_build_id.py --gen build/gen_fold58"""
import argparse  # 命令行
import copy  # 复制配置
import os  # 路径
import sys  # 导入、退出码

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import bci_deploy as BD  # 被测函数


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", required=True); a = ap.parse_args()
    gen = os.path.abspath(a.gen)
    prof = BD.board_profile("esp32s3_n8r8")  # 实际使用的开发板配置
    tc = {"fqbn": prof["fqbn"], "options": {"CPUFreq": "240", "FlashSize": "8M", "PSRAM": "opi", "USBMode": "hwcdc"},
          "core_version": "3.3.12", "cli_version": "1.5.1"}  # 工具链样例
    base_cfg = BD.build_config("esp32s3_n8r8", prof, "uart", tc)  # 用 uart，引脚项才有效
    base = BD.build_id(gen, base_cfg)
    cases = []  # (名称, 是否通过)
    cases.append(("配置完全相同 → 身份相同", BD.build_id(gen, BD.build_config("esp32s3_n8r8", prof, "uart", copy.deepcopy(tc))) == base))

    def changed(name, fn):
        p2, t2 = copy.deepcopy(prof), copy.deepcopy(tc)
        fn(p2, t2)
        cases.append((f"改 {name} → 身份变化", BD.build_id(gen, BD.build_config("esp32s3_n8r8", p2, "uart", t2)) != base))
    changed("FQBN 选项（PSRAM）", lambda p, t: t["options"].update(PSRAM="disabled"))
    changed("标记引脚", lambda p, t: p.update(marker_pins=[4, 5, 6, 8]))
    changed("UART 引脚", lambda p, t: p["uart"].update(tx=43))
    changed("波特率", lambda p, t: p["uart"].update(baud=460800))
    changed("主频", lambda p, t: t["options"].update(CPUFreq="160"))
    changed("esp32 核心版本", lambda p, t: t.update(core_version="3.3.11"))
    changed("arduino-cli 版本", lambda p, t: t.update(cli_version="1.5.0"))
    cases.append(("改通信口 → 身份变化", BD.build_id(gen, BD.build_config("esp32s3_n8r8", prof, "usb", tc)) != base))
    for name, ok in cases:
        print(("[通过] " if ok else "[失败] ") + name)
    ok = all(c[1] for c in cases)
    print(f"{sum(c[1] for c in cases)}/{len(cases)} 通过")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
