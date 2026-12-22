#!/usr/bin/env python3
"""Grant the active desktop user access to right Joy-Con HID/input devices."""

from pathlib import Path
import os
import subprocess


RULE_PATH = Path("/etc/udev/rules.d/70-eye-in-hand-joycon.rules")
RULES = '''# Right Joy-Con over Bluetooth: active local desktop session only.
SUBSYSTEM=="hidraw", KERNEL=="hidraw*", KERNELS=="0005:057E:2007.*", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ATTRS{id/vendor}=="057e", ATTRS{id/product}=="2007", TAG+="uaccess"
'''


def main() -> None:
    if os.geteuid() != 0:
        raise SystemExit("请使用 sudo 运行此脚本；它只安装右 Joy-Con 的设备访问规则。")
    if RULE_PATH.exists() and RULE_PATH.read_text() != RULES:
        raise SystemExit(f"规则文件已存在且内容不同，未覆盖：{RULE_PATH}")
    RULE_PATH.write_text(RULES)
    RULE_PATH.chmod(0o644)
    subprocess.run(["/usr/bin/udevadm", "control", "--reload-rules"], check=True)
    nodes = []
    for node in Path("/sys/class/hidraw").glob("hidraw*"):
        info = (node / "device/uevent").read_text()
        if "HID_ID=0005:0000057E:00002007" in info:
            nodes.append(node)
    for node in Path("/sys/class/input").glob("event*"):
        device = node / "device"
        try:
            matches = (device / "id/vendor").read_text().strip() == "057e" and (device / "id/product").read_text().strip() == "2007"
        except FileNotFoundError:
            continue
        if matches:
            nodes.append(node)
    for node in nodes:
        subprocess.run(["/usr/bin/udevadm", "trigger", "--action=add", str(node.resolve())], check=True)
    subprocess.run(["/usr/bin/udevadm", "settle", "--timeout=5"], check=True)
    print(f"已安装 {RULE_PATH}，已更新 {len(nodes)} 个右 Joy-Con 设备节点。")
    if not nodes:
        print("当前未连接右 Joy-Con；下次连接时会自动应用。")


if __name__ == "__main__":
    main()
