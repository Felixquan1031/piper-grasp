#!/usr/bin/env python3
"""Keep the Realtek Joy-Con USB adapter out of runtime autosuspend."""

from pathlib import Path
import os
import subprocess


USB_ROOT = Path("/sys/bus/usb/devices")
RULE_PATH = Path("/etc/udev/rules.d/99-eye-in-hand-joycon-bluetooth-power.rules")
RULES = '''# Realtek RTL8761BU Bluetooth only; keep it awake for Joy-Con reconnects.
ACTION=="add|bind|change", SUBSYSTEM=="usb", ATTR{idVendor}=="0bda", ATTR{idProduct}=="a725", TEST=="power/control", ATTR{power/control}="on"
'''


def main() -> None:
    if os.geteuid() != 0:
        raise SystemExit("请使用 sudo /usr/bin/python3 运行；安装 USB 电源规则需要管理员权限。")
    if RULE_PATH.exists() and RULE_PATH.read_text() != RULES:
        raise SystemExit(f"规则文件已存在且内容不同，未覆盖：{RULE_PATH}")

    RULE_PATH.write_text(RULES)
    RULE_PATH.chmod(0o644)
    subprocess.run(["/usr/bin/udevadm", "control", "--reload-rules"], check=True)
    updated = 0
    for device in USB_ROOT.iterdir():
        try:
            matches = (device / "idVendor").read_text().strip() == "0bda" and (
                device / "idProduct"
            ).read_text().strip() == "a725"
        except FileNotFoundError:
            continue
        if not matches:
            continue
        control = device / "power/control"
        control.write_text("on\n")
        if control.read_text().strip() != "on":
            raise RuntimeError(f"未能禁用 USB 自动休眠：{device}")
        print(f"{device.name}: power/control=on")
        updated += 1

    print(f"已安装 {RULE_PATH}；已更新 {updated} 个 Realtek 0bda:a725 接收器。")
    if not updated:
        print("当前未插入该型号接收器；下次插入时自动应用。")


if __name__ == "__main__":
    main()
