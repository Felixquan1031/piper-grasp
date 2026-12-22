#!/usr/bin/env bash
# Host-only setup: USB access and CAN transport. No robot SDK or motion commands.
set -euo pipefail
if [[ $EUID -ne 0 ]]; then
  echo "Run with: sudo bash '$0'"
  exit 1
fi
rule=/etc/udev/rules.d/99-eye-in-hand-gemini305g.rules
expected='SUBSYSTEM=="usb", ATTR{idVendor}=="2bc5", ATTR{idProduct}=="0842", GROUP="plugdev", MODE="0660", TAG+="uaccess"'
if [[ -f "$rule" ]] && [[ "$(cat "$rule")" != "$expected" ]]; then
  echo "Existing rule differs; refusing to overwrite: $rule" >&2
  exit 1
fi
printf '%s\n' "$expected" > "$rule"
chmod 0644 "$rule"
udevadm control --reload-rules
udevadm trigger --action=change --subsystem-match=usb --attr-match=idVendor=2bc5 --attr-match=idProduct=0842
udevadm settle
if ip -details link show can0 | grep -q 'state UP'; then
  ip -details link show can0 | grep -q 'bitrate 1000000' || {
    echo 'can0 is already active with another bitrate; leaving it unchanged.' >&2
    exit 1
  }
else
  ip link set can0 type can bitrate 1000000
  ip link set can0 up
fi
ip -details link show can0
echo 'USB permissions configured; CAN transport ready. No robot motion commands sent.'
