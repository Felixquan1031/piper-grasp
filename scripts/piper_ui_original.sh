#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1
cd /home/user/Piper_sdk_ui
lock_file="/home/user/Eye in hand/.piper-ui.lock"
exec flock -n "$lock_file" /home/user/miniforge3/envs/piper_sdk_ui/bin/python piper_ui.py
