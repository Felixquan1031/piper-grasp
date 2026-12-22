#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
exec flock -n "$project_dir/.piper-ui.lock" /home/user/miniforge3/envs/piper_sdk_ui/bin/python "$project_dir/ui/piper_calibration_control.py" "$@"
