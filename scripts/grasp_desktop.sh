#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
export PYTHONNOUSERSITE=1
mkdir -p runtime/grasp
exec "$project_dir/.venv/bin/python" "$project_dir/ui/grasp_desktop.py" "$@" >> "$project_dir/runtime/grasp/desktop.log" 2>&1
