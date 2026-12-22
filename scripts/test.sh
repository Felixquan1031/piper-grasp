#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
# 防止已 source 的 ROS 2 环境向 pytest 注入与本项目无关的插件。
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$project_dir/.venv/bin/pytest" -q

