#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if ! python3 -m venv "$project_dir/.venv"; then
  python3 -m venv --without-pip "$project_dir/.venv"
  site_packages="$("$project_dir/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  python3 -m pip install --target "$site_packages" pip setuptools wheel
fi
if [[ -f "$project_dir/requirements-local.lock.txt" ]]; then
  "$project_dir/.venv/bin/python" -m pip install -r "$project_dir/requirements-local.lock.txt"
fi
"$project_dir/.venv/bin/python" -m pip install -e "$project_dir[hardware,grasp,test]"

echo "安装完成。运行：source '$project_dir/.venv/bin/activate'"
echo "USB 和 CAN 主机设置：sudo bash '$project_dir/scripts/setup_host.sh'"
echo "GMSL2 部署时仍需按解串器和 JetPack 版本安装 Orbbec G300 内核驱动。"
