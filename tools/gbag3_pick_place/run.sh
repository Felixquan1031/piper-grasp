#!/usr/bin/env bash
set -euo pipefail

tool_dir="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
project_dir="$(cd "$tool_dir/../.." && pwd)"
exec "$project_dir/.venv/bin/python" "$tool_dir/cycle.py" "$@"
