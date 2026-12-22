#!/usr/bin/env bash
set -euo pipefail
script_path="$(readlink -f "${BASH_SOURCE[0]}")"
sample_dir="$(dirname "$script_path")"
project_dir="$(cd "$sample_dir/../.." && pwd)"
cd "$project_dir"
exec "$project_dir/.venv/bin/python" "$sample_dir/bottle_pick.py" "$@"
