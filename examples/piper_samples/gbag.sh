#!/usr/bin/env bash
set -euo pipefail
script_path="$(readlink -f "${BASH_SOURCE[0]}")"
sample_dir="$(dirname "$script_path")"
project_dir="$(cd "$sample_dir/../.." && pwd)"
cd "$project_dir"
# Tiny collision matrices should not fan out across all CPU cores while CAN
# feedback is being monitored.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$project_dir/.venv/bin/python" "$sample_dir/gbag.py" "$@"
