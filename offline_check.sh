#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=src:scripts:examples/piper_samples OPENBLAS_NUM_THREADS=1
"${PYTHON:-python3}" -B -m pytest -q -rs -p no:cacheprovider tests/test_{transforms,bag_geometry_candidates,bag_return_path,bottle_active_surface,motion_transitions,high_table_registration,high_table_feedback_policy,high_table_task}.py
