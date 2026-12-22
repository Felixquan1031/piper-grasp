#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
.venv/bin/python -m venv --without-pip .vision-venv
.venv/bin/python -m pip --python .vision-venv/bin/python install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip --python .vision-venv/bin/python install transformers==4.57.1 safetensors==0.6.2
.venv/bin/python scripts/setup_multiclass_models.py
