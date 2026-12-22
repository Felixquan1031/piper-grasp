#!/usr/bin/env bash
set -euo pipefail

script_path="$(readlink -f "${BASH_SOURCE[0]}")"
sample_dir="$(dirname "$script_path")"
project_dir="$(cd "$sample_dir/../.." && pwd)"

if (($#)); then
    echo "用法：bash 外卖袋抓取放置回零.sh" >&2
    exit 2
fi

# Keep the historical entry point while delegating sequencing, stage logs and
# fail-closed behavior to the maintained toolkit.
exec "$project_dir/gbag3-cycle" --execute
