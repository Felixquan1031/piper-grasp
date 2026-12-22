#!/usr/bin/env bash
# Private planning channel only. Starts no project process on the robot.
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/.."
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
peer=go2arm
local_dir=$(mktemp -d /tmp/go2-plan.XXXXXXXX)
options=(-T -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=8 -o ServerAliveCountMax=3)
remote_dir=
host_pid=
forward_pid=
cleanup() {
    trap - EXIT INT TERM
    if [[ -n $forward_pid ]]; then kill "$forward_pid" 2>/dev/null || true; wait "$forward_pid" || true; fi
    if [[ -n $host_pid ]]; then kill "$host_pid" 2>/dev/null || true; wait "$host_pid" || true; fi
    if [[ $remote_dir =~ ^/tmp/go2-plan\.[A-Za-z0-9]{8}$ ]]; then
        ssh "${options[@]}" "$peer" "rm -f '$remote_dir/plan.sock' && rmdir '$remote_dir'" || true
    fi
    rm -f "$local_dir/plan.sock"
    rmdir "$local_dir"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
remote_dir=$(ssh "${options[@]}" "$peer" 'umask 077; mktemp -d /tmp/go2-plan.XXXXXXXX')
[[ $remote_dir =~ ^/tmp/go2-plan\.[A-Za-z0-9]{8}$ ]] || exit 1
root="results/go2_gpu_link/$(date +%Y%m%d_%H%M%S)_${local_dir##*.}"
echo "本机记录 $root"
.venv/bin/python -Bu scripts/go2_gpu_host.py "$local_dir/plan.sock" "$root" --idle 1200 &
host_pid=$!
for _ in {1..200}; do
    kill -0 "$host_pid"
    [[ -S $local_dir/plan.sock ]] && break
    sleep .1
done
[[ -S $local_dir/plan.sock ]]
ssh "${options[@]}" -o ExitOnForwardFailure=yes -R "$remote_dir/plan.sock:$local_dir/plan.sock" "$peer" \
    "test -S '$remote_dir/plan.sock' && echo 'Jetson GPU 通道 $remote_dir/plan.sock' && exec cat >/dev/null" < <(while kill -0 "$host_pid" 2>/dev/null; do sleep 2; echo ok; done) &
forward_pid=$!
wait -n "$host_pid" "$forward_pid"

