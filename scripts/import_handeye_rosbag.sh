#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
set -u
export PYTHONPATH="/home/user/Eye in hand/src${PYTHONPATH:+:$PYTHONPATH}"
exec /usr/bin/python3 "/home/user/Eye in hand/scripts/import_handeye_rosbag.py" "$@"
