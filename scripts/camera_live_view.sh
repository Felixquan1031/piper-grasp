#!/usr/bin/env bash
set -Eeo pipefail
source /opt/ros/humble/setup.bash
set -u

project_dir="/home/user/Eye in hand"
log_dir="$project_dir/results/ros2_logs"
mkdir -p "$log_dir"
camera_pid=""
viewer_pid=""
takeover_file="$project_dir/runtime/grasp/camera_takeover.request"
rm -f "$takeover_file"

publisher_count() {
    ros2 topic info /camera/color/image_raw 2>/dev/null \
        | awk -F: '/Publisher count/{gsub(/[[:space:]]/, "", $2); print $2}'
}

cleanup() {
    trap - EXIT INT TERM
    for child_pid in "$viewer_pid" "$camera_pid"; do
        if [[ -n "$child_pid" ]] && kill -0 "$child_pid" 2>/dev/null; then
            kill -TERM "$child_pid" 2>/dev/null || true
            for _ in {1..20}; do
                kill -0 "$child_pid" 2>/dev/null || break
                sleep 0.05
            done
            if kill -0 "$child_pid" 2>/dev/null; then
                kill -KILL "$child_pid" 2>/dev/null || true
            fi
            wait "$child_pid" 2>/dev/null || true
        fi
    done
    rm -f "$takeover_file"
}
trap cleanup EXIT INT TERM

if ! [[ "$(publisher_count)" =~ ^[1-9][0-9]*$ ]]; then
    ros2 launch orbbec_camera gemini305_g.launch.py \
        color_fps:="${HAND_EYE_COLOR_FPS:-10}" enable_depth:=false \
        enable_point_cloud:=false enable_colored_point_cloud:=false \
        >"$log_dir/camera_live_view.log" 2>&1 &
    camera_pid=$!
    deadline=$((SECONDS + 25))
    while (( SECONDS < deadline )); do
        if [[ "$(publisher_count)" =~ ^[1-9][0-9]*$ ]]; then
            break
        fi
        if ! kill -0 "$camera_pid" 2>/dev/null; then
            echo "Gemini 305g ROS 节点启动失败，请查看 $log_dir/camera_live_view.log" >&2
            exit 2
        fi
        sleep 0.25
    done
fi

if ! [[ "$(publisher_count)" =~ ^[1-9][0-9]*$ ]]; then
    echo "等待彩色图像话题超时。" >&2
    exit 3
fi

export QT_QPA_PLATFORM=xcb
/opt/ros/humble/lib/rqt_image_view/rqt_image_view \
    --force-discover /camera/color/image_raw &
viewer_pid=$!

while kill -0 "$viewer_pid" 2>/dev/null; do
    if [[ -e "$takeover_file" ]]; then
        echo "RGB-D 任务正在接管相机，自动关闭 ROS 预览。"
        exit 0
    fi
    sleep 0.1
done

set +e
wait "$viewer_pid"
viewer_status=$?
set -e
exit "$viewer_status"
