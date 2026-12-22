#!/usr/bin/env bash
set -Eeo pipefail

project_dir="/home/user/Eye in hand"
workspace="/home/user/piper_ros_ws"
bag_root="$project_dir/data/rosbags"
session_name="${1:-handeye_$(date +%Y%m%d_%H%M%S)}"
color_fps="${HAND_EYE_COLOR_FPS:-10}"
bag_path="$bag_root/$session_name"
log_dir="$project_dir/results/ros2_logs/$session_name"

source /opt/ros/humble/setup.bash
source "$workspace/install/setup.bash"
set -u

mkdir -p "$bag_root" "$log_dir"
if [[ -e "$bag_path" ]]; then
    echo "拒绝覆盖已有 ROSbag：$bag_path" >&2
    exit 2
fi

camera_pid=""
piper_pid=""
bag_pid=""
monitor_pid=""
stream_failure_file="$log_dir/stream_failure.txt"

publisher_count() {
    local topic="$1"
    ros2 topic info "$topic" 2>/dev/null \
        | awk -F: '/Publisher count/{gsub(/[[:space:]]/, "", $2); print $2}'
}

wait_for_publisher() {
    local topic="$1"
    local timeout_s="$2"
    local deadline=$((SECONDS + timeout_s))
    while (( SECONDS < deadline )); do
        if [[ "$(publisher_count "$topic")" =~ ^[1-9][0-9]*$ ]]; then
            return 0
        fi
        sleep 0.25
    done
    echo "等待话题超时：$topic" >&2
    return 1
}

cleanup() {
    trap - EXIT INT TERM
    set +e
    for pid in "$monitor_pid" "$bag_pid" "$piper_pid" "$camera_pid"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            # ros2 launch/background shells can inherit SIGINT as ignored.
            # Only rosbag needs SIGINT to flush; launch handles SIGTERM.
            if [[ "$pid" == "$bag_pid" ]]; then
                kill -INT "$pid" 2>/dev/null
            else
                kill -TERM "$pid" 2>/dev/null
            fi
        fi
    done
    for pid in "$monitor_pid" "$bag_pid" "$piper_pid" "$camera_pid"; do
        if [[ -n "$pid" ]]; then
            wait "$pid" 2>/dev/null
        fi
    done
    echo "ROS 节点已关闭。"
}
trap cleanup EXIT INT TERM

if ! [[ "$(publisher_count /camera/color/image_raw/compressed)" =~ ^[1-9][0-9]*$ ]]; then
    ros2 launch orbbec_camera gemini305_g.launch.py \
        color_fps:="$color_fps" enable_depth:=false \
        enable_point_cloud:=false enable_colored_point_cloud:=false \
        >"$log_dir/camera.log" 2>&1 &
    camera_pid=$!
fi
wait_for_publisher /camera/color/image_raw/compressed 25
wait_for_publisher /camera/color/camera_info 10

if ! [[ "$(publisher_count /end_pose_stamped)" =~ ^[1-9][0-9]*$ ]]; then
    # auto_enable=false is deliberate: this process only republishes feedback.
    ros2 launch piper start_single_piper.launch.py \
        can_port:=can0 auto_enable:=false gripper_exist:=true gripper_val_mutiple:=1 \
        >"$log_dir/piper.log" 2>&1 &
    piper_pid=$!
fi
wait_for_publisher /end_pose_stamped 12
wait_for_publisher /joint_states_feedback 12

echo ""
echo "开始录制手眼标定数据：$bag_path"
echo "请使用‘PiPER 标定小步控制’调整姿态；每个姿态完全静止至少 2 秒。"
echo "建议采集 20–25 个多轴姿态。完成后在本终端按 Ctrl+C。"
echo "piper_ros 使用 auto_enable=false，不会自动使能或运动。"
echo ""

rm -f "$stream_failure_file"
ros2 bag record \
    --output "$bag_path" \
    --max-cache-size 268435456 \
    /camera/color/image_raw/compressed \
    /camera/color/camera_info \
    /camera/color/metadata \
    /end_pose \
    /end_pose_stamped \
    /joint_states_feedback \
    /arm_status &
bag_pid=$!

# rosbag remains subscribed if a publisher disappears. Monitor the four
# essential streams and close the bag instead of silently recording half of a
# hand-eye pair.
(
    consecutive_failures=0
    while kill -0 "$bag_pid" 2>/dev/null; do
        missing=()
        for topic in /camera/color/image_raw/compressed /end_pose_stamped /joint_states_feedback /arm_status; do
            if ! [[ "$(publisher_count "$topic")" =~ ^[1-9][0-9]*$ ]]; then
                missing+=("$topic")
            fi
        done
        if (( ${#missing[@]} )); then
            consecutive_failures=$((consecutive_failures + 1))
        else
            consecutive_failures=0
        fi
        if (( consecutive_failures >= 3 )); then
            printf '录制自动终止：连续 3 秒缺少发布者：%s\n' "${missing[*]}" \
                | tee "$stream_failure_file" >&2
            kill -INT "$bag_pid" 2>/dev/null
            break
        fi
        sleep 1
    done
) &
monitor_pid=$!

bag_status=0
wait "$bag_pid" || bag_status=$?
bag_pid=""
kill -INT "$monitor_pid" 2>/dev/null || true
wait "$monitor_pid" 2>/dev/null || true
monitor_pid=""

echo "ROSbag 已保存：$bag_path"
ros2 bag info "$bag_path"
if [[ -s "$stream_failure_file" ]]; then
    echo "本次 ROSbag 不可用于标定；请解决上述话题中断后重新录制。" >&2
    exit 3
fi
exit "$bag_status"
