#!/usr/bin/env python3
"""Convert a PiPER/Orbbec ROSbag into this project's image session format."""

from __future__ import annotations

import argparse
import bisect
import json
import time
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation

from eye_in_hand_toolkit.board import BoardSpec, detect_charuco
from eye_in_hand_toolkit.transforms import make_transform, transform_to_pose_xyz_deg


IMAGE_TOPIC = "/camera/color/image_raw/compressed"
INFO_TOPIC = "/camera/color/camera_info"
POSE_TOPIC = "/end_pose_stamped"
JOINT_TOPIC = "/joint_states_feedback"


@dataclass
class TimedPose:
    time_s: float
    transform: np.ndarray


@dataclass
class TimedJoint:
    time_s: float
    position_rad: np.ndarray


def message_time_s(message, bag_time_ns: int) -> float:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is not None and (stamp.sec != 0 or stamp.nanosec != 0):
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9
    return float(bag_time_ns) * 1e-9


def open_reader(bag: Path):
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    topic_types = {item.name: item.type for item in reader.get_all_topics_and_types()}
    return reader, topic_types


def decode(topic: str, data, topic_types: dict[str, str]):
    return deserialize_message(data, get_message(topic_types[topic]))


def pose_transform(message) -> np.ndarray:
    pose = message.pose
    q = pose.orientation
    rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    p = pose.position
    return make_transform(rotation, [p.x, p.y, p.z])


def nearest_index(times: list[float], value: float) -> int:
    right = bisect.bisect_left(times, value)
    choices = [index for index in (right - 1, right) if 0 <= index < len(times)]
    return min(choices, key=lambda index: abs(times[index] - value))


def first_pass(bag: Path, start_time_s: float | None = None, end_time_s: float | None = None):
    reader, topic_types = open_reader(bag)
    required = {IMAGE_TOPIC, INFO_TOPIC, POSE_TOPIC, JOINT_TOPIC}
    missing = sorted(required - set(topic_types))
    if missing:
        raise ValueError("ROSbag 缺少必要话题：" + ", ".join(missing))

    image_times: list[float] = []
    poses: list[TimedPose] = []
    joints: list[TimedJoint] = []
    camera_info = None
    last_pose_time = None
    last_joint_time = None

    while reader.has_next():
        topic, data, bag_time_ns = reader.read_next()
        bag_timestamp = float(bag_time_ns) * 1e-9
        if end_time_s is not None and bag_timestamp > end_time_s + 1.0:
            break
        if topic not in required:
            continue
        message = decode(topic, data, topic_types)
        timestamp = message_time_s(message, bag_time_ns)
        if topic == INFO_TOPIC and camera_info is None:
            camera_info = message
        if start_time_s is not None and timestamp < start_time_s:
            continue
        if end_time_s is not None and timestamp > end_time_s:
            continue
        if topic == IMAGE_TOPIC:
            image_times.append(timestamp)
        elif topic == POSE_TOPIC and timestamp != last_pose_time:
            poses.append(TimedPose(timestamp, pose_transform(message)))
            last_pose_time = timestamp
        elif topic == JOINT_TOPIC and timestamp != last_joint_time:
            if len(message.position) >= 6:
                joints.append(
                    TimedJoint(timestamp, np.asarray(message.position[:6], dtype=np.float64))
                )
                last_joint_time = timestamp

    if camera_info is None:
        raise ValueError("ROSbag 中没有有效 CameraInfo")
    if not image_times or not poses or not joints:
        raise ValueError("ROSbag 中的图像、末端位姿或关节反馈为空")
    return topic_types, camera_info, image_times, poses, joints


def static_segments(
    image_times: list[float],
    joints: list[TimedJoint],
    window_s: float,
    max_span_deg: float,
    minimum_duration_s: float,
):
    joint_times = [item.time_s for item in joints]
    joint_matrix = np.stack([item.position_rad for item in joints])
    max_span_rad = np.deg2rad(max_span_deg)
    static_frames: list[tuple[float, np.ndarray]] = []

    for timestamp in image_times:
        left = bisect.bisect_left(joint_times, timestamp - window_s)
        right = bisect.bisect_right(joint_times, timestamp + window_s)
        if right - left < 3:
            continue
        window = joint_matrix[left:right]
        if float(np.max(np.ptp(window, axis=0))) <= max_span_rad:
            nearest = nearest_index(joint_times, timestamp)
            static_frames.append((timestamp, joint_matrix[nearest]))

    groups: list[list[tuple[float, np.ndarray]]] = []
    for item in static_frames:
        if not groups:
            groups.append([item])
            continue
        previous = groups[-1][-1]
        gap = item[0] - previous[0]
        pose_jump_deg = float(np.max(np.abs(np.rad2deg(item[1] - previous[1]))))
        if gap <= 0.20 and pose_jump_deg <= 0.50:
            groups[-1].append(item)
        else:
            groups.append([item])

    return [
        (group[0][0], group[-1][0], group[len(group) // 2][1])
        for group in groups
        if group[-1][0] - group[0][0] >= minimum_duration_s
    ]


def import_bag(args) -> int:
    bag = args.bag.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"输出目录非空，拒绝覆盖：{output}")

    config = yaml.safe_load(args.config.read_text())
    topic_types, camera_info, image_times, poses, joints = first_pass(
        bag, start_time_s=args.start_time, end_time_s=args.end_time
    )
    segments = static_segments(
        image_times,
        joints,
        window_s=args.static_window,
        max_span_deg=args.max_joint_span,
        minimum_duration_s=args.minimum_static_duration,
    )
    if args.motion_log is not None:
        # Only keep settled holds explicitly accepted by the acquisition run.
        # This excludes aiming, operator adjustments, and intermediate waypoints.
        events = [json.loads(line) for line in args.motion_log.read_text().splitlines() if line.strip()]
        holds = []
        for index, event in enumerate(events):
            if event.get("event") != "quality" or not event.get("quality", {}).get("accepted"):
                continue
            start = datetime.fromisoformat(event["time"]).timestamp() + 0.4
            end = next((datetime.fromisoformat(e["time"]).timestamp() - 0.4
                        for e in events[index + 1:]
                        if e.get("event") in ("move_start", "return_baseline", "complete", "abort")), None)
            if end is not None and end > start:
                holds.append((start, end))
        segments = [(max(start, a), min(end, b), q) for start, end, q in segments
                    for a, b in holds if min(end, b) - max(start, a) >= args.minimum_static_duration]
    if not segments:
        raise ValueError("没有找到满足条件的静止时间段；每个姿态应保持静止至少 2 秒")

    camera_matrix = np.asarray(camera_info.k, dtype=np.float64).reshape(3, 3)
    factory_distortion = np.asarray(camera_info.d, dtype=np.float64).reshape(-1)
    if camera_info.distortion_model not in ('plumb_bob', 'rational_polynomial'):
        raise ValueError(f'不支持的 CameraInfo 畸变模型: {camera_info.distortion_model}')
    if factory_distortion.size not in (4, 5, 8) or not np.isfinite(factory_distortion).all():
        raise ValueError('CameraInfo 畸变参数缺失或无效')
    capture_distortion = factory_distortion.copy()
    spec = BoardSpec(**config["board"])
    pose_times = [item.time_s for item in poses]
    joint_times = [item.time_s for item in joints]

    candidates = [None] * len(segments)
    reader, _ = open_reader(bag)
    segment_index = 0
    last_checked_time = -np.inf
    while reader.has_next() and segment_index < len(segments):
        topic, data, bag_time_ns = reader.read_next()
        if topic != IMAGE_TOPIC:
            continue
        message = decode(topic, data, topic_types)
        timestamp = message_time_s(message, bag_time_ns)
        if args.start_time is not None and timestamp < args.start_time:
            continue
        if args.end_time is not None and timestamp > args.end_time:
            break
        while segment_index < len(segments) and timestamp > segments[segment_index][1]:
            segment_index += 1
        if segment_index >= len(segments):
            break
        start, end, _ = segments[segment_index]
        if timestamp < start + args.settle_time or timestamp > end:
            continue
        if timestamp - last_checked_time < args.detection_interval:
            continue
        last_checked_time = timestamp
        encoded = np.frombuffer(bytes(message.data), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            continue
        detection = detect_charuco(image, spec, camera_matrix, capture_distortion)
        if detection is None:
            continue
        score = (-detection["corner_count"], detection["reprojection_rms_px"])
        current = candidates[segment_index]
        if current is None or score < current[0]:
            candidates[segment_index] = (score, timestamp, image, detection)

    output.mkdir(parents=True, exist_ok=True)
    images_dir = output / "images"
    images_dir.mkdir()
    samples = []
    accepted_joint_positions: list[np.ndarray] = []

    for segment, candidate in zip(segments, candidates):
        if candidate is None:
            continue
        _, timestamp, image, detection = candidate
        pose_index = nearest_index(pose_times, timestamp)
        joint_index = nearest_index(joint_times, timestamp)
        pose = poses[pose_index]
        joint = joints[joint_index]
        pose_delta = abs(pose.time_s - timestamp)
        joint_delta = abs(joint.time_s - timestamp)
        if max(pose_delta, joint_delta) > args.max_sync_delta:
            continue
        joint_deg = np.rad2deg(joint.position_rad)
        if accepted_joint_positions:
            separation = min(
                float(np.max(np.abs(joint_deg - previous)))
                for previous in accepted_joint_positions
            )
            if separation < args.minimum_pose_separation:
                continue

        index = len(samples) + 1
        image_name = f"images/{index:04d}.png"
        cv2.imwrite(str(output / image_name), image)
        pose_xyz_deg = transform_to_pose_xyz_deg(pose.transform)
        samples.append({
            "index": index,
            "image": image_name,
            "capture_timestamp_s": timestamp,
            "robot_feedback_timestamp_s": pose.time_s,
            "joint_feedback_timestamp_s": joint.time_s,
            "image_robot_time_delta_s": pose_delta,
            "image_joint_time_delta_s": joint_delta,
            "pose_xyz_deg": pose_xyz_deg.tolist(),
            "T_base_gripper": pose.transform.tolist(),
            "joint_deg": joint_deg.tolist(),
            "capture_reprojection_rms_px": detection["reprojection_rms_px"],
            "corner_count": detection["corner_count"],
            "source_static_segment_s": [segment[0], segment[1]],
        })
        accepted_joint_positions.append(joint_deg)

    if not samples:
        raise ValueError("静止片段中没有可同步且能识别 ChArUco 板的图像")

    metadata = {
        "schema_version": 1,
        "created_at_unix_s": time.time(),
        "source_rosbag": str(bag),
        "camera_matrix": camera_matrix.tolist(),
        "distortion": capture_distortion.tolist(),
        "factory_distortion": factory_distortion.tolist(),
        "distortion_policy": "camera_info_" + camera_info.distortion_model,
        "board": config["board"],
        "calibration": config["calibration"],
        "robot": config["robot"],
        "rosbag_import": {
            "topics": {
                "image": IMAGE_TOPIC,
                "camera_info": INFO_TOPIC,
                "end_pose": POSE_TOPIC,
                "joint_feedback": JOINT_TOPIC,
            },
            "image_message_count": len(image_times),
            "pose_message_count": len(poses),
            "joint_message_count": len(joints),
            "static_segment_count": len(segments),
            "selected_sample_count": len(samples),
            "static_window_s": args.static_window,
            "max_joint_span_deg": args.max_joint_span,
            "minimum_static_duration_s": args.minimum_static_duration,
            "settle_time_s": args.settle_time,
            "max_sync_delta_s": args.max_sync_delta,
            "start_time_s": args.start_time,
            "end_time_s": args.end_time,
        },
    }
    (output / "session.yaml").write_text(
        yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True)
    )
    with (output / "samples.jsonl").open("w") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"ROSbag 图像：{len(image_times)}")
    print(f"检测到静止片段：{len(segments)}")
    print(f"导出有效姿态：{len(samples)}")
    print(f"会话目录：{output}")
    if len(samples) < int(config["calibration"].get("min_samples", 12)):
        print("警告：有效姿态数不足，不能进行正式标定。")
        return 2
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="从 ROSbag 自动提取静止的手眼标定姿态")
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path,
        default=Path("/home/user/Eye in hand/configs/my_setup.yaml"),
    )
    parser.add_argument("--static-window", type=float, default=0.30)
    parser.add_argument("--max-joint-span", type=float, default=0.25)
    parser.add_argument("--minimum-static-duration", type=float, default=0.80)
    parser.add_argument("--settle-time", type=float, default=0.35)
    parser.add_argument("--detection-interval", type=float, default=0.10)
    parser.add_argument("--max-sync-delta", type=float, default=0.05)
    parser.add_argument("--minimum-pose-separation", type=float, default=1.0)
    parser.add_argument("--motion-log", type=Path, help="Only import accepted static holds from this acquisition log")
    parser.add_argument(
        "--start-time", type=float, default=None,
        help="Only import messages at or after this Unix timestamp (seconds)",
    )
    parser.add_argument(
        "--end-time", type=float, default=None,
        help="Only import messages at or before this Unix timestamp (seconds)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(import_bag(parse_args()))
