"""Read-only approach demonstrations and the local ACT observation contract.

This module has no robot, camera-owner, torch or LeRobot dependency. The caller
supplies a read-only snapshot function; recording never sends motion commands.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np


SCHEMA_VERSION = 1
FPS = 20
IMAGE_SIZE = (512, 320)  # width, height; preserves the calibrated 848:530 ratio
STATE_NAMES = [f"J{i}_rad" for i in range(1, 7)] + ["gripper_feedback_mm"]
ACTION_NAMES = [f"J{i}_rad" for i in range(1, 7)]
MAX_SENSOR_AGE_S = .15


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    return value


def fingerprint(value):
    raw = json.dumps(json_value(value), sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def write_metadata(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def observation_contract(calibration_fingerprint, fps=FPS):
    return {
        "schema_version": SCHEMA_VERSION,
        "policy_scope": "bottle_open_gripper_approach_only",
        "fps": fps,
        "image_size_wh": list(IMAGE_SIZE),
        "image_feature": "observation.images.wrist",
        "state_names": list(STATE_NAMES),
        "action_names": list(ACTION_NAMES),
        "action_source": "next_measured_joint_pose",
        "action_units": "radians",
        "gripper_units": "SDK_feedback_mm_not_physical_finger_gap",
        "calibration_fingerprint": calibration_fingerprint,
    }


class ApproachRecorder:
    """Record fresh RGB/encoders on a worker, then label after the whole cycle.

    A sensor/write error rejects this demonstration. The normal motion guards
    remain responsible for the robot; this worker never controls or stops it.
    """

    def __init__(self, directory, snapshot, *, calibration, task_config,
                 camera_metadata=None, camera_source=None, opening_mm, fps=FPS):
        if isinstance(fps, bool) or not isinstance(fps, int) or not 10 <= fps <= 30:
            raise ValueError("ACT 采集频率必须是 10–30 Hz 的整数")
        self.directory = Path(directory)
        self.snapshot = snapshot
        self.fps = fps
        self.opening_mm = float(opening_mm)
        if not np.isfinite(self.opening_mm):
            raise ValueError("ACT 采集开口反馈无效")
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "images").mkdir()
        self.stream = (self.directory / "samples.jsonl").open("x", encoding="utf-8")
        self.quit = threading.Event()
        self.thread = None
        self.count = 0
        self.duplicates = 0
        self.error = None
        self.first_stamp = None
        self.last_stamp = None
        self.max_gap_s = 0.
        self.stopped = False
        self.finalized = False
        self.metadata = {
            **observation_contract(fingerprint(calibration), fps),
            "status": "recording", "grasp_verified": False,
            "started_at_s": time.time(),
            "phase_start": "after_open_before_prepare_or_approach",
            "phase_end": "settled_grasp_pose_before_closure",
            "max_sensor_age_s": MAX_SENSOR_AGE_S,
            "max_sample_gap_s": 3 / fps + .01,
            "minimum_samples": fps,
            "task_config_fingerprint": fingerprint(task_config),
            "task_config": json_value(task_config),
            "camera_metadata": json_value(camera_metadata or {}),
            "camera_source": camera_source,
            "opening_feedback_mm": self.opening_mm,
        }
        write_metadata(self.directory / "episode.json", self.metadata)

    def start(self):
        if self.thread is not None or self.stopped:
            raise RuntimeError("ACT 采集不能重复启动")
        # A synchronous first sample checks the destination and sensors before
        # the first approach command. Subsequent samples run off the motion loop.
        try:
            self.sample_once()
        except Exception as error:
            self.error = str(error)
            self.finish(False, "采集启动失败")
            raise
        self.thread = threading.Thread(target=self._loop, name="bottle-act-recorder", daemon=True)
        self.thread.start()
        return self

    def sample_once(self):
        sample = self.snapshot()
        now = float(sample["read_time_s"])
        stamp = float(sample["camera_timestamp_s"])
        joint_stamp = float(sample["joint_timestamp_s"])
        grip = sample["gripper"]
        grip_stamp = float(grip["timestamp_s"])
        stamps = np.asarray([stamp, joint_stamp, grip_stamp, *sample["state_timestamps_s"]], float)
        if (not np.isfinite(now) or not np.isfinite(stamps).all()
                or np.any(stamps <= 0) or np.any(now - stamps < 0)
                or np.any(now - stamps > MAX_SENSOR_AGE_S)):
            raise ValueError("ACT 图像/关节/夹爪反馈未同步更新（允许延迟 150 ms）")
        if not grip["enabled"] or int(grip["status_code"]) & 0x3f:
            raise ValueError("ACT 采集时夹爪失能或驱动异常")
        q = np.asarray(sample["joints_deg"], float)
        opening, effort = float(grip["opening_mm"]), float(grip["effort_nm"])
        if q.shape != (6,) or not np.isfinite(q).all() or not np.isfinite([opening, effort]).all():
            raise ValueError("ACT 关节或夹爪反馈不是有限数值")
        if abs(opening - self.opening_mm) > 2:
            raise ValueError("ACT 接近采集期间夹爪开口变化超过 2 mm")
        color = np.asarray(sample["color_bgr"])
        if color.shape != (530, 848, 3) or color.dtype != np.uint8:
            raise ValueError("ACT 需要已标定相机的 848×530 BGR 图像")
        if self.last_stamp is not None:
            if stamp < self.last_stamp:
                raise ValueError("ACT 相机时间戳倒退")
            if stamp == self.last_stamp:
                self.duplicates += 1
                return False
            gap = stamp - self.last_stamp
            self.max_gap_s = max(self.max_gap_s, gap)
            if gap > self.metadata["max_sample_gap_s"]:
                raise ValueError("ACT 采集丢帧间隔过大，本轮不进入训练集")
        if self.first_stamp is None:
            self.first_stamp = stamp
        filename = f"images/{self.count:06d}.jpg"
        resized = cv2.resize(color, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(self.directory / filename), resized, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError("ACT 图像写入失败")
        row = {
            "frame_index": self.count, "time_s": stamp - self.first_stamp,
            "camera_timestamp_s": stamp, "joint_timestamp_s": joint_stamp,
            "gripper_timestamp_s": grip_stamp,
            "joint_time_s": joint_stamp - self.first_stamp,
            "gripper_time_s": grip_stamp - self.first_stamp,
            "read_time_s": now, "state_timestamps_s": stamps[3:].tolist(),
            "joint_rad": np.deg2rad(q).tolist(), "gripper_feedback_mm": opening,
            "gripper_effort_nm": effort, "image": filename,
        }
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.stream.flush()
        self.count += 1
        self.last_stamp = stamp
        return True

    def _loop(self):
        deadline = time.monotonic() + 1 / self.fps
        try:
            while not self.quit.wait(max(0., deadline - time.monotonic())):
                self.sample_once()
                deadline = max(deadline + 1 / self.fps, time.monotonic())
        except Exception as error:
            self.error = str(error)
            self.quit.set()

    def stop(self):
        if self.stopped:
            return
        self.quit.set()
        if self.thread is not None:
            # The supplied snapshot reads cached SDK messages and the existing
            # camera; join before disconnecting CAN or starting closure.
            self.thread.join()
        if self.error is None:
            try:
                self.sample_once()  # preserve the settled endpoint if it is a new frame
            except Exception as error:
                self.error = str(error)
        self.stream.close()
        self.stopped = True
        self.metadata.update(status="awaiting_grasp_verification", sample_count=self.count,
                             duplicate_frames_skipped=self.duplicates,
                             max_observed_gap_s=self.max_gap_s, recording_error=self.error,
                             approach_finished_at_s=time.time())
        write_metadata(self.directory / "episode.json", self.metadata)

    def finish(self, success, reason="", evidence=None):
        if self.finalized:
            return self.metadata
        self.stop()
        valid = self.error is None and self.count >= self.metadata["minimum_samples"]
        accepted = bool(success and valid)
        rejection = self.error or ("接近段有效帧少于一秒" if not valid else reason)
        self.metadata.update(status="verified" if accepted else "rejected",
                             grasp_verified=accepted, rejection_reason="" if accepted else rejection,
                             verification_evidence=json_value(evidence or {}), finished_at_s=time.time())
        write_metadata(self.directory / "episode.json", self.metadata)
        self.finalized = True
        return self.metadata
