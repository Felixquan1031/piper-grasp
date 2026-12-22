"""Thin, lazy-imported adapters for PiPER and Orbbec hardware."""

from __future__ import annotations

from piper_gripper import sdk as jaw_sdk
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .transforms import pose_xyz_deg_to_transform, transform_to_pose_xyz_deg


class HardwareUnavailable(RuntimeError):
    pass


def orbbec_distortion_to_opencv(distortion) -> np.ndarray:
    """Keep the rational denominator, in OpenCV's documented coefficient order."""
    names = ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')
    values = np.array([getattr(distortion, name) for name in names], dtype=np.float64)
    if not np.isfinite(values).all():
        raise HardwareUnavailable('相机畸变参数包含非有限值')
    return values


@dataclass
class RGBDFrame:
    color_bgr: np.ndarray
    depth_m: np.ndarray | None
    camera_matrix: np.ndarray
    distortion: np.ndarray
    timestamp_s: float


def _orbbec_color_to_bgr(frame, ob) -> np.ndarray | None:
    width, height = frame.get_width(), frame.get_height()
    data = np.asanyarray(frame.get_data())
    fmt = frame.get_format()
    if fmt == ob.OBFormat.RGB:
        return cv2.cvtColor(np.resize(data, (height, width, 3)), cv2.COLOR_RGB2BGR)
    if fmt == ob.OBFormat.BGR:
        return np.resize(data, (height, width, 3)).copy()
    if fmt == ob.OBFormat.MJPG:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    if fmt == ob.OBFormat.YUYV:
        raw = np.resize(data, (height, width, 2))
        return cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_YUYV)
    if fmt == ob.OBFormat.UYVY:
        raw = np.resize(data, (height, width, 2))
        return cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_UYVY)
    return None


class OrbbecCamera:
    def __init__(self, timeout_ms: int = 1000, align_depth: bool = False):
        self.timeout_ms = timeout_ms
        self.align_depth = align_depth
        self.pipeline = None
        self.align_filter = None
        self.camera_matrix = None
        self.distortion = None
        self.factory_distortion = None
        self.distortion_policy = "factory"
        self.device_info = {}

    def start(self) -> "OrbbecCamera":
        try:
            import pyorbbecsdk as ob
        except ImportError as exc:
            raise HardwareUnavailable(
                "未安装 pyorbbecsdk2；请执行 pip install -e '.[hardware]'"
            ) from exc
        self.ob = ob
        try:
            context = ob.Context()
            devices = context.query_devices()
            if devices.get_count() == 0:
                raise HardwareUnavailable("Orbbec SDK 未发现相机")
            info = devices.get_device_by_index(0).get_device_info()
            for key, getter in (
                ("name", "get_name"),
                ("serial", "get_serial_number"),
                ("firmware", "get_firmware_version"),
                ("connection", "get_connection_type"),
            ):
                try:
                    self.device_info[key] = str(getattr(info, getter)())
                except Exception:
                    self.device_info[key] = "unknown"
            self.pipeline = ob.Pipeline()
            config = ob.Config()
            for sensor in (ob.OBSensorType.DEPTH_SENSOR, ob.OBSensorType.COLOR_SENSOR):
                profiles = self.pipeline.get_stream_profile_list(sensor)
                config.enable_stream(profiles.get_default_video_stream_profile())
            self.pipeline.start(config)
            first = None
            for _ in range(10):
                first = self.pipeline.wait_for_frames(self.timeout_ms)
                if first is not None:
                    break
            if first is None:
                raise HardwareUnavailable("相机已打开，但未收到 RGB-D 帧")
            params = self.pipeline.get_camera_param()
            intr = params.rgb_intrinsic
            dist = params.rgb_distortion
            self.camera_matrix = np.array(
                [[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            self.factory_distortion = orbbec_distortion_to_opencv(dist)
            self.distortion = self.factory_distortion.copy()
            self.distortion_policy = "factory_rational_8"
            if self.align_depth:
                self.align_filter = ob.AlignFilter(ob.OBStreamType.COLOR_STREAM)
            return self
        except HardwareUnavailable:
            self.stop()
            raise
        except Exception as exc:
            self.stop()
            raise HardwareUnavailable(f"Orbbec 相机启动失败: {exc}") from exc

    def read(self) -> RGBDFrame:
        if self.pipeline is None:
            raise RuntimeError("camera is not started")
        deadline = time.monotonic() + max(3.0, self.timeout_ms / 1000.0 * 10)
        last_problem = "等待相机帧超时"
        while time.monotonic() < deadline:
            frames = self.pipeline.wait_for_frames(self.timeout_ms)
            if frames is None:
                continue
            if self.align_filter is not None:
                processed = self.align_filter.process(frames)
                if processed is None:
                    last_problem = "深度到彩色对齐失败"
                    continue
                frames = processed.as_frame_set()
            color_frame = frames.get_color_frame()
            if color_frame is None:
                last_problem = "帧组中暂时没有彩色帧"
                continue
            color = _orbbec_color_to_bgr(color_frame, self.ob)
            if color is None:
                raise HardwareUnavailable(f"不支持的彩色格式: {color_frame.get_format()}")
            depth_m = None
            depth_frame = frames.get_depth_frame()
            if depth_frame is not None:
                raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
                raw = raw.reshape(depth_frame.get_height(), depth_frame.get_width())
                depth_m = raw.astype(np.float32) * float(depth_frame.get_depth_scale()) / 1000.0
            return RGBDFrame(
                color_bgr=color,
                depth_m=depth_m,
                camera_matrix=self.camera_matrix.copy(),
                distortion=self.distortion.copy(),
                timestamp_s=time.time(),
            )
        raise HardwareUnavailable(last_problem)

    def stop(self) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()


class PiperRobot:
    def __init__(
        self,
        can_interface: str = "can0",
        dh_is_offset: int = 0,
        feedback_samples: int = 8,
        feedback_interval_s: float = 0.02,
    ):
        try:
            from piper_sdk import C_PiperForwardKinematics, C_PiperInterface_V2
        except ImportError as exc:
            raise HardwareUnavailable(
                "未安装 piper-sdk；请执行 pip install -e '.[hardware]'"
            ) from exc
        try:
            self.piper = C_PiperInterface_V2(
                can_interface, judge_flag=False, dh_is_offset=dh_is_offset
            )
            self.piper.ConnectPort()
        except Exception as exc:
            raise HardwareUnavailable(f"PiPER 连接 {can_interface} 失败: {exc}") from exc
        self.feedback_samples = feedback_samples
        self.feedback_interval_s = feedback_interval_s
        self.dh_is_offset = dh_is_offset
        self.forward_kinematics = C_PiperForwardKinematics(dh_is_offset=dh_is_offset)
        time.sleep(0.15)

    def read_pose(self) -> dict:
        poses = []
        joints = []
        timestamps = []
        joint_timestamps = []
        for _ in range(self.feedback_samples):
            msg = self.piper.GetArmEndPoseMsgs()
            joint_msg = self.piper.GetArmJointMsgs()
            p = msg.end_pose
            j = joint_msg.joint_state
            # SDK: position 0.001 mm -> m, angle 0.001 degree -> degree.
            poses.append(np.array([
                p.X_axis / 1_000_000.0,
                p.Y_axis / 1_000_000.0,
                p.Z_axis / 1_000_000.0,
                p.RX_axis / 1000.0,
                p.RY_axis / 1000.0,
                p.RZ_axis / 1000.0,
            ]))
            joints.append(np.array([
                getattr(j, f"joint_{index}") / 1000.0 for index in range(1, 7)
            ]))
            timestamps.append(float(msg.time_stamp))
            joint_timestamps.append(float(joint_msg.time_stamp))
            time.sleep(self.feedback_interval_s)
        values = np.stack(poses)
        joint_values = np.stack(joints)
        spread_mm = float(np.max(np.linalg.norm(values[:, :3] - values[-1, :3], axis=1)) * 1000)
        spread_deg = float(np.max(np.linalg.norm(values[:, 3:] - values[-1, 3:], axis=1)))
        pose = np.median(values, axis=0)
        joint_deg = np.median(joint_values, axis=0)
        timestamp_span_s = timestamps[-1] - timestamps[0]
        joint_timestamp_span_s = joint_timestamps[-1] - joint_timestamps[0]
        feedback_age_s = time.time() - timestamps[-1]
        joint_feedback_age_s = time.time() - joint_timestamps[-1]
        if timestamp_span_s < 0.01 or joint_timestamp_span_s < 0.01:
            raise HardwareUnavailable(
                "PiPER CAN 反馈时间戳没有更新；CAN 可能在程序启动后被重新激活。"
                "关闭本采集窗口，确认 can0 已启动后重新打开；采集期间不要点击 "
                "Activate CAN Port/Reset。"
            )
        if feedback_age_s > 1.0 or joint_feedback_age_s > 1.0:
            raise HardwareUnavailable(
                f"PiPER CAN 反馈已过期（末端 {feedback_age_s:.2f}s，"
                f"关节 {joint_feedback_age_s:.2f}s）；拒绝保存不同步样本。"
            )
        fk_pose = np.asarray(
            self.forward_kinematics.CalFK(np.deg2rad(joint_deg))[-1],
            dtype=np.float64,
        )
        fk_pose[:3] /= 1000.0
        return {
            "pose_xyz_deg": pose,
            "T_base_gripper": pose_xyz_deg_to_transform(pose),
            "feedback_timestamp_s": timestamps[-1],
            "joint_feedback_timestamp_s": joint_timestamps[-1],
            "feedback_timestamp_span_s": timestamp_span_s,
            "feedback_age_s": feedback_age_s,
            "position_spread_mm": spread_mm,
            "angle_spread_deg": spread_deg,
            "joint_deg": joint_deg,
            "fk_pose_xyz_deg": fk_pose,
            "T_base_gripper_fk": pose_xyz_deg_to_transform(fk_pose),
        }

    def enable(self, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.piper.EnablePiper():
                return
            time.sleep(0.02)
        raise HardwareUnavailable("PiPER 在超时前未成功使能")

    def gripper(self, opening_mm: float, effort_nm: float) -> None:
        jaw_sdk.position(self.piper, opening_mm, effort_nm)

    def move_transform(self, T_base_gripper: np.ndarray, speed_percent: int = 20,
                       timeout_s: float = 20.0) -> None:
        pose = transform_to_pose_xyz_deg(T_base_gripper)
        target = np.r_[pose[:3] * 1_000_000.0, pose[3:] * 1000.0].round().astype(int)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.piper.MotionCtrl_2(0x01, 0x00, int(speed_percent), 0x00)
            self.piper.EndPoseCtrl(*target.tolist())
            actual = self.read_pose()["pose_xyz_deg"]
            position_error_mm = np.linalg.norm(actual[:3] - pose[:3]) * 1000.0
            angle_error_deg = np.linalg.norm(
                (actual[3:] - pose[3:] + 180.0) % 360.0 - 180.0
            )
            if position_error_mm < 2.0 and angle_error_deg < 2.0:
                return
        raise TimeoutError("PiPER 未在规定时间内到达目标位姿")
