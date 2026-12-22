"""Safety helpers for streaming a Joy-Con pose into a PiPER endpoint command.

The module is deliberately hardware-lazy: importing it does not open CAN or
Bluetooth.  The command line entry point in ``scripts/joycon_piper_teleop.py``
is responsible for the explicit ``--execute --confirm-risk`` gate.
"""

from __future__ import annotations

from piper_gripper import sdk as jaw_sdk
import time
import warnings
import fcntl
import os
import struct
from pathlib import Path
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.spatial.transform import Rotation

from .jog_control import LIMITS_MDEG, check_state, check_targets, read_state


_ARM_STATUS_NAMES = {
    0: "正常", 1: "急停", 2: "无解", 3: "奇异点", 4: "目标角度超限",
    5: "关节通信异常", 6: "关节抱闸未打开", 7: "碰撞", 8: "拖动示教超速",
    9: "关节状态异常", 10: "其他异常", 11: "示教记录", 12: "示教执行",
    13: "示教暂停", 14: "主控过温", 15: "释放电阻过温",
}


class TeleopFeedbackError(RuntimeError):
    """A software feedback condition that fresh samples may resolve."""


class JoyconInputStaleError(RuntimeError):
    """The hand controller has not supplied a fresh input report."""


class _CalibratedStick:
    """Read the kernel's factory-calibrated axes without consuming events."""

    def __init__(self, device: str):
        name = f"Joy-Con ({'R' if device == 'right' else 'L'})"
        nodes = [node for node in Path('/sys/class/input').glob('event*')
                 if (node / 'device/name').exists()
                 and (node / 'device/name').read_text().strip() == name]
        if len(nodes) != 1:
            raise RuntimeError(f"需要一个 {name} 按键设备，当前找到 {len(nodes)} 个")
        self.path = '/dev/input/' + nodes[0].name
        self.fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
        self.axes = (3, 4) if device == 'right' else (0, 1)
        self.raw = [0, 0]
        self.normalized = np.zeros(2)

    def read(self) -> np.ndarray:
        values = []
        for index, axis in enumerate(self.axes):
            value, low, high, _, _, _ = struct.unpack(
                '6i', fcntl.ioctl(self.fd, 0x80184540 + axis, bytes(24)))
            self.raw[index] = value
            center = (low + high) / 2
            scale = high - center if value >= center else center - low
            if scale <= 0:
                raise ValueError('Joy-Con 摇杆校准范围无效')
            values.append(float(np.clip((value - center) / scale, -1, 1)))
        stick = np.asarray(values)
        radius = float(np.linalg.norm(stick))
        if radius <= .12:
            self.normalized = np.zeros(2)
        else:
            self.normalized = stick / radius * min(1., (radius - .12) / .88)
        return self.normalized.copy()

    def close(self) -> None:
        os.close(self.fd)


def check_cartesian_start(state: dict) -> None:
    """Reject the zero-joint start that failed the local Cartesian trial.

    A readable FK pose does not establish that the controller will accept it
    as an IK target. Preparing a verified working posture is a separate,
    operator-controlled joint motion; this function never moves the arm.
    """
    joints = _pose(state["joints_mdeg"], "PiPER joints")
    check_joint_feedback(joints / 1000)
    if np.max(np.abs(joints)) <= 1000.0:
        raise RuntimeError(
            "六轴仍在零位附近（各轴 ±1° 内）；该起点的末端控制尚未通过验证，"
            "本机首次测试曾触发 0x04 目标角度超限，拒绝启动。"
            "请使用 --prepare-start --execute --confirm-risk，按住允许键完成已检查的工作姿态准备，"
            "或通过已验证的关节控制准备工作姿态。"
        )


def _pose(values: Iterable[float], name: str = "pose") -> np.ndarray:
    result = np.asarray(list(values), dtype=np.float64)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain six finite values")
    return result


def check_joint_feedback(joints_deg: Iterable[float]) -> np.ndarray:
    """Allow 0.1 degree at measured boundaries; command limits stay strict."""
    joints = _pose(joints_deg, "PiPER joint feedback")
    bounds = np.asarray(LIMITS_MDEG, dtype=float) / 1000
    bad = np.flatnonzero((joints < bounds[:, 0] - 0.1 - 1e-9)
                         | (joints > bounds[:, 1] + 0.1 + 1e-9))
    if bad.size:
        detail = ", ".join(f"J{i+1}={joints[i]:.3f}° [{bounds[i,0]:g}, {bounds[i,1]:g}]°" for i in bad)
        raise TeleopFeedbackError(f"关节反馈超出名义范围超过 0.1°：{detail}")
    return joints


def _steps(values: float | Iterable[float], name: str) -> np.ndarray:
    if np.isscalar(values):
        result = np.full(3, float(values), dtype=np.float64)
    else:
        result = np.asarray(list(values), dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError(f"{name} must contain three positive finite values")
    return result


@dataclass(frozen=True)
class PoseLimits:
    """Hard Cartesian limits in ``[x,y,z,rx,ry,rz]`` metres/degrees."""

    minimum: tuple[float, ...]
    maximum: tuple[float, ...]

    def __post_init__(self) -> None:
        minimum = _pose(self.minimum, "minimum")
        maximum = _pose(self.maximum, "maximum")
        if np.any(minimum >= maximum):
            raise ValueError("each pose minimum must be smaller than its maximum")
        object.__setattr__(self, "minimum", tuple(float(value) for value in minimum))
        object.__setattr__(self, "maximum", tuple(float(value) for value in maximum))

    @property
    def minimum_array(self) -> np.ndarray:
        return np.asarray(self.minimum, dtype=np.float64)

    @property
    def maximum_array(self) -> np.ndarray:
        return np.asarray(self.maximum, dtype=np.float64)

    def contains(self, pose: Iterable[float]) -> bool:
        value = _pose(pose)
        value[3:] = euler_near_reference(value[3:], (self.minimum_array[3:] + self.maximum_array[3:]) / 2)
        return bool(np.all(value >= self.minimum_array) and np.all(value <= self.maximum_array))

    def clamp(self, pose: Iterable[float]) -> tuple[np.ndarray, bool]:
        """Clamp a requested target and report whether a limit was reached."""
        value = _pose(pose)
        value[3:] = euler_near_reference(value[3:], (self.minimum_array[3:] + self.maximum_array[3:]) / 2)
        clipped = np.clip(value, self.minimum_array, self.maximum_array)
        return clipped, bool(np.any(clipped != value))


def shortest_angle_delta_deg(target: Iterable[float], actual: Iterable[float]) -> np.ndarray:
    """Return component-wise target minus actual in the shortest angle form."""
    target = np.asarray(list(target), dtype=np.float64)
    actual = np.asarray(list(actual), dtype=np.float64)
    if target.shape != actual.shape:
        raise ValueError("target and actual angles must have the same shape")
    return (target - actual + 180.0) % 360.0 - 180.0


def euler_near_reference(angles: Iterable[float], reference: Iterable[float]) -> np.ndarray:
    """Choose the equivalent XYZ Euler branch nearest a reference in degrees."""
    angles = np.asarray(list(angles), dtype=float)
    reference = np.asarray(list(reference), dtype=float)
    candidates = np.stack([angles, [angles[0] + 180, 180 - angles[1], angles[2] + 180]])
    candidates = reference + (candidates - reference + 180) % 360 - 180
    return candidates[np.argmin(np.sum((candidates - reference) ** 2, axis=1))]


def orientation_distance_deg(first: Iterable[float], second: Iterable[float]) -> float:
    """Measure physical rotation, independent of Euler branch and wrapping."""
    first = Rotation.from_euler("xyz", first, degrees=True)
    second = Rotation.from_euler("xyz", second, degrees=True)
    return float(np.rad2deg((first.inv() * second).magnitude()))


def bound_pose_step(
    actual: Iterable[float],
    target: Iterable[float],
    max_position_step_m: float | Iterable[float],
    max_orientation_step_deg: float | Iterable[float],
) -> np.ndarray:
    """Limit one streamed target relative to its starting pose.

    This prevents a newly connected controller, an IMU reset, or a stale
    sample from becoming a large Cartesian jump. Orientation follows the
    shortest rotation, capped by the smallest configured angular step; Euler
    branch changes near pitch=90 degrees must not become physical motion.
    """
    actual = _pose(actual, "actual")
    target = _pose(target, "target")
    position_step = _steps(max_position_step_m, "max_position_step_m")
    orientation_step = _steps(max_orientation_step_deg, "max_orientation_step_deg")

    result = actual.copy()
    result[:3] += np.clip(target[:3] - actual[:3], -position_step, position_step)
    actual_rotation = Rotation.from_euler("xyz", actual[3:], degrees=True)
    target_rotation = Rotation.from_euler("xyz", target[3:], degrees=True)
    delta = (actual_rotation.inv() * target_rotation).as_rotvec()
    angle = float(np.linalg.norm(delta))
    if angle <= 1e-12:
        return result
    scale = min(1.0, np.deg2rad(float(np.min(orientation_step))) / angle)
    rotation = actual_rotation * Rotation.from_rotvec(delta * scale)
    # At gimbal lock Euler coordinates are nonunique; the rotation is still
    # well defined. Only suppress SciPy's specific representation warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
        angles = rotation.as_euler("xyz", degrees=True)
    result[3:] = euler_near_reference(angles, actual[3:])
    return result


def pose_to_piper_units(pose_xyz_deg: Iterable[float]) -> tuple[int, ...]:
    """Convert metres/degrees to PiPER SDK integer endpoint units."""
    pose = _pose(pose_xyz_deg, "pose_xyz_deg")
    pose[3:] = (pose[3:] + 180) % 360 - 180
    values = np.r_[pose[:3] * 1_000_000.0, pose[3:] * 1000.0]
    return tuple(int(value) for value in np.rint(values))


@dataclass(frozen=True)
class JoyconSample:
    pose_xyz_deg: np.ndarray
    gripper_state: float
    button_control: int
    buttons: dict[str, bool]


class PiperTeleopBridge:
    """Minimal PiPER endpoint/gripper transport for the teleop loop.

    The bridge uses ``ConnectPort(piper_init=False)`` so it does not repeat the
    project's CAN initialization queries.  It does not enable the arm; the
    operator must prepare CAN control and enable all six joints first.
    """

    def __init__(
        self,
        can_interface: str = "can0",
        speed_percent: int = 5,
        feedback_stale_s: float = 0.5,
    ) -> None:
        if not isinstance(speed_percent, int) or not 1 <= speed_percent <= 20:
            raise ValueError("teleop speed_percent must be an integer from 1 to 20")
        if feedback_stale_s <= 0:
            raise ValueError("feedback_stale_s must be positive")
        try:
            from piper_sdk import C_PiperInterface_V2
        except ImportError as exc:  # pragma: no cover - depends on local hardware env
            raise RuntimeError("piper-sdk is required for PiPER teleoperation") from exc

        self.robot = C_PiperInterface_V2(can_interface, judge_flag=False)
        self.robot.ConnectPort(piper_init=False)
        self.can_interface = can_interface
        self.speed_percent = speed_percent
        self.feedback_stale_s = float(feedback_stale_s)
        self._closed = False
        self._plan_paused = True
        self.last_command = None

    def wait_for_feedback(self, timeout_s: float = 2.0) -> None:
        """Passively wait for the first complete feedback cycle from the arm.

        ConnectPort starts a receiver thread and returns before its caches
        are populated. Group timestamps can also become fresh after just one
        constituent frame, so observe every required CAN ID before checking
        the SDK snapshots. No request, enable or motion commands are sent.
        """
        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("CAN startup timeout must be positive and finite")
        import can

        required = set(range(0x2A1, 0x2A9)) | set(range(0x261, 0x267))
        filters = [{"can_id": value, "can_mask": 0x7FF, "extended": False} for value in sorted(required)]
        seen: dict[int, float] = {}
        deadline = time.monotonic() + timeout_s
        max_age = min(0.3, self.feedback_stale_s)
        missing = required.copy()
        sdk_ready = False
        with can.Bus(channel=self.can_interface, interface="socketcan", can_filters=filters,
                     receive_own_messages=False) as listener:
            while time.monotonic() < deadline:
                remaining = max(0.0, deadline - time.monotonic())
                msg = listener.recv(timeout=min(0.02, remaining))
                now = time.monotonic()
                if msg is not None and not msg.is_error_frame and msg.arbitration_id in required:
                    seen[msg.arbitration_id] = now
                missing = {value for value in required if now - seen.get(value, float("-inf")) > max_age}
                if missing:
                    continue
                state = read_state(self.robot)
                low = self.robot.GetArmLowSpdInfoMsgs()
                stamps = [*state["timestamps"], self.robot.GetArmEndPoseMsgs().time_stamp,
                          jaw_sdk.timestamp(self.robot)]
                wall_now = time.time()
                sdk_ready = all(stamp > 0 and 0 <= wall_now - stamp <= max_age for stamp in stamps)
                sdk_ready = sdk_ready and all(
                    getattr(low, f"motor_{i}").can_id == 0x260 + i for i in range(1, 7)
                )
                if sdk_ready:
                    return
        detail = ", ".join(f"0x{value:03X}" for value in sorted(missing)) or "无，SDK 缓存尚未就绪"
        raise RuntimeError(
            f"等待 CAN 首批完整反馈超时（{self.can_interface}，{timeout_s:g} 秒）；"
            f"缺少或过期的帧：{detail}。请检查机械臂上电、CAN 接线和 1 Mbps 配置。"
        )

    def health(self, *, allow_standby: bool = False, require_enabled: bool = True) -> dict:
        """Read and validate fresh arm/joint feedback."""
        state = read_state(self.robot)
        try:
            check_state(state, require_enabled=require_enabled, allow_standby=allow_standby)
        except ValueError as exc:
            status = int(state["arm_status"])
            joints = [round(value / 1000.0, 3) for value in state["joints_mdeg"]]
            raise ValueError(
                f"{exc}；arm_status=0x{status:02X}（{_ARM_STATUS_NAMES.get(status, '未知')}），"
                f"error_code=0x{int(state['error_code']):04X}，"
                f"mode={state['mode']}，move_mode={state['move_mode']}，joints_deg={joints}"
            ) from exc
        return state

    def read_pose(self) -> np.ndarray:
        msg = self.robot.GetArmEndPoseMsgs()
        end_pose = msg.end_pose
        pose = np.asarray(
            [
                end_pose.X_axis / 1_000_000.0,
                end_pose.Y_axis / 1_000_000.0,
                end_pose.Z_axis / 1_000_000.0,
                end_pose.RX_axis / 1000.0,
                end_pose.RY_axis / 1000.0,
                end_pose.RZ_axis / 1000.0,
            ],
            dtype=np.float64,
        )
        stamp = float(msg.time_stamp)
        age = time.time() - stamp
        if not np.isfinite(pose).all() or stamp <= 0 or not 0 <= age <= self.feedback_stale_s:
            raise RuntimeError(f"PiPER end-pose feedback is stale or invalid: age={age:.3f}s")
        return pose

    def read_gripper(self) -> dict[str, float | bool | int]:
        return jaw_sdk.teleop_feedback(self.robot, self.feedback_stale_s)

    def send_endpoint(self, pose_xyz_deg: Iterable[float]) -> None:
        target = pose_to_piper_units(pose_xyz_deg)
        self.last_command = {'mode': 'cartesian', 'target_units': target, 'at': time.time()}
        # MOVE P (0x00) is the SDK's endpoint-position mode.
        self.robot.MotionCtrl_2(0x01, 0x00, self.speed_percent, 0x00)
        self.robot.EndPoseCtrl(*target)
        self._resume_new_target()

    def send_joints(self, joints_deg: Iterable[float], *, max_speed_percent: int | None = None) -> None:
        joints = np.asarray(list(joints_deg), dtype=float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("joint target must contain six finite angles")
        target = tuple(int(value) for value in np.rint(joints * 1000.0))
        check_targets(target)
        speed = self.speed_percent
        if max_speed_percent is not None:
            if not isinstance(max_speed_percent, int) or not 1 <= max_speed_percent <= 20:
                raise ValueError("joint speed cap must be an integer from 1 to 20")
            speed = min(speed, max_speed_percent)
        self.last_command = {'mode': 'joint', 'joints_deg': [x / 1000 for x in target], 'at': time.time()}
        if self._plan_paused:
            self.robot.JointCtrl(*target)
        self.robot.MotionCtrl_2(0x01, 0x01, speed, 0x00)
        self.robot.JointCtrl(*target)
        self._resume_new_target()

    def _resume_new_target(self) -> None:
        # Resume only after all frames of a replacement target have been
        # written. Never resume a paused, stale target on deadman engagement.
        if self._plan_paused:
            self.robot.MotionCtrl_1(0x00, 0x02, 0x00)
            self._plan_paused = False

    def send_gripper(self, opening_mm: float, effort_nm: float) -> None:
        jaw_sdk.position(self.robot, opening_mm, effort_nm, manual=True)

    def pause(self) -> None:
        """Pause the current plan without issuing the SDK emergency-stop reset."""
        if not self._closed:
            self.robot.MotionCtrl_1(0x00, 0x01, 0x00)
            self._plan_paused = True

    def emergency_stop(self) -> None:
        if not self._closed:
            self.robot.EmergencyStop(0x01)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.robot.DisconnectPort()


class JoyconPoseSource:
    """Lazy wrapper around the upstream ``JoyconRobotics`` class."""

    _RIGHT_BUTTONS = {
        "r": "r",
        "zr": "zr",
        "a": "a",
        "b": "b",
        "x": "x",
        "y": "y",
        "home": "home",
        "plus": "plus",
        "stick": "stick_r_btn",
        "sr": "right_sr",
        "sl": "right_sl",
    }
    _LEFT_BUTTONS = {
        "l": "l",
        "zl": "zl",
        "up": "up",
        "down": "down",
        "left": "left",
        "right": "right",
        "capture": "capture",
        "minus": "minus",
        "stick": "stick_l_btn",
        "sr": "left_sr",
        "sl": "left_sl",
    }

    def __init__(
        self,
        *,
        device: str,
        initial_pose_xyz_deg: Iterable[float],
        limits: PoseLimits | None,
        initial_gripper_state: float,
        direction_reverse: Iterable[float] = (1, 1, 1),
        euler_reverse: Iterable[float] = (1, 1, 1),
        feedback_stale_s: float = 0.5,
        linear_speed_m_s: float = 0.1,
    ) -> None:
        if device not in ("right", "left"):
            raise ValueError("Joy-Con device must be right or left")
        if not np.isfinite(feedback_stale_s) or feedback_stale_s <= 0:
            raise ValueError("Joy-Con feedback_stale_s must be positive and finite")
        if not np.isfinite(linear_speed_m_s) or linear_speed_m_s <= 0:
            raise ValueError('Joy-Con linear_speed_m_s must be positive and finite')
        initial = _pose(initial_pose_xyz_deg, "initial_pose_xyz_deg")
        minimum = limits.minimum_array if limits is not None else np.full(6, -np.inf)
        maximum = limits.maximum_array if limits is not None else np.full(6, np.inf)
        # Apply arm angle limits after converting the sensor's relative
        # orientation; clipping its absolute angles here loses valid motion.
        glimit = [
            np.r_[minimum[:3], [-np.inf] * 3].tolist(),
            np.r_[maximum[:3], [np.inf] * 3].tolist(),
        ]
        try:
            from joyconrobotics import JoyconRobotics
        except ImportError as exc:  # pragma: no cover - external package
            raise RuntimeError(
                "joycon-robotics is not installed; see docs/joycon_piper_teleop.md"
            ) from exc

        self.device = device
        self._position = initial[:3].copy()
        self._direction_reverse = np.asarray(list(direction_reverse), dtype=float)
        if self._direction_reverse.shape != (3,) or not np.isfinite(self._direction_reverse).all():
            raise ValueError('Joy-Con direction_reverse must contain three finite values')
        self.linear_speed_m_s = float(linear_speed_m_s)
        self._button_names = self._RIGHT_BUTTONS if device == "right" else self._LEFT_BUTTONS
        self.controller = JoyconRobotics(
            device=device,
            gripper_open=1.0,
            gripper_close=0.0,
            gripper_state=float(initial_gripper_state),
            limit_dof=limits is not None,
            glimit=glimit,
            offset_position_m=initial[:3].tolist(),
            # Arm angles belong in our relative reference, not in the sensor
            # estimator: its sign corrections also multiply this offset.
            offset_euler_rad=[0.0, 0.0, 0.0],
            direction_reverse=self._direction_reverse.tolist(),
            euler_reverse=list(euler_reverse),
            pure_dx=False,
            without_rest_init=False,
            # Upstream alpha=0.05*rate; 0.15 reduces orientation lag.
            rotation_filter_alpha_rate=3.0,
        )
        self.feedback_stale_s = float(feedback_stale_s)
        self._last_reports = {name: float("-inf") for name in ("joycon", "gyro", "button")}
        try:
            self.stick = _CalibratedStick(device)
            for name in self._last_reports:
                handle = getattr(self.controller, name)
                handle.register_update_hook(
                    lambda _handle, name=name: self._last_reports.__setitem__(name, time.monotonic())
                )
            deadline = time.monotonic() + 1.0
            while not all(np.isfinite(stamp) for stamp in self._last_reports.values()):
                if time.monotonic() >= deadline:
                    raise RuntimeError("Joy-Con 未持续发送按键/IMU 数据，请检查连接")
                time.sleep(0.01)
            # The upstream orientation filter starts at zero, even after its
            # gyro calibration. Let it settle before capturing our reference.
            time.sleep(1.5)
            self._last_sample_at = time.monotonic()
            self._orientation_reference = initial[3:].copy()
            self._orientation_origin = self._raw_sample().pose_xyz_deg[3:].copy()
        except Exception:
            self.close()
            raise

    @property
    def button_names(self) -> tuple[str, ...]:
        return tuple(self._button_names)

    def _raw_sample(self) -> JoyconSample:
        now = time.monotonic()
        stale = [name for name, stamp in self._last_reports.items() if now - stamp > self.feedback_stale_s]
        if stale:
            self._last_sample_at = now
            raise JoyconInputStaleError("Joy-Con 输入已过期：" + ", ".join(stale))
        pose, gripper_state, button_control = self.controller.get_control("euler_rad")
        value = _pose(pose, "Joy-Con pose")
        value[3:] = np.rad2deg(value[3:])
        buttons = {
            name: bool(getattr(self.controller.button, attribute))
            for name, attribute in self._button_names.items()
        }
        right, forward = self.stick.read() * [1, -1]
        hand_delta = shortest_angle_delta_deg(value[3:], getattr(self, '_orientation_origin', value[3:]))
        roll, pitch, yaw = np.deg2rad(hand_delta)
        front = np.array([np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw), np.sin(pitch)])
        side = np.array([np.cos(roll)*np.sin(-yaw), np.cos(roll)*np.cos(-yaw), np.sin(-roll)])
        dt = min(max(0., now - self._last_sample_at), .05)
        self._last_sample_at = now
        self._position += (forward*front - right*side) * self._direction_reverse * self.linear_speed_m_s * dt
        up = buttons.get('r', buttons.get('l', False))
        self._position[2] += (int(up) - int(buttons['stick'])) * self.linear_speed_m_s * dt
        value[:3] = self._position
        return JoyconSample(value, float(gripper_state), int(button_control), buttons)

    def diagnostics(self) -> dict:
        now = time.monotonic()
        return {'input_age_s': {key: now-stamp for key, stamp in self._last_reports.items()},
                'stick_evdev': self.stick.raw.copy(), 'stick_normalized': self.stick.normalized.tolist(),
                'stick_device': self.stick.path}

    def sample(self) -> JoyconSample:
        sample = self._raw_sample()
        sample.pose_xyz_deg[3:] = self._orientation_reference + shortest_angle_delta_deg(
            sample.pose_xyz_deg[3:], self._orientation_origin
        )
        return sample

    def rebase_pose(self, pose_xyz_deg: Iterable[float]) -> JoyconSample:
        """Anchor the current hand orientation and position to fresh arm feedback.

        Re-engaging the deadman must not execute targets accumulated while it
        was released. This also removes the sensor's absolute resting angle.
        """
        value = _pose(pose_xyz_deg, "Joy-Con rebase pose")
        sample = self._raw_sample()
        self._position = value[:3].copy()
        self._orientation_reference = value[3:].copy()
        self._orientation_origin = sample.pose_xyz_deg[3:].copy()
        return JoyconSample(value.copy(), sample.gripper_state, sample.button_control, sample.buttons)

    def close(self) -> None:
        # The upstream API has this historical spelling and only closes one
        # of its three HID handles.  Stop its worker first, then close every
        # handle we can reach so a later run can reconnect cleanly.
        if getattr(self, 'stick', None) is not None:
            self.stick.close()
            self.stick = None
        if hasattr(self.controller, "running"):
            self.controller.running = False
        for name in ("joycon", "gyro", "button"):
            handle = getattr(self.controller, name, None)
            if handle is not None:
                handle.enable = False
        worker = getattr(self.controller, "thread", None)
        if worker is not None:
            worker.join(timeout=0.3)
        for name in ("joycon", "gyro", "button"):
            handle = getattr(self.controller, name, None)
            worker = getattr(handle, "_update_input_report_thread", None)
            if worker is not None:
                worker.join(timeout=0.3)
            close = getattr(handle, "_close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
