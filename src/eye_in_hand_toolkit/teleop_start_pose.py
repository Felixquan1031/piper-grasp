"""Screen an operator-controlled joint path to the teleoperation posture."""
from __future__ import annotations

import numpy as np

from .jog_control import LIMITS_MDEG, check_targets
from .joycon_teleop import TeleopFeedbackError, check_joint_feedback, orientation_distance_deg


START_JOINTS_DEG = np.array([0.0, 20.0, -40.0, 0.0, 20.0, 0.0])


def make_start_path(joints_deg, feedback_pose, limits) -> tuple[np.ndarray, np.ndarray]:
    from piper_sdk import C_PiperForwardKinematics

    current = np.asarray(joints_deg, dtype=float)
    feedback = np.asarray(feedback_pose, dtype=float)
    check_joint_feedback(current)
    if feedback.shape != (6,) or not np.isfinite(feedback).all():
        raise RuntimeError("准备前末端反馈无效")
    fk = C_PiperForwardKinematics(dh_is_offset=0)

    def pose(q):
        result = np.asarray(fk.CalFK(np.deg2rad(q).tolist())[-1], dtype=float)
        result[:3] /= 1000.0
        return result

    initial_fk = pose(current)
    if (np.linalg.norm(initial_fk[:3] - feedback[:3]) > 0.001
            or orientation_distance_deg(initial_fk[3:], feedback[3:]) > 0.3):
        raise TeleopFeedbackError("当前反馈与本机 DH=0 模型不一致，不自动准备工作姿态")
    count = max(2, int(np.ceil(np.max(np.abs(START_JOINTS_DEG-current)) / .25)) + 1)
    path = np.linspace(current, START_JOINTS_DEG, count)
    bounds = np.asarray(LIMITS_MDEG, dtype=float) / 1000
    path[1:] = np.clip(path[1:], bounds[:, 0], bounds[:, 1])
    poses = []
    for index, q in enumerate(path):
        # The first point is unchanged measured feedback, not a command.
        if index:
            check_targets(q * 1000.0)
        value = pose(q)
        if limits is not None and not limits.contains(value):
            raise RuntimeError("准备路径离开当前配置的工作空间，拒绝移动")
        poses.append(value)
    return path, np.stack(poses)


def check_start_corridor(actual_deg, start_deg, goal_deg, tolerance_deg=0.5) -> None:
    current, start, goal = (np.asarray(value, dtype=float) for value in (actual_deg, start_deg, goal_deg))
    if current.shape != (6,) or not np.isfinite(current).all():
        raise RuntimeError("工作姿态准备期间关节反馈无效")
    check_joint_feedback(current)
    axis = goal - start
    alpha = np.clip(float((current-start) @ axis) / max(float(axis @ axis), 1e-12), 0, 1)
    if np.max(np.abs(current - (start + alpha * axis))) > tolerance_deg:
        raise TeleopFeedbackError("准备期间关节反馈离开已检查的路径")


def next_start_target(actual_deg, goal_deg, max_step_deg=0.1) -> np.ndarray:
    actual = check_joint_feedback(actual_deg)
    goal = np.asarray(goal_deg, dtype=float)
    if goal.shape != (6,) or not np.isfinite(goal).all():
        raise ValueError("准备目标必须包含六个有限关节角")
    check_targets(goal * 1000)
    if not np.isfinite(max_step_deg) or max_step_deg <= 0:
        raise ValueError("准备关节步长必须为正数")
    delta = goal - actual
    scale = min(1.0, max_step_deg / max(float(np.max(np.abs(delta))), 1e-12))
    bounds = np.asarray(LIMITS_MDEG, dtype=float) / 1000
    target = np.clip(actual + scale * delta, bounds[:, 0], bounds[:, 1])
    if np.max(np.abs(target - actual)) > max_step_deg + 1e-9:
        raise RuntimeError("反馈边界偏差超过准备单步，未发送目标")
    check_targets(target * 1000.0)
    return target
