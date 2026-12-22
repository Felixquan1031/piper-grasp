"""Same-position recovery for a stationary PiPER target-limit MOVE_P trip.

Only a current-position joint hold is allowed. This never resets/disables the
arm, changes motor zeroes/limits, or resumes the rejected Cartesian target.
"""
from __future__ import annotations

import time

import numpy as np

from .jog_control import check_targets


def _validate_current_feedback(state: dict, *, now: float, allowed_status=(0, 4)) -> np.ndarray:
    stamps = state["timestamps"]
    if len(stamps) != 3 or any(stamp <= 0 or not 0 <= now - stamp <= 0.3 for stamp in stamps):
        raise RuntimeError("恢复前 CAN 反馈不新鲜，未继续")
    if state["arm_status"] not in allowed_status or state["error_code"]:
        raise RuntimeError("仅处理 arm_status=0x04 且 error_code=0 的目标超限，未清除其他故障")
    if state["mode"] != 1 or state["move_mode"] not in (0, 1) or state["teach_status"] != 0:
        raise RuntimeError("恢复仅适用于 CAN 位置控制；当前模式不符")
    motors = state["motors"]
    if len(motors) != 6 or any(m["fault"] or not m["enabled"] for m in motors):
        raise RuntimeError("关节失能或有驱动故障，未继续")
    joints = np.asarray(state["joints_mdeg"], dtype=float)
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise RuntimeError("关节反馈无效")
    check_targets(joints)
    return joints


def validate_hold_feedback(state: dict, *, now: float, allowed_status=(0, 4)) -> np.ndarray:
    joints = _validate_current_feedback(state, now=now, allowed_status=allowed_status)
    if np.max(np.abs(joints)) > 200:
        raise RuntimeError("恢复仅覆盖本次已诊断的六轴零位（±0.2°），当前姿态不符")
    return joints


def plan_current_hold(samples: list[dict], *, now: float) -> tuple[int, ...]:
    """Hold any in-range pose only after distinct, stationary feedback cycles.

    motion_status=1 means the rejected target was not reached; it is not a
    velocity measurement. Require measured joint stability instead.
    """
    if len(samples) < 4:
        raise RuntimeError("恢复需要至少四组稳定反馈")
    joints = np.stack([_validate_current_feedback(s, now=now, allowed_status=(4,)) for s in samples])
    if (samples[-1]['timestamps'][0] - samples[0]['timestamps'][0] < 0.1
            or np.max(np.ptp(joints, axis=0)) > 50):
        raise RuntimeError("关节反馈未证明机械臂静止，不执行原位恢复")
    return tuple(int(value) for value in joints[-1])


def plan_zero_hold(samples: list[dict], *, now: float) -> tuple[int, ...]:
    if len(samples) < 4:
        raise RuntimeError("恢复需要至少四组稳定反馈")
    joints = np.stack([validate_hold_feedback(s, now=now, allowed_status=(4,)) for s in samples])
    if any(s["motion_status"] != 0 for s in samples) or np.max(np.ptp(joints, axis=0)) > 100:
        raise RuntimeError("机械臂尚未静止，不执行恢复")
    # The hold is exactly the latest encoder feedback, never an invented pose.
    return tuple(int(value) for value in joints[-1])


def apply_zero_hold(robot, hold: tuple[int, ...], read_feedback, *, clock=time, timeout_s=2.0) -> dict:
    return _apply_hold(robot, hold, read_feedback, validate=validate_hold_feedback,
                       require_arrived=True, clock=clock, timeout_s=timeout_s)


def apply_current_hold(robot, hold: tuple[int, ...], read_feedback, *, clock=time, timeout_s=2.0) -> dict:
    return _apply_hold(robot, hold, read_feedback, validate=_validate_current_feedback,
                       require_arrived=False, clock=clock, timeout_s=timeout_s)


def _apply_hold(robot, hold, read_feedback, *, validate, require_arrived, clock, timeout_s):
    if not np.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("recovery timeout must be positive and finite")
    initial = read_feedback()
    check_targets(hold)
    current = validate(initial, now=clock.time(), allowed_status=(4,))
    if np.max(np.abs(current - hold)) > 50 or (require_arrived and initial["motion_status"] != 0):
        raise RuntimeError("现场关节反馈已变化，未执行恢复")
    # Keep the planner paused, discard this rejected plan, and seed the joint
    # target cache before switching modes. Repeat the same hold after switching.
    robot.MotionCtrl_1(0x00, 0x01, 0x00)
    try:
        robot.MotionCtrl_1(0x00, 0x03, 0x00)
        robot.JointCtrl(*hold)
        robot.MotionCtrl_2(0x01, 0x01, 5, 0x00)
        robot.JointCtrl(*hold)
        deadline = clock.monotonic() + timeout_s
        while clock.monotonic() < deadline:
            state = read_feedback()
            actual = validate(state, now=clock.time())
            if np.max(np.abs(actual - hold)) > 200:
                raise RuntimeError("恢复期间关节偏离保持目标，已暂停")
            if (state["arm_status"] == 0 and state["move_mode"] == 1
                    and (not require_arrived or state["motion_status"] == 0)):
                return state
            clock.sleep(0.02)
        raise RuntimeError("切回当前位置关节保持后超限仍未清除；已暂停，不自动复位")
    finally:
        robot.MotionCtrl_1(0x00, 0x01, 0x00)
