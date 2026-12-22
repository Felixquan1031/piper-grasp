"""The PiPER SDK boundary. Reuse the session's device and its ownership lock."""

import math
import time


def message(device):
    return device.GetArmGripperMsgs()


def command(device, target, effort, mode=1, zero=0):
    # All callers supply native SDK units. Never set the encoder zero.
    if zero != 0 or mode not in (0, 1, 2) or not math.isfinite(target) or not math.isfinite(effort):
        raise ValueError("无效夹爪指令")
    return device.GripperCtrl(target, effort, mode, zero)


def feedback(device, *, stale=None):
    msg = message(device)
    g = msg.gripper_state
    stamp = float(msg.time_stamp)
    if g.status_code & 0x3F:
        raise RuntimeError("夹爪驱动故障" if stale else "夹爪反馈过期或驱动故障")
    if not 0 <= time.time() - stamp < 0.3:
        raise RuntimeError(stale or "夹爪反馈过期或驱动故障")
    width, force = g.grippers_angle / 1000, g.grippers_effort / 1000
    if not math.isfinite(width) or not math.isfinite(force):
        raise RuntimeError("夹爪反馈包含无效数值")
    return dict(
        opening_mm=width,
        effort_nm=force,
        timestamp_s=stamp,
        enabled=bool(g.foc_status.driver_enable_status),
        status_code=int(g.status_code),
    )


def request_range(device):
    device.ArmParamEnquiryAndConfig(4, 0, 0, 0, 3)


def range_reply(device):
    return device.GetGripperTeachingPendantParamFeedback()


def check_empty_scene(device, minimum=84.0, maximum=86.0):
    if not minimum <= feedback(device)["opening_mm"] <= maximum:
        raise RuntimeError("Gripper opening changed; collision geometry no longer applies")


def check_lift(device, initial):
    row = feedback(device)
    if not row["enabled"] or abs(row["opening_mm"] - initial) > 0.8:
        raise RuntimeError("Gripper opening changed or gripper disabled during lift")


def timestamp(device):
    return message(device).time_stamp


def teleop_feedback(device, stale_s):
    msg = message(device)
    value = msg.gripper_state
    stamp = float(msg.time_stamp)
    age = time.time() - stamp
    status_code = int(value.status_code)
    result = {
        "opening_mm": float(value.grippers_angle) / 1000.0,
        "effort_nm": float(value.grippers_effort) / 1000.0,
        "enabled": bool(value.foc_status.driver_enable_status),
        "timestamp_s": stamp,
        "status_code": status_code,
    }
    if not 0 <= age <= stale_s or status_code & 0x3F:
        raise RuntimeError(f"PiPER gripper feedback is stale or faulted: {result}")
    return result


def position(device, opening_mm, effort_nm, *, manual=False):
    if not math.isfinite(opening_mm) or not math.isfinite(effort_nm):
        raise ValueError("gripper command must be finite")
    if manual and (not 0 <= opening_mm <= 100 or not 0 < effort_nm <= 2):
        raise ValueError("gripper opening/effort is outside the safe adapter range")
    return command(device, round(float(opening_mm) * 1000), round(float(effort_nm) * 1000))
