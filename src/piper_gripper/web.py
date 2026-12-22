"""Manual pyAgxArm width mode. The web process never opens a second bus."""

import math

MAX_WIDTH_MM = 70


def read(gripper, age):
    frame = gripper.get_gripper_status()
    if age([frame]) >= 0.20 or frame.msg.mode != "width" or not math.isfinite(frame.msg.value):
        return None, "无夹爪宽度反馈"
    width = round(frame.msg.value * 1000, 3)
    if frame.msg.status_code & 0xBF:
        return width, "夹爪状态异常"
    if not 0 <= width <= MAX_WIDTH_MM:
        return width, "当前开度在点动范围外，仅暂停夹爪点动"
    return width, None


def jog_target(width, direction, maximum):
    target = round(width + direction * 0.5, 3)
    if direction not in (-1, 1) or not 0 <= target <= min(maximum, MAX_WIDTH_MM):
        raise ValueError("已达夹爪行程边界")
    return target


def jog(gripper, target):
    if not 0 <= target <= MAX_WIDTH_MM:
        raise ValueError("已达夹爪行程边界")
    gripper.move_gripper_m(value=target / 1000, force=0.5)
