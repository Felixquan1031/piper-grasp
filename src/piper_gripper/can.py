"""Legacy paper-can controller with task-supplied visual checks."""

import time
import numpy as np
from . import sdk as jaw_sdk
from .journal import write_json
from .confirmation import confirm_feedback


def stable_contact(samples, target_mm):
    """Integer feedback avoids floating-point ambiguity at the 0.2 mm limit."""
    if len(samples) < 10:
        return False
    widths = [round(x["opening_mm"] * 1000) for x in samples]
    return (
        all(x["enabled"] for x in samples)
        and max(widths) - min(widths) <= 200
        and np.median(widths) - round(target_mm * 1000) >= 250
        and 0.09 <= np.median([abs(x["effort_nm"]) for x in samples]) <= 0.22
    )


def close(self, f, q, geometry, vision_check):
    initial = self.grip()
    initial = self.require_opening(initial)
    if not initial["enabled"]:
        self.cancel_check()
        jaw_sdk.command(self.robot, round(initial["opening_mm"] * 1000), 0, 2, 0)
        self.touched_grip = True
        self.wait(0.2)
    for index in range(48):
        target = initial["opening_mm"] - 0.5 * (index + 1)
        if target < 60:
            break
        confirm_feedback(
            self,
            "paper_can_close_joint",
            self.state,
            lambda s: max(abs(np.array(s["joints_mdeg"]) / 1000 - q)) > 0.25,
            "闭爪期间机械臂发生移动",
        )
        self.cancel_check()
        jaw_sdk.command(self.robot, round(target * 1000), 200, 1, 0)
        self.touched_grip = True
        self.event("closing", "以 0.5 mm 步长低力闭合", target_feedback_mm=target)
        end = time.monotonic() + 2
        last_send = time.monotonic()
        samples = []
        while time.monotonic() < end:
            self.state()
            g = self.grip()
            samples = (samples + [g])[-12:]
            if g["enabled"] and abs(g["opening_mm"] - target) < 0.25:
                break
            if time.monotonic() - last_send > 0.2:
                self.cancel_check()
                jaw_sdk.command(self.robot, round(target * 1000), 200, 1, 0)
                last_send = time.monotonic()
            self.wait(0.05)
        contact = stable_contact(samples, target)
        if not contact and abs(self.grip()["opening_mm"] - target) >= 0.25:
            raise RuntimeError("闭合未跟随，且未形成稳定接触证据")
        after, qa = self.capture()
        if max(abs(qa - q)) > 0.25:
            raise RuntimeError("闭爪期间机械臂发生移动")
        check = vision_check(f, after, q, geometry["reference_roi"])
        if check["median_error_mm"] > 2 or check["p90_error_mm"] > 8:
            raise RuntimeError("闭爪时罐子被推移，停止增加闭合量")
        if contact:
            g = self.grip()
            self.cancel_check()
            jaw_sdk.command(self.robot, round(g["opening_mm"] * 1000), 100, 1, 0)
            self.wait(0.5)
            held = [self.grip()]
            for _ in range(11):
                self.state()
                self.wait(0.05)
                held.append(self.grip())
            if not stable_contact(held, target):
                raise RuntimeError("低力保持后的接触不稳定，尚不能提起")
            write_json(self.run / "contact.json", {"gripper": held[-1], "vision": check, "samples": held})
            self.event("contact", "接触稳定，准备 5 mm 提起验证")
            return held[-1]["opening_mm"]
    raise RuntimeError("已达闭合量上限，没有检测到可靠接触")


def prepare(self, gripper, read_state):
    # Leave an already valid, low-effort empty opening untouched.
    # Reissuing its current feedback as a target can cause creep.
    if not 84 <= gripper["opening_mm"] <= 86 or abs(gripper["effort_nm"]) > 0.2:
        self.cancel_check()
        jaw_sdk.command(self.robot, round(gripper["opening_mm"] * 1000), 100, 1, 0)
        self.touched_grip = True
        self.wait(0.7)
    opening = self.grip()["opening_mm"]
    if not 84 <= opening <= 90:
        raise RuntimeError("降低开口力矩后夹爪状态异常")
    # The grasp profile accepts 84..86 mm feedback. Do not push an
    # already valid empty opening against a stop to hit one number.
    desired_opening = opening if 84 <= opening <= 86 else 85.4
    for value in np.linspace(
        opening, desired_opening, 1 + int(np.ceil(abs(opening - desired_opening) / 0.5))
    )[1:]:
        self.state()
        if np.max(abs(np.array(read_state(self.robot)["joints_mdeg"]) / 1000 - self.start)) > 0.25:
            raise RuntimeError("空夹爪调整期间机械臂发生移动")
        self.cancel_check()
        jaw_sdk.command(self.robot, round(value * 1000), 100, 1, 0)
        self.touched_grip = True
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            self.state()
            if abs(self.grip()["opening_mm"] - value) < 0.25:
                break
            self.wait(0.05)
        else:
            raise RuntimeError("空夹爪开口调整未跟随，不增加力矩")


def require_opening(self, limits, initial=None):
    lo, hi = limits
    return confirm_feedback(
        self,
        "initial_opening",
        self.grip,
        lambda g: not lo <= g["opening_mm"] <= hi,
        "夹爪当前未张开到观察开口，可能仍持有物体；先放稳物体并恢复开口 84–86 mm（反馈值）",
        initial=initial,
        require_enabled=False,
    )


def check_opening(gripper, limits):
    lo, hi = limits
    if not lo <= gripper["opening_mm"] <= hi:
        raise RuntimeError(
            "夹爪当前未张开到观察开口，可能仍持有物体；先放稳物体并恢复开口 84–86 mm（反馈值）"
        )


def check_trial(gripper):
    if not 84 <= gripper["opening_mm"] <= 86:
        raise RuntimeError("非接触验证需先准备已验证的空夹爪开口 84–86 mm 反馈值")
