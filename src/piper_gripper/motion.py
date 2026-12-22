"""Single-sample movement checks, plus distinct empty and loaded stop actions."""

import time

import numpy as np

from . import sdk
from .channel import channel, State
from .confirmation import check_feedback, feedback_monitor


def monitor_motion(arm, state, open_required, holding, limits):
    bus = channel(arm)
    try:
        g = arm.grip()
        validate_motion(arm, g, open_required, holding, limits)
        bus.record_cycle(state, g, holding)
    except RuntimeError as error:
        bus.report(State.FAULT, str(error))
        raise


def validate_motion(self, g, open_required, holding, limits):
    if open_required:
        lo, hi = limits
        check_feedback(
            self,
            "required_opening",
            not lo <= g["opening_mm"] <= hi,
            "夹爪当前未张开到观察开口，可能仍持有物体；先放稳物体并恢复开口 84–86 mm（反馈值）",
            g,
        )
    else:
        feedback_monitor(self).reset("required_opening")
    if holding is not None:
        if not g["enabled"]:
            raise RuntimeError("运动期间夹爪失能，已停止后续动作")
        deviation = abs(g["opening_mm"] - holding)
        reference = getattr(self, "_confirmed_holding_reference", None)
        if reference != holding:
            feedback_monitor(self).reset("holding_opening")
            self._confirmed_holding_reference = holding
        check_feedback(
            self,
            "holding_opening",
            deviation > self.holding_opening_tolerance_mm + 1e-9,
            f"运动期间夹爪开口偏差超过 {self.holding_opening_tolerance_mm:g} mm："
            f"参考 {holding:.3f} mm，实际 {g['opening_mm']:.3f} mm，"
            f"偏差 {deviation:.3f} mm",
            g,
        )
    else:
        feedback_monitor(self).reset("holding_opening")
        self._confirmed_holding_reference = None


def preserve_loaded_hold(self, hold):
    grip = self.grip()
    target = hold["target_feedback_mm"]
    effort = hold["effort_mNm"]
    if (
        not grip["enabled"]
        or not np.isfinite(
            [target, hold["reference_opening_mm"], grip["opening_mm"], grip["effort_nm"], grip["timestamp_s"]]
        ).all()
        or not 0 <= time.time() - grip["timestamp_s"] < 0.3
        or grip.get("status_code", 0) & 0x3F
        or not 5 <= target < 84
        or isinstance(effort, bool)
        or not 300 <= effort <= 650
        or not 0 < hold["reference_opening_mm"] - target <= 1.0 + 1e-9
        or abs(grip["opening_mm"] - hold["reference_opening_mm"]) > 2.0 + 1e-9
        or abs(grip["effort_nm"]) > 0.75
    ):
        raise RuntimeError("带瓶停止的夹爪反馈或原保持命令无效；未改发夹爪命令")
    sdk.command(self.robot, round(target * 1000), effort, 1, 0)


def hold_empty(self, evidence):
    g = self.grip()
    if g["enabled"]:
        sdk.command(self.robot, round(g["opening_mm"] * 1000), 100, 1, 0)
        evidence["gripper_hold_sent"] = True
