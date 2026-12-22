"""Cooperative homing shared by the zero and empty-view routines."""

import json
import time

import numpy as np

from . import sdk
from .limits import opening_settled
from .channel import State, channel
from .confirmation import check_feedback, confirm_feedback

GRIPPER_AUTO_ENABLE_TIMEOUT_S = 3.0
GRIPPER_FEEDBACK_PLAUSIBLE_RANGE_MM = (-5.0, 86.0)


class HomingJaw:
    def update_gripper(self):
        self.cancel_check()
        g = self.grip()
        target = self.gripper_home["target_feedback_mm"]
        feedback_low, feedback_high = GRIPPER_FEEDBACK_PLAUSIBLE_RANGE_MM
        if not g["enabled"] or not np.isfinite(g["opening_mm"]):
            raise RuntimeError("回零期间夹爪失能或开口反馈越界")
        if not check_feedback(
            self,
            "homing_gripper_range",
            not feedback_low <= g["opening_mm"] <= feedback_high,
            "回零期间夹爪失能或开口反馈越界",
            g,
        ):
            self.gripper_ready = False
            return
        if not self.gripper_samples or g["timestamp_s"] > self.gripper_samples[-1]["timestamp_s"]:
            self.gripper_samples = (self.gripper_samples + [g])[-5:]
        # Only empty high-table opening accepts a partial stroke. Ordinary
        # homing, release and closing keep their original endpoint policy.
        threshold = self.gripper_home.get("open_ready_mm")
        if threshold is not None:
            if self.gripper_home["zero_definition"] != "full_open" or not 0 < threshold <= target:
                raise ValueError("张开行程参数无效")
            ready = g["opening_mm"] >= threshold
        else:
            ready = bool(opening_settled(self.gripper_samples, target))
        now = time.monotonic()
        if not ready and now - self.gripper_started >= 25:
            raise RuntimeError(f"夹爪回零超时：目标反馈 {target:.1f} mm，实际 {g['opening_mm']:.1f} mm")
        # Do not repeatedly command an already-settled mechanical endpoint.
        # A stable value within the same 1 mm arrival tolerance is sufficient;
        # in particular -1.2 mm is a valid closed reading for a -0.6 mm target.
        at_target = abs(g["opening_mm"] - target) <= 1.0
        if not ready and not at_target and now - self.gripper_last_send >= 0.2:
            sdk.command(self.robot, round(target * 1000), 200, 1, 0)
            self.touched_grip = True
            self.gripper_last_send = now
        self.gripper_ready = ready
        closing = self.gripper_home["zero_definition"] == "full_close"
        if ready and not hasattr(self, "arm"):
            channel(self).report(State.CLOSED if closing else State.OPEN)
        logical_position = (g["opening_mm"] - target) if closing else (target - g["opening_mm"])
        with (self.run / "gripper_home.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    {
                        "time": time.time(),
                        **g,
                        "target_feedback_mm": target,
                        "logical_position_mm": logical_position,
                        "ready": ready,
                    }
                )
                + "\n"
            )

    def _prepare_gripper_home(self):
        """Enable once when needed; raw closed-stop offset is not a blocker."""
        g = self.grip()
        opening = g["opening_mm"]
        feedback_low, feedback_high = GRIPPER_FEEDBACK_PLAUSIBLE_RANGE_MM
        if not np.isfinite(opening):
            raise RuntimeError("夹爪启动反馈包含无效数值")
        g = confirm_feedback(
            self,
            "homing_start_gripper_range",
            self.grip,
            lambda s: not feedback_low <= s["opening_mm"] <= feedback_high,
            lambda s: (
                f"夹爪启动反馈 {s['opening_mm']:.1f} mm 超出可信范围 "
                f"{feedback_low:g}～{feedback_high:g} mm，未发送夹爪指令"
            ),
            initial=g,
            require_enabled=False,
        )
        opening = g["opening_mm"]
        # Driver enable is the only purpose of this startup step.  Do not turn a
        # harmless encoder zero offset into an enable failure.  Disconnecting
        # this process does not disable the drive, so later stages read enabled
        # and return here without sending another enable command.
        if g["enabled"]:
            return
        if not self.auto_enable:
            raise RuntimeError("回零期间夹爪未使能")
        target = self.gripper_home["target_feedback_mm"]
        effort = int(self.gripper_home["effort_mNm"])
        self.event(
            "gripper_auto_enable",
            "夹爪未使能，正在通过 CAN 自动使能",
            initial_opening_mm=float(opening),
            initially_enabled=bool(g["enabled"]),
            target_feedback_mm=float(target),
        )
        deadline = time.monotonic() + GRIPPER_AUTO_ENABLE_TIMEOUT_S
        last_send = -float("inf")
        sends = 0
        while True:
            self.cancel_check()
            now = time.monotonic()
            if now >= deadline:
                raise RuntimeError(
                    f"夹爪自动使能超时：使能={g['enabled']}，开口反馈={g['opening_mm']:.1f} mm"
                )
            if now - last_send >= 0.2:
                sdk.command(self.robot, round(target * 1000), effort, 1, 0)
                self.touched_grip = True
                self.gripper_last_send = now
                last_send = now
                sends += 1
            self.wait(0.05)
            g = self.grip()
            opening = g["opening_mm"]
            if not np.isfinite(opening):
                raise RuntimeError("夹爪自动使能期间反馈包含无效数值")
            if not check_feedback(
                self,
                "homing_enable_gripper_range",
                not feedback_low <= opening <= feedback_high,
                f"夹爪自动使能期间反馈 {opening:.1f} mm 超出可信范围，已停止",
                g,
            ):
                self.wait(0.02)
                continue
            ready = bool(g["enabled"])
            with (self.run / "gripper_startup.jsonl").open("a") as log:
                log.write(
                    json.dumps(
                        {
                            "time": time.time(),
                            **g,
                            "target_feedback_mm": float(target),
                            "commands": sends,
                            "enable_confirmed": ready,
                        }
                    )
                    + "\n"
                )
            if ready:
                self.event(
                    "gripper_auto_enable",
                    "夹爪已自动使能，继续执行任务",
                    opening_mm=float(opening),
                    commands=sends,
                )
                return

    def _start_gripper_home(self, gripper):
        self.gripper_samples = []
        self.gripper_started = time.monotonic()
        self.gripper_last_send = -float("inf")
        self.gripper_ready = False
        self.gripper_home = gripper
        if not hasattr(self, "arm"):
            closing = gripper["zero_definition"] == "full_close"
            channel(self).report(State.CLOSING if closing else State.OPENING)
        self._prepare_gripper_home()
        self.update_gripper()

    def check_jaw_range(self, gripper):
        sdk.request_range(self.robot)
        deadline = time.monotonic() + 0.5
        while True:
            self.cancel_check()
            params = sdk.range_reply(self.robot)
            if 0 < params.time_stamp and 0 <= time.time() - params.time_stamp < 0.5:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("夹爪量程反馈缺失")
            self.wait(0.01)
        maximum = params.arm_gripper_teaching_param_feedback.max_range_config
        if maximum not in (70, 100) or gripper["target_feedback_mm"] > maximum:
            raise RuntimeError("夹爪反馈量程与最大开口配置不符，未改写量程")
