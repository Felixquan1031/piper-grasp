"""Loaded motion monitoring, restoration and bounded transport preload."""

import json
import time

import numpy as np

from . import sdk
from .journal import write_json
from . import confirmation as common
from . import contact as bottle
from .channel import State, channel
from .limits import BOTTLE_HOLDING_OPENING_TOLERANCE_MM

BOTTLE_TRANSFER_HOLD_MIN_EFFORT_NM = 0.25
BOTTLE_TRANSFER_HOLD_MAX_EFFORT_NM = 0.62


def holding_joint_tolerance(anchor, actual):
    tolerance = np.full(6, 0.4)
    for axis in (3, 5):
        if abs(anchor[axis]) <= 0.5 and abs(actual[axis]) <= 0.5:
            tolerance[axis] = 0.5
    return tolerance


def transfer_hold_settings(config):
    settings = config.get("bottle_transfer", {})
    effort = settings.get("hold_effort_mNm", 400)
    preload = settings.get("hold_preload_feedback_mm", 0.75)
    if (
        isinstance(effort, bool)
        or not isinstance(effort, int)
        or not 300 <= effort <= 500
        or effort > config.get("continuous_hold_effort_mNm", 500)
    ):
        raise ValueError("水瓶转运保持命令须为 300–500 mNm，且不高于抬升保持命令")
    if (
        isinstance(preload, bool)
        or not isinstance(preload, (int, float))
        or not np.isfinite(preload)
        or not 0.5 <= preload <= 1.0
    ):
        raise ValueError("水瓶转运位置预载须为反馈 0.5–1.0 mm")
    return effort, float(preload)


def preserve_torque_grasp_hold(arm, width, contact, config):
    """A torque grasp already installed its bounded hold; do not prepare twice."""
    expected = float(contact.get("median_opening_feedback_mm", float("nan")))
    target = float(contact.get("target_feedback_mm", float("nan")))
    effort = contact.get("hold_effort_mNm")
    if (
        not bottle.grasp_contact_confirmed(contact)
        or not np.isfinite([width, expected, target]).all()
        or not 5 <= target < expected < 84
        or not 0 < expected - target <= 1.0 + 1e-9
        or isinstance(effort, bool)
        or not isinstance(effort, int)
        or effort != config.get("continuous_hold_effort_mNm", 500)
        or abs(width - expected) > BOTTLE_HOLDING_OPENING_TOLERANCE_MM + 1e-9
    ):
        raise RuntimeError("阈值抓取的原保持命令或开口记录无效，未继续转运")
    state = common.confirm_feedback(
        arm,
        "pretransfer_motion_status",
        arm.state,
        lambda s: s.get("motion_status", 0) != 0,
        "提起后的关节仍在运动，未开始固定标点转运",
    )
    q = np.asarray(state["joints_mdeg"], float) / 1000
    monitor = TransferGripMonitor(arm, width)
    monitor.check(q, "preserve_torque_grasp_hold")
    sample = monitor.samples[-1]

    def read_hold():
        state = arm.state()
        monitor.check(np.asarray(state["joints_mdeg"], float) / 1000, "preserve_torque_grasp_hold")
        return monitor.samples[-1]

    try:
        sample = common.confirm_feedback(
            arm,
            "pretransfer_hold",
            read_hold,
            lambda s: (
                abs(s["effort_nm"]) > bottle.CONTINUOUS_CONTACT_FORCE_LIMIT_NM
                or abs(s["opening_mm"] - width) > BOTTLE_HOLDING_OPENING_TOLERANCE_MM + 1e-9
            ),
            lambda s: (
                "转运前原保持力矩仍超过 0.65 N·m，未继续运动"
                if abs(s["effort_nm"]) > bottle.CONTINUOUS_CONTACT_FORCE_LIMIT_NM
                else "转运夹爪开口偏差超过 2 mm，未继续运动"
            ),
            initial=sample,
        )
    except RuntimeError as error:
        write_json(
            arm.run / "transfer_hold_failure.json",
            {**monitor.samples[-1], "reason": "pretransfer_overload", "error": str(error)},
        )
        raise
    arm.bottle_hold_command = {
        "target_feedback_mm": target,
        "effort_mNm": effort,
        "reference_opening_mm": expected,
    }
    report = {
        "status": "existing_torque_hold_preserved",
        "state": state,
        "gripper": sample,
        "target_feedback_mm": target,
        "effort_mNm": effort,
        "extra_gripper_command_sent": False,
        "legacy_preparation_skipped": True,
    }
    write_json(arm.run / "transfer_hold.json", report)
    arm.event("holding", "沿用阈值抓取的原保持命令，直接进入固定标点转运")
    return float(sample["opening_mm"])


def prepare_transfer_hold(arm, width, contact, config, *, restore_torque_hold=False):
    """Prepare a bounded transfer hold after torque-only or historical grasping.

    A historical centering target can remain several encoder millimetres
    inside the bottle. Keep a smaller, bounded preload during transport
    and require new holding feedback before any further arm motion. A past
    hard trip is NOT waived: a currently overloaded jaw cannot be resumed.
    """
    if contact.get("status") == "torque_threshold_grasped" and not restore_torque_hold:
        return preserve_torque_grasp_hold(arm, width, contact, config)
    effort, preload = transfer_hold_settings(config)
    if restore_torque_hold:
        if contact.get("status") != "torque_threshold_grasped":
            raise RuntimeError("恢复原保持命令必须有阈值抓取记录")
        effort = int(contact["hold_effort_mNm"])
        if effort != config.get("continuous_hold_effort_mNm", 500):
            raise RuntimeError("原阈值保持命令与当前配置不同，不自动恢复")
    old_target = float(contact.get("target_feedback_mm", float("nan")))
    expected = float(contact.get("median_opening_feedback_mm", float("nan")))
    if (
        not bottle.grasp_contact_confirmed(contact)
        or not np.isfinite([old_target, expected, width]).all()
        or not 5 <= old_target < expected < 84
        or abs(width - expected) > 0.8
    ):
        raise RuntimeError("转运保持缺少已验收的夹持记录，不重新闭爪搜索")
    state = arm.state()
    anchor = np.asarray(state["joints_mdeg"], float) / 1000
    initial = arm.grip()

    def healthy_initial(sample):
        if (
            not sample["enabled"]
            or not np.isfinite([sample["opening_mm"], sample["effort_nm"], sample["timestamp_s"]]).all()
            or not 0 <= time.time() - sample["timestamp_s"] < 0.3
            or sample.get("status_code", 0) & 0x3F
        ):
            raise RuntimeError("转运前夹持反馈无效或仍有过载；不发送续接命令")
        return sample

    initial = common.confirm_feedback(
        arm,
        "prepare_transfer_initial",
        lambda: healthy_initial(arm.grip()),
        lambda s: (
            abs(s["opening_mm"] - width) > 0.8
            or abs(s["effort_nm"]) > bottle.CONTINUOUS_CONTACT_FORCE_LIMIT_NM
        ),
        "转运前夹持反馈无效或仍有过载；不发送续接命令",
        initial=healthy_initial(initial),
    )
    opening = float(initial["opening_mm"])
    target = max(old_target, opening - preload)
    arm.cancel_check()
    sdk.command(arm.robot, round(target * 1000), effort, 1, 0)
    arm.touched_grip = True
    arm.bottle_hold_command = {
        "target_feedback_mm": target,
        "effort_mNm": effort,
        "reference_opening_mm": opening,
    }
    command = {
        "time": time.time(),
        "phase": "transfer_bounded_hold",
        "previous_target_feedback_mm": old_target,
        "target_feedback_mm": target,
        "effort_mNm": effort,
        "preload_feedback_mm": opening - target,
        "initial_gripper": initial,
    }
    write_json(arm.run / "transfer_hold_command.json", command)
    started = time.monotonic()
    samples = []
    for key in (
        "prepare_transfer_joint_drift",
        "prepare_transfer_hard_force",
        "prepare_transfer_opening",
        "prepare_transfer_sustained_force",
    ):
        common.feedback_monitor(arm).reset(key)
    while time.monotonic() - started < 4.0:
        state = arm.state()
        sample = arm.grip()
        q = np.asarray(state["joints_mdeg"], float) / 1000
        delta = abs(q - anchor)
        tolerance = holding_joint_tolerance(anchor, q)
        # At near-zero wrist poses the stationary encoder can toggle by 0.431°.
        # Only J4/J6 inside this narrow zero region get the 0.5° envelope.
        row = {
            **sample,
            "time": time.time(),
            "actual_deg": q.tolist(),
            "anchor_deg": anchor.tolist(),
            "joint_deviation_deg": delta.tolist(),
            "joint_tolerance_deg": tolerance.tolist(),
            "target_feedback_mm": target,
            "effort_mNm": effort,
        }
        if common.feedback_trip(
            arm,
            "prepare_transfer_joint_drift",
            state.get("motion_status", 0) != 0 or np.any(delta > tolerance + 1e-9),
            state,
        ):
            write_json(
                arm.run / "transfer_hold_failure.json",
                {**row, "reason": "joint_drift", "motion_status": state.get("motion_status", 0)},
            )
            raise RuntimeError("转运保持准备期间关节离开原停位，未推进释放路径")
        if (
            not sample["enabled"]
            or not np.isfinite([sample["opening_mm"], sample["effort_nm"], sample["timestamp_s"]]).all()
            or not 0 <= time.time() - sample["timestamp_s"] < 0.3
            or sample.get("status_code", 0) & 0x3F
        ):
            raise RuntimeError("转运保持反馈过期、未使能或驱动故障")
        with (arm.run / "transfer_hold.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        force = abs(sample["effort_nm"])
        if common.feedback_trip(
            arm, "prepare_transfer_hard_force", force > bottle.CONTINUOUS_CONTACT_HARD_LIMIT_NM, sample
        ):
            write_json(arm.run / "transfer_hold_failure.json", row)
            raise RuntimeError(f"转运保持力矩 {sample['effort_nm']:.3f} N·m 连续超过 0.75 N·m 上限")
        opening_clear = common.check_feedback(
            arm,
            "prepare_transfer_opening",
            not opening - 0.5 <= sample["opening_mm"] <= opening + 0.5,
            "转运保持时夹爪开口变化超过 0.5 mm，不自动继续",
            sample,
        )
        if not samples or sample["timestamp_s"] > samples[-1]["timestamp_s"]:
            samples = (samples + [sample])[-10:]
        common.check_feedback(
            arm,
            "prepare_transfer_sustained_force",
            force > bottle.CONTINUOUS_CONTACT_FORCE_LIMIT_NM,
            "转运保持力矩持续超过 0.65 N·m，未继续运动",
            sample,
            minimum_duration_s=0.15,
        )
        if (
            bottle.fresh_grip_window(samples)
            and opening_clear
            and not common.feedback_monitor(arm).pending("prepare_transfer_hard_force")
            and not common.feedback_monitor(arm).pending("prepare_transfer_joint_drift")
        ):
            median = float(np.median([abs(s["effort_nm"]) for s in samples]))
            if (
                BOTTLE_TRANSFER_HOLD_MIN_EFFORT_NM <= median <= BOTTLE_TRANSFER_HOLD_MAX_EFFORT_NM
                and max(abs(s["effort_nm"]) for s in samples) <= 0.65
            ):
                held = float(np.median([s["opening_mm"] for s in samples]))
                report = {
                    **command,
                    "status": "bounded_transfer_hold_verified",
                    "median_opening_feedback_mm": held,
                    "median_abs_effort_nm": median,
                    "samples": samples,
                    "minimum_hold_effort_nm": BOTTLE_TRANSFER_HOLD_MIN_EFFORT_NM,
                    "maximum_hold_effort_nm": BOTTLE_TRANSFER_HOLD_MAX_EFFORT_NM,
                    "hard_limit_nm": 0.75,
                    "sustained_limit_nm": 0.65,
                    "independent_left_right_force_sensors": False,
                }
                write_json(arm.run / "transfer_hold.json", report)
                arm.event(
                    "holding",
                    "恢复原抓取保持力矩；稳定后执行剩余固定标点"
                    if restore_torque_hold
                    else "转运采用较低保持力矩；稳定后只执行剩余路径",
                )
                return held
        arm.wait(0.05)
    median = float(np.median([abs(s["effort_nm"]) for s in samples]))
    stable_window = bottle.fresh_grip_window(samples)
    spread = max(s["opening_mm"] for s in samples) - min(s["opening_mm"] for s in samples)
    error = (
        (
            "恢复原保持力矩后未形成稳定转运保持，未继续运动"
            if restore_torque_hold
            else "较低力矩下未形成稳定转运保持，未继续运动"
        )
        + f"（最近窗口力矩中位数 {median:.3f} N·m，要求 "
        f"{BOTTLE_TRANSFER_HOLD_MIN_EFFORT_NM:.2f}–{BOTTLE_TRANSFER_HOLD_MAX_EFFORT_NM:.2f} N·m；"
        f"开口稳定窗口={stable_window}，开口波动 {spread:.3f} mm）"
    )
    write_json(
        arm.run / "transfer_hold_failure.json",
        {
            **row,
            "error": error,
            "reason": "stable_hold_timeout",
            "recent_samples": samples,
            "stable_window": stable_window,
            "opening_spread_mm": spread,
            "median_abs_effort_nm": median,
            "minimum_hold_effort_nm": BOTTLE_TRANSFER_HOLD_MIN_EFFORT_NM,
            "maximum_hold_effort_nm": BOTTLE_TRANSFER_HOLD_MAX_EFFORT_NM,
            "hard_limit_nm": 0.75,
            "sustained_limit_nm": 0.65,
        },
    )
    raise RuntimeError(error)


class TransferGripMonitor:
    """Confirm software trips with three distinct consecutive feedback samples."""

    def __init__(self, arm, width):
        self.arm, self.width = arm, float(width)
        self.run = arm.run
        self.samples = []

    def check(self, q, phase, *, state=None):
        bus = channel(self.arm)
        grip = bus.cycle_sample(state, self.width)
        shared = grip is not None
        if not shared:
            grip = self.arm.grip()
        self.last_grip = grip
        row = {
            "time": time.time(),
            "actual_deg": np.asarray(q).tolist(),
            "phase": phase,
            **grip,
            "reference_opening_feedback_mm": self.width,
            "opening_deviation_mm": abs(grip["opening_mm"] - self.width),
            "opening_tolerance_mm": BOTTLE_HOLDING_OPENING_TOLERANCE_MM,
        }
        force = abs(float(grip["effort_nm"]))
        reason = None
        if (
            not grip["enabled"]
            or not np.isfinite([grip["opening_mm"], grip["effort_nm"], grip["timestamp_s"]]).all()
            or not 0 <= time.time() - grip["timestamp_s"] < 0.3
            or grip.get("status_code", 0) & 0x3F
        ):
            reason = "转运夹持反馈无效或过期"
        elif common.feedback_trip(
            self, "transfer_hard_force", force > bottle.CONTINUOUS_CONTACT_HARD_LIMIT_NM, grip
        ):
            reason = f"转运夹持力矩连续超过 0.75 N·m 保护上限（实测 {grip['effort_nm']:.3f} N·m）"
        if (
            not shared
            and reason is None
            and common.feedback_trip(
                self,
                "transfer_opening",
                row["opening_deviation_mm"] > BOTTLE_HOLDING_OPENING_TOLERANCE_MM + 1e-9,
                grip,
            )
        ):
            reason = (
                f"转运夹爪开口偏差超过 {BOTTLE_HOLDING_OPENING_TOLERANCE_MM:g} mm："
                f"参考 {self.width:.3f} mm，实际 {grip['opening_mm']:.3f} mm，"
                f"偏差 {row['opening_deviation_mm']:.3f} mm"
            )
        if not self.samples or grip["timestamp_s"] > self.samples[-1]["timestamp_s"]:
            self.samples = (self.samples + [row])[-20:]
            with (self.arm.run / "transfer_grip.jsonl").open("a") as log:
                log.write(json.dumps(row) + "\n")
        if reason is None and common.feedback_trip(
            self,
            "transfer_sustained_force",
            force > bottle.CONTINUOUS_CONTACT_FORCE_LIMIT_NM,
            grip,
            minimum_duration_s=0.15,
        ):
            reason = "转运夹持力矩持续超过 0.65 N·m 保护上限"
        if reason is not None:
            write_json(
                self.arm.run / "transfer_failure.json",
                {
                    "error": reason,
                    **row,
                    "recent_samples": self.samples,
                    "hard_limit_nm": 0.75,
                    "sustained_limit_nm": 0.65,
                    "sustained_duration_s": 0.15,
                },
            )
            bus.report(State.FAULT, reason)
            raise RuntimeError(reason)
        return not (
            common.feedback_monitor(self).pending()
            or (shared and common.feedback_monitor(self.arm).pending("holding_opening"))
        )
