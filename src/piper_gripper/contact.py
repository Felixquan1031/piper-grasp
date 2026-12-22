"""Bottle contact detection and bounded holding commands."""

import json
import time

import numpy as np

from . import sdk
from .journal import write_json
from . import confirmation as common
from .limits import opening_settled


def fresh_grip_window(samples):
    if len(samples) < 10:
        return False
    rows = samples[-10:]
    stamps = np.array([s["timestamp_s"] for s in rows])
    widths = [round(s["opening_mm"] * 1000) for s in rows]
    return bool(
        np.all(np.diff(stamps) > 0)
        and stamps[-1] - stamps[0] >= 0.4
        and max(widths) - min(widths) <= 200
        and all(s["enabled"] for s in rows)
    )


CLOSE_STEP_MM = 0.5
CONTINUOUS_CONTACT_FORCE_LIMIT_NM = 0.65
CONTINUOUS_CONTACT_HARD_LIMIT_NM = 0.75
MAX_DIAMETER_COMPRESSION_FEEDBACK_MM = 12.0
MIN_CENTERING_MOTION_MM = 0.2
MIN_CENTERING_PRELOAD_MM = 0.75


def two_sided_seating_evidence(
    samples, target, first_contact_width, diameter_feedback, minimum_effort_nm=0.55, maximum_effort_nm=0.62
):
    """Legacy force-stop recovery only: infer seating from the old log format.

    The installed gripper reports one motor torque for its mechanically
    coupled parallel fingers.  It cannot measure the two fingers separately.
    A stable first load is therefore never enough: the encoder must continue
    closing through a bounded centering stroke and then stall under sustained
    load inside the RGB-D bottle-diameter band.
    """
    if not fresh_grip_window(samples):
        return False
    width = float(np.median([s["opening_mm"] for s in samples]))
    lag = width - target
    effort = float(np.median([abs(s["effort_nm"]) for s in samples]))
    return bool(
        first_contact_width - width >= MIN_CENTERING_MOTION_MM
        and lag >= MIN_CENTERING_PRELOAD_MM
        and diameter_feedback - MAX_DIAMETER_COMPRESSION_FEEDBACK_MM <= width <= diameter_feedback + 0.5
        and minimum_effort_nm <= effort <= maximum_effort_nm
        and max(abs(s["effort_nm"]) for s in samples) <= CONTINUOUS_CONTACT_FORCE_LIMIT_NM
    )


GRASP_SUCCESS_TORQUE_NM = 0.5
BOTTLE_CLOSE_TIMEOUT_S = 45.0
BOTTLE_FAST_CLOSE_TIMEOUT_S = 2.0
BOTTLE_HOLD_PRELOAD_FEEDBACK_MM = 0.75
BOTTLE_CLOSE_FOLLOW_INTERVAL_S = 0.08
BOTTLE_FAST_CLOSE_RATE_FEEDBACK_MM_S = 40.0


def grasp_contact_confirmed(contact):
    """Read current torque-only records and historical seated-grasp records."""
    if contact.get("status") == "post_contact_centering_seated":
        return True
    if contact.get("status") != "torque_threshold_grasped":
        return False
    try:
        force = float(contact["confirmed_abs_effort_nm"])
    except (KeyError, TypeError, ValueError):
        return False
    return bool(np.isfinite(force) and GRASP_SUCCESS_TORQUE_NM < force <= CONTINUOUS_CONTACT_HARD_LIMIT_NM)


def close_bottle_by_torque(arm, c, *, continuous, operator_confirmed_target=False):
    """A new post-command feedback sample above 0.5 N·m confirms grasping.

    Incremental motion follows encoder feedback; fast motion advances the
    target on a time base. Diameter, centering, stable opening and multi-sample
    contact windows are not acceptance conditions.
    Arm/driver health and cancellation stay live; software force trips require
    three distinct consecutive feedback samples.
    """
    started = time.monotonic()
    last = None
    last_stamp = -float("inf")
    target = None
    step = 0
    phase = "initial"
    last_command = started
    drive_effort = int(c.get("continuous_contact_effort_mNm", 620))
    hold_effort = int(c.get("continuous_hold_effort_mNm", 500))
    close_motion = c.get("bottle_close_motion", "incremental")
    if close_motion not in ("incremental", "fast"):
        raise ValueError("未知闭爪推进方式（可选 incremental、fast）")
    timeout = BOTTLE_FAST_CLOSE_TIMEOUT_S if close_motion == "fast" else BOTTLE_CLOSE_TIMEOUT_S
    initial_width = None
    motion_started = None
    first_sent = None
    common.feedback_monitor(arm).reset("initial_contact")
    common.feedback_monitor(arm).reset("bottle_close_force")
    if not 500 < drive_effort <= 650 or not 300 <= hold_effort < drive_effort:
        raise ValueError(
            "力矩阈值闭爪须使用大于 500 且不超过 650 mNm 的命令；保持命令须为 300 mNm 以上且低于闭爪命令"
        )

    def send(value, effort, command_phase):
        arm.cancel_check()
        arm.state()
        sdk.command(arm.robot, round(value * 1000), effort, 1, 0)
        arm.touched_grip = True
        with (arm.run / "gripper_close_commands.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    {
                        "time": time.time(),
                        "step": step,
                        "phase": command_phase,
                        "target_feedback_mm": value,
                        "effort_mNm": effort,
                        "close_motion": close_motion,
                        "target_rate_feedback_mm_s": (
                            BOTTLE_FAST_CLOSE_RATE_FEEDBACK_MM_S if close_motion == "fast" else None
                        ),
                        "continuous": continuous,
                        "confirmation": "absolute_torque_threshold",
                    }
                )
                + "\n"
            )

    try:
        while time.monotonic() - started < timeout:
            arm.cancel_check()
            state = arm.state()
            sample = arm.grip()
            last = {
                key: (None if isinstance(value, (float, np.floating)) and not np.isfinite(value) else value)
                for key, value in sample.items()
            }
            with (arm.run / "gripper_close.jsonl").open("a") as log:
                log.write(
                    json.dumps(
                        {
                            "phase": phase,
                            "step": step,
                            "target_feedback_mm": target,
                            "close_motion": close_motion,
                            "elapsed_s": time.monotonic() - started,
                            "continuous": continuous,
                            "joints_mdeg": state["joints_mdeg"],
                            **last,
                        }
                    )
                    + "\n"
                )
            if (
                not all(np.isfinite(sample[k]) for k in ("opening_mm", "effort_nm", "timestamp_s"))
                or not 0 <= time.time() - sample["timestamp_s"] < 0.3
                or not sample["enabled"]
                or sample.get("status_code", 0) & 0x3F
            ):
                raise RuntimeError("闭爪反馈过期、未使能或驱动故障")
            force = abs(float(sample["effort_nm"]))
            if not common.check_feedback(
                arm,
                "bottle_close_force",
                force > CONTINUOUS_CONTACT_HARD_LIMIT_NM,
                f"闭爪力矩 {sample['effort_nm']:.3f} N·m 连续超出上限 "
                f"±{CONTINUOUS_CONTACT_HARD_LIMIT_NM:.3f} N·m",
                sample,
            ):
                arm.wait(0.02)
                continue
            if sample["timestamp_s"] < last_stamp:
                raise RuntimeError("夹爪反馈时间倒退")
            if sample["timestamp_s"] == last_stamp:
                arm.wait(0.02)
                continue
            last_stamp = sample["timestamp_s"]
            width = float(sample["opening_mm"])
            if first_sent is None:
                # Clearing an isolated spike is permitted. Do not close into a
                # persistent pre-load or count an old packet as new contact.
                if not common.check_feedback(
                    arm,
                    "initial_contact",
                    force > GRASP_SUCCESS_TORQUE_NM,
                    "闭爪前已有持续负载，未发送闭合指令",
                    sample,
                ):
                    arm.wait(0.02)
                    continue
                if width <= 5.0:
                    raise RuntimeError("夹爪已到闭合行程末端，未确认抓取")
            elif sample["timestamp_s"] <= first_sent:
                arm.wait(0.02)
                continue
            elif force > GRASP_SUCCESS_TORQUE_NM:
                if not 5.0 < width < 84.0:
                    raise RuntimeError("接触开度不在持瓶范围内，未确认抓取")
                # Replace the inward closing goal immediately with a local
                # holding preload. No second contact/settling gate is applied.
                close_target = target
                target = round(min(width, max(5.0, width - BOTTLE_HOLD_PRELOAD_FEEDBACK_MM)), 3)
                phase = "holding"
                send(target, hold_effort, phase)
                arm.bottle_hold_command = {
                    "target_feedback_mm": target,
                    "effort_mNm": hold_effort,
                    "reference_opening_mm": width,
                }
                evidence = {
                    "status": "torque_threshold_grasped",
                    "step": step,
                    "close_motion": close_motion,
                    "target_rate_feedback_mm_s": (
                        BOTTLE_FAST_CLOSE_RATE_FEEDBACK_MM_S if close_motion == "fast" else None
                    ),
                    "target_feedback_mm": target,
                    "closing_target_feedback_mm": close_target,
                    "opening_feedback_mm": width,
                    "median_opening_feedback_mm": width,
                    "confirmed_abs_effort_nm": force,
                    "median_abs_effort_nm": force,
                    "grasp_success_torque_nm": GRASP_SUCCESS_TORQUE_NM,
                    "threshold_comparison": "strictly_greater_than",
                    "first_close_command_s": first_sent,
                    "trigger_sample": sample,
                    "samples": [sample],
                    "hold_effort_mNm": hold_effort,
                    "hard_instantaneous_effort_nm": CONTINUOUS_CONTACT_HARD_LIMIT_NM,
                    "force_trip_consecutive_samples": 3,
                    "confirmation": "absolute_torque_threshold",
                    "visual_confirmation": False,
                    "continuous_close": continuous,
                    "independent_left_right_force_sensors": False,
                    "operator_confirmed_target": bool(operator_confirmed_target),
                    "elapsed_s": time.monotonic() - started,
                }
                write_json(arm.run / "contact.json", evidence)
                write_json(
                    arm.run / "close_contact_progress.json",
                    {
                        "contact_confirmed": True,
                        "opening_feedback_mm": width,
                        "confirmed_abs_effort_nm": force,
                        "evidence": "contact.json",
                        "lift_started": False,
                    },
                )
                arm.event("contact", f"夹爪反馈力矩绝对值 {force:.3f} N·m 大于 0.5 N·m，抓取成功")
                return width, evidence
            elapsed = time.monotonic() - last_command
            if close_motion == "fast":
                # Keep the original first increment and 5 mm endpoint, then
                # advance continuously without waiting at each encoder goal.
                # The rate is SDK feedback travel, not physical jaw travel.
                now = time.monotonic()
                if initial_width is None:
                    initial_width = width
                    motion_started = now
                ramp = (
                    initial_width
                    - CLOSE_STEP_MM
                    - BOTTLE_FAST_CLOSE_RATE_FEEDBACK_MM_S * (now - motion_started)
                )
                next_target = round(max(5.0, min(width, ramp, target if target is not None else width)), 3)
                advance = target is None or next_target < target
            else:
                # Original 0.5 mm following and loaded-jaw pacing.
                advance = target is None or (
                    target > 5.0
                    and (
                        elapsed >= 0.5
                        or (elapsed + 1e-9 >= BOTTLE_CLOSE_FOLLOW_INTERVAL_S and width <= target + 0.2)
                    )
                )
                next_target = round(
                    max(5.0, (width if target is None else min(width, target)) - CLOSE_STEP_MM), 3
                )
            if advance:
                target = next_target
                step += 1
                phase = "torque_closing"
                send(target, drive_effort, phase)
                last_command = time.monotonic()
                if step == 1:
                    first_sent = time.time()
                    arm.event(
                        "closing",
                        (
                            "快速闭爪中：目标连续推进，等待反馈力矩绝对值大于 0.5 N·m"
                            if close_motion == "fast"
                            else "闭爪中：等待反馈力矩绝对值大于 0.5 N·m"
                        ),
                    )
            arm.wait(0.02)
        raise RuntimeError(f"闭爪等待 {timeout:g} 秒，力矩绝对值未大于 0.5 N·m，未确认抓取")
    except Exception as error:
        arm.gripper_failure = {
            "error": str(error),
            "phase": phase,
            "step": step,
            "close_motion": close_motion,
            "target_feedback_mm": target,
            "last_feedback": last,
            "contact_confirmed": False,
            "confirmation": "absolute_torque_threshold",
            "grasp_success_torque_nm": GRASP_SUCCESS_TORQUE_NM,
            "visual_confirmation": False,
            "continuous_close": continuous,
            "lift_started": False,
        }
        write_json(arm.run / "gripper_close_failure.json", arm.gripper_failure)
        raise


def stabilize_existing_bottle_hold(
    arm, target_feedback, first_contact_width, diameter_feedback, c, source_evidence=None
):
    """Re-establish a lower-force stable hold after a validated force stop.

    This is not a new contact search.  The caller must first prove that the
    previous run reached post-contact centering and that the current arm/jaw
    state still matches it.  One lower-effort command is sent, then fresh
    encoder/torque feedback must independently pass the hold window.
    """
    target = float(target_feedback)
    first = float(first_contact_width)
    diameter = float(diameter_feedback)
    effort = int(c.get("continuous_hold_effort_mNm", 500))
    minimum = float(c.get("continuous_hold_min_nm", 0.40))
    maximum = float(c.get("continuous_contact_max_nm", 0.62))
    if not all(np.isfinite([target, first, diameter])) or not 5 < target < first < 86:
        raise ValueError("续抬升的历史夹持反馈无效")
    arm.cancel_check()
    arm.state()
    sdk.command(arm.robot, round(target * 1000), effort, 1, 0)
    arm.touched_grip = True
    with (arm.run / "gripper_hold_commands.jsonl").open("a") as log:
        log.write(
            json.dumps(
                {
                    "time": time.time(),
                    "phase": "resume_lower_force_hold",
                    "target_feedback_mm": target,
                    "effort_mNm": effort,
                }
            )
            + "\n"
        )
    samples = []
    started = time.monotonic()
    last = None
    for key in ("bottle_resume_hold_force", "bottle_resume_hold_opening"):
        common.feedback_monitor(arm).reset(key)
    while time.monotonic() - started < 4.0:
        arm.cancel_check()
        state = arm.state()
        sample = arm.grip()
        last = sample
        if (
            not all(np.isfinite(sample[k]) for k in ("opening_mm", "effort_nm", "timestamp_s"))
            or not 0 <= time.time() - sample["timestamp_s"] < 0.3
            or not sample["enabled"]
            or sample.get("status_code", 0) & 0x3F
        ):
            raise RuntimeError("续抬升保持反馈过期、未使能或驱动故障")
        force_clear = common.check_feedback(
            arm,
            "bottle_resume_hold_force",
            abs(sample["effort_nm"]) > CONTINUOUS_CONTACT_HARD_LIMIT_NM,
            f"续抬升保持力矩 {sample['effort_nm']:.3f} N·m 连续超出上限 "
            f"±{CONTINUOUS_CONTACT_HARD_LIMIT_NM:.3f} N·m",
            sample,
        )
        opening_clear = common.check_feedback(
            arm,
            "bottle_resume_hold_opening",
            sample["opening_mm"] < diameter - MAX_DIAMETER_COMPRESSION_FEEDBACK_MM - 0.2
            or sample["opening_mm"] > first + 0.5,
            "续抬升保持期间夹爪开口离开已验证瓶身范围",
            sample,
        )
        row = {
            "phase": "resume_lower_force_hold",
            "elapsed_s": time.monotonic() - started,
            "target_feedback_mm": target,
            "effort_mNm": effort,
            "joints_mdeg": state["joints_mdeg"],
            **sample,
        }
        with (arm.run / "gripper_hold.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        if not samples or sample["timestamp_s"] > samples[-1]["timestamp_s"]:
            samples = (samples + [sample])[-10:]
        if fresh_grip_window(samples) and force_clear and opening_clear:
            median = float(np.median([abs(x["effort_nm"]) for x in samples]))
            if median > maximum:
                raise RuntimeError(f"续抬升稳定保持力矩 {median:.3f} N·m 超出上限 {maximum:.2f} N·m")
            if two_sided_seating_evidence(samples, target, first, diameter, minimum, maximum):
                width = float(np.median([x["opening_mm"] for x in samples]))
                evidence = {
                    "status": "post_contact_centering_seated",
                    "resumed_after_force_stop": True,
                    "target_feedback_mm": target,
                    "first_contact_opening_feedback_mm": first,
                    "diameter_feedback_estimate_mm": diameter,
                    "median_opening_feedback_mm": width,
                    "median_abs_effort_nm": median,
                    "hold_effort_mNm": effort,
                    "minimum_lift_effort_nm": minimum,
                    "maximum_lift_effort_nm": maximum,
                    "hard_instantaneous_effort_nm": CONTINUOUS_CONTACT_HARD_LIMIT_NM,
                    "samples": samples,
                    "source_evidence": source_evidence or {},
                    "confirmation": "recorded_centering_plus_fresh_lower_force_hold",
                    "visual_confirmation": True,
                    "continuous_close": True,
                    "elapsed_s": time.monotonic() - started,
                }
                write_json(arm.run / "contact.json", evidence)
                arm.event("contact", "较低保持命令下形成新鲜稳定夹持窗口；准备提起")
                return width, evidence
        arm.wait(0.05)
    raise RuntimeError("续抬升未形成较低力矩的稳定保持窗口；保持原位，不提起")


def close_empty_at_home(arm, config, *, home_verified=False):
    """Close the verified-empty gripper only after all six joints reach zero."""
    target = float(config["closed_feedback_mm"])
    effort = config.get("close_effort_mNm", 200)
    if (
        not np.isfinite(target)
        or not -2 <= target <= 2
        or isinstance(effort, bool)
        or not isinstance(effort, int)
        or not 50 <= effort <= 200
    ):
        raise ValueError("回零后的空夹爪闭合参数无效")
    initial = arm.grip()
    if not initial["enabled"] or not np.isfinite(initial["opening_mm"]):
        raise RuntimeError("回零后的夹爪反馈无效，未执行闭合")
    if not home_verified:
        from common import confirm_joint_feedback

        confirm_joint_feedback(arm, np.zeros(6), 0.3, "闭合空夹爪前六轴离开零位")
    arm.event("gripper_close", "六轴零位已确认，闭合空夹爪")
    samples = []
    started = time.monotonic()
    deadline = started + 25.0
    last_send = -float("inf")
    sends = 0
    with (arm.run / "gripper_home.jsonl").open("a") as log:
        while time.monotonic() < deadline:
            state = arm.state()
            grip = arm.grip()
            if not grip["enabled"] or not np.isfinite([grip["opening_mm"], grip["effort_nm"]]).all():
                raise RuntimeError("闭合空夹爪期间反馈无效或夹爪失能")
            if not samples or grip["timestamp_s"] > samples[-1]["timestamp_s"]:
                samples = (samples + [grip])[-5:]
            ready = bool(opening_settled(samples, target))
            row = {
                "time": time.time(),
                "target_feedback_mm": target,
                "transmissions": sends,
                "ready": ready,
                "joints_mdeg": state["joints_mdeg"],
                **grip,
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            if ready:
                actual = float(np.median([sample["opening_mm"] for sample in samples]))
                result = {
                    "target_feedback_mm": target,
                    "settled_feedback_mm": actual,
                    "effort_mNm": effort,
                    "elapsed_s": time.monotonic() - started,
                    "transmissions": sends,
                    "empty_gripper": True,
                }
                write_json(arm.run / "gripper_home_result.json", result)
                arm.event("gripper_closed", f"空夹爪已闭合，稳定反馈 {actual:.1f} mm")
                return result
            now = time.monotonic()
            if now - last_send >= 0.2 and grip["opening_mm"] > target + 0.5:
                arm.cancel_check()
                sdk.command(arm.robot, round(target * 1000), effort, 1, 0)
                arm.touched_grip = True
                last_send = now
                sends += 1
            arm.wait(0.05)
    raise RuntimeError(f"空夹爪闭合未到位：目标 {target:.1f} mm，实际 {grip['opening_mm']:.1f} mm")
