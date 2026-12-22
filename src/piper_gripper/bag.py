"""Deformable handle policies shared by all three bag tasks."""

import json
import time
import numpy as np
from . import confirmation as common
from . import sdk as jaw_sdk
from .journal import write_json
from .limits import opening_settled


def contact_evidence(samples, target, c):
    if len(samples) < 10:
        return False
    rows = samples[-10:]
    stamps = np.array([s["timestamp_s"] for s in rows])
    values = np.array([[s["opening_mm"], abs(s["effort_nm"])] for s in rows])
    if not np.isfinite(values).all() or not np.isfinite(stamps).all():
        return False
    return bool(
        all(s["enabled"] and not s.get("status_code", 0) & 0x3F for s in rows)
        and np.all(np.diff(stamps) > 0)
        and stamps[-1] - stamps[0] >= 0.4
        and np.ptp(values[:, 0]) <= 0.2
        and np.median(values[:, 0]) - target >= 0.25
        and np.min(values[:, 0]) >= c["minimum_contact_feedback_mm"]
        and c["contact_min_nm"] <= np.median(values[:, 1]) <= c["contact_max_nm"]
        and np.max(values[:, 1]) <= c["force_limit_nm"]
    )


def close_handle_direct(arm, q, g, c):
    """User-requested direct close; torque protects motion but is not a contact gate."""
    target = (
        c.get("grasp_target_feedback_mm", c["closed_feedback_mm"])
        if "visible_strap_width_m" in g
        else c["closed_feedback_mm"]
    )
    started = time.monotonic()
    samples = []
    sent = False
    overforce = []
    initial_opening = None
    active_effort = c["close_effort_mNm"]
    command_target = target
    command_phase = "final_close"
    sustained_limit = c["force_limit_nm"]
    instant_limit = c.get("close_instant_force_limit_nm", sustained_limit)
    required = max(3, c.get("close_force_trip_samples", 3))
    for key in ("bag_direct_hard_force", "bag_direct_joint_drift"):
        common.feedback_monitor(arm).reset(key)
    # Stable feedback at the original open position is a stalled actuator,
    # not a completed pinch. This is an opening bound, not a force window.
    limit = c["closed_feedback_mm"] + max(
        1.0,
        (g.get("visible_strap_width_m", 0.0) + c["opening_margin_m"] if "visible_strap_width_m" in g else 0.0)
        / c["actual_max_opening_m"]
        * (c["open_feedback_mm"] - c["closed_feedback_mm"]),
    )
    stage_step = c.get("close_free_stage_step_mm")
    stage_margin = c.get("close_free_stage_margin_mm", 5.0)
    stage_effort = c.get("close_free_stage_effort_mNm", c["close_effort_mNm"])
    stage_boundary = limit + stage_margin

    def next_command(opening):
        """Stop and settle in free space before the final paper-handle pinch."""
        if stage_step is not None and opening > stage_boundary + 1.0:
            return max(stage_boundary, opening - stage_step), stage_effort, "free_close_stage"
        return target, c["close_effort_mNm"], "final_close"

    while time.monotonic() - started < 12:
        state = arm.state()
        s = arm.grip()
        with (arm.run / "gripper_direct_close.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    {
                        "target_feedback_mm": target,
                        "command_target_feedback_mm": command_target,
                        "close_phase": command_phase,
                        **s,
                    }
                )
                + "\n"
            )
        effort = abs(s["effort_nm"])
        if effort > sustained_limit:
            if not overforce or s["timestamp_s"] > overforce[-1]["timestamp_s"]:
                overforce = (overforce + [s])[-required:]
        else:
            overforce = []
        sustained = (
            len(overforce) >= required and overforce[-1]["timestamp_s"] - overforce[0]["timestamp_s"] >= 0.04
        )
        hard_force = common.feedback_trip(arm, "bag_direct_hard_force", effort > instant_limit, s)
        if not s["enabled"] or hard_force or sustained:
            reason = (
                "直接闭合期间夹爪驱动失能"
                if not s["enabled"]
                else f"直接闭合力矩 {s['effort_nm']:.3f} N·m 触发保护"
                f"（持续上限 {sustained_limit:.3f}，较高阈值 {instant_limit:.3f} N·m，至少三次新反馈）"
            )
            report = {
                "error": reason,
                "last_feedback": s,
                "target_feedback_mm": target,
                "lift_started": False,
                "sustained_force_limit_nm": sustained_limit,
                "instant_force_limit_nm": instant_limit,
                "required_consecutive_samples": required,
                "recent_overforce_samples": overforce,
            }
            arm.gripper_failure = report
            write_json(arm.run / "gripper_close_failure.json", report)
            raise RuntimeError(reason)
        common.check_feedback(
            arm,
            "bag_direct_joint_drift",
            max(abs(np.array(state["joints_mdeg"]) / 1000 - q)) > 0.4,
            "直接闭合时机械臂移动",
            state,
        )
        if (
            overforce
            or common.feedback_monitor(arm).pending("bag_direct_hard_force")
            or common.feedback_monitor(arm).pending("bag_direct_joint_drift")
        ):
            arm.wait(0.05)
            continue
        if not sent:
            initial_opening = s["opening_mm"]
            if stage_step is None:
                command_target = target
                active_effort = (
                    c.get("close_start_effort_mNm", c["close_effort_mNm"])
                    if initial_opening > limit
                    else c["close_effort_mNm"]
                )
                command_phase = "final_close"
            else:
                command_target, active_effort, command_phase = next_command(initial_opening)
            jaw_sdk.command(arm.robot, round(command_target * 1000), active_effort, 1, 0)
            arm.touched_grip = True
            sent = True
            samples = []
            arm.event(
                "direct_closing",
                f"直接闭合至 {command_target:.1f} mm，力矩 {active_effort} mNm；力矩异常须连续多次反馈确认",
                close_phase=command_phase,
            )
        elif not samples or s["timestamp_s"] > samples[-1]["timestamp_s"]:
            samples = (samples + [s])[-10:]
        if (
            stage_step is None
            and sent
            and active_effort != c["close_effort_mNm"]
            and (initial_opening - s["opening_mm"] >= 3 or s["opening_mm"] <= limit)
        ):
            active_effort = c["close_effort_mNm"]
            jaw_sdk.command(arm.robot, round(target * 1000), active_effort, 1, 0)
            arm.event("closing_low_effort", f"夹爪已收拢，降至 {active_effort} mNm，继续同一闭合目标")
        stage_settled = (
            command_phase == "free_close_stage"
            and len(samples) >= 5
            and samples[-1]["timestamp_s"] - samples[-5]["timestamp_s"] >= 0.18
            and np.ptp([x["opening_mm"] for x in samples[-5:]]) <= 0.2
            and abs(np.median([x["opening_mm"] for x in samples[-5:]]) - command_target) <= 1.0
        )
        if stage_settled:
            previous_target = command_target
            command_target, active_effort, command_phase = next_command(s["opening_mm"])
            if command_target >= previous_target - 0.5:
                raise RuntimeError("直接闭爪分段目标未向内收拢，未开始抓取")
            jaw_sdk.command(arm.robot, round(command_target * 1000), active_effort, 1, 0)
            samples = []
            arm.event(
                "direct_close_stage",
                f"空行程分段 {previous_target:.1f} mm 已停稳，继续至 {command_target:.1f} mm，力矩 {active_effort} mNm",
                close_phase=command_phase,
            )
            continue
        if (
            time.monotonic() - started >= 1
            and len(samples) == 10
            and samples[-1]["timestamp_s"] - samples[0]["timestamp_s"] >= 0.4
            and np.ptp([x["opening_mm"] for x in samples]) <= 0.2
            and command_phase == "final_close"
            and not common.feedback_monitor(arm).pending("bag_direct_hard_force")
            and not overforce
            and not common.feedback_monitor(arm).pending("bag_direct_joint_drift")
        ):
            width = float(np.median([x["opening_mm"] for x in samples]))
            if width > limit:
                arm.wait(0.05)
                continue
            write_json(
                arm.run / "contact.json",
                {
                    "status": "direct_close_settled",
                    "opening_feedback_mm": width,
                    "target_feedback_mm": target,
                    "command_effort_mNm": c["close_effort_mNm"],
                    "samples": samples,
                    "staged_free_close": stage_step is not None,
                    "free_stage_step_mm": stage_step,
                    "free_stage_effort_mNm": stage_effort,
                    "empty_closed_feedback_mm": c["closed_feedback_mm"],
                    "torque_window_required": False,
                    "grasp_verified": False,
                    "requires_lift_verification": c.get("visual_lift_verification", True),
                },
            )
            return width
        arm.wait(0.05)
    raise RuntimeError("直接闭合未进入夹持范围或反馈未稳定，未开始抬升")


def close_handle(arm, q, g, c):
    start = time.monotonic()
    samples = []
    target = None
    last_send = 0.0
    for key in ("bag_incremental_force", "bag_incremental_joint_drift", "bag_incremental_hold_force"):
        common.feedback_monitor(arm).reset(key)
    # Stop short of the encoder mechanical end stop, which cannot prove grasp.
    floor = c["closed_feedback_mm"] + 0.5
    earliest = c["closed_feedback_mm"] + (g["visible_strap_width_m"] + c["opening_margin_m"]) / c[
        "actual_max_opening_m"
    ] * (c["open_feedback_mm"] - c["closed_feedback_mm"])
    while time.monotonic() - start < c["close_timeout_s"]:
        state = arm.state()
        s = arm.grip()
        now = time.monotonic()
        # Record the triggering sample too, not only earlier healthy samples.
        with (arm.run / "gripper_close.jsonl").open("a") as log:
            log.write(json.dumps({"target_feedback_mm": target, **s}) + "\n")
        force_trip = common.feedback_trip(
            arm, "bag_incremental_force", abs(s["effort_nm"]) > c["force_limit_nm"], s
        )
        if not s["enabled"] or force_trip:
            reason = (
                "提手闭爪期间夹爪失能"
                if not s["enabled"]
                else f"提手闭爪力矩 {s['effort_nm']:.3f} N·m 超过 ±{c['force_limit_nm']:.3f} N·m"
            )
            arm.gripper_failure = {
                "error": reason,
                "last_feedback": s,
                "state": state,
                "target_feedback_mm": target,
                "lift_started": False,
                "contact_confirmed": False,
            }
            write_json(arm.run / "gripper_close_failure.json", arm.gripper_failure)
            raise RuntimeError(reason)
        common.check_feedback(
            arm,
            "bag_incremental_joint_drift",
            max(abs(np.array(state["joints_mdeg"]) / 1000 - q)) > 0.4,
            "提手闭爪时机械臂移动",
            state,
        )
        if common.feedback_monitor(arm).pending("bag_incremental_force") or common.feedback_monitor(
            arm
        ).pending("bag_incremental_joint_drift"):
            arm.wait(0.05)
            continue
        if not samples or s["timestamp_s"] > samples[-1]["timestamp_s"]:
            samples = (samples + [s])[-10:]
        if (
            target is not None
            and contact_evidence(samples, target, c)
            and not common.feedback_monitor(arm).pending("bag_incremental_force")
            and not common.feedback_monitor(arm).pending("bag_incremental_joint_drift")
        ):
            if s["opening_mm"] > earliest:
                raise RuntimeError("接触过早，可能碰到袋身，未提起")
            jaw_sdk.command(arm.robot, round(target * 1000), c["hold_effort_mNm"], 1, 0)
            arm.touched_grip = True
            held = []
            deadline = time.monotonic() + c["hold_seconds"]
            while time.monotonic() < deadline:
                arm.state()
                h = arm.grip()
                common.check_feedback(
                    arm,
                    "bag_incremental_hold_force",
                    abs(h["effort_nm"]) > c["force_limit_nm"],
                    "提手保持力矩超限",
                    h,
                )
                if not held or h["timestamp_s"] > held[-1]["timestamp_s"]:
                    held = (held + [h])[-10:]
                arm.wait(0.05)
            if not contact_evidence(held, target, c):
                raise RuntimeError("提手接触保持不稳定")
            width = float(np.median([h["opening_mm"] for h in held]))
            write_json(
                arm.run / "contact.json",
                {
                    "status": "contact_only",
                    "samples": held,
                    "independent_left_right_force_sensors": False,
                    "both_handles_verified": False,
                    "lift_verified": False,
                    "opening_feedback_mm": width,
                },
            )
            return width
        if target is None or (s["opening_mm"] <= target + 0.2 and now - last_send >= 0.1):
            if target is not None and target <= floor + 0.001:
                raise RuntimeError("闭爪到机械限位保留区，未确认提手接触")
            target = max(floor, s["opening_mm"] - 0.5)
            samples = []
            jaw_sdk.command(arm.robot, round(target * 1000), c["close_effort_mNm"], 1, 0)
            arm.touched_grip = True
            last_send = now
        elif now - last_send > 1.5:
            raise RuntimeError("闭爪停滞且没有可靠提手接触")
        arm.wait(0.05)
    raise RuntimeError("提手闭爪超时，未提起")


def open_before_approach(arm, c):
    """Start opening alongside the approach, without an opening-position gate."""
    arm.cancel_check()
    feedback = arm.grip()
    if not feedback["enabled"]:
        raise RuntimeError("张爪前夹爪失能")
    target = c["open_feedback_mm"]
    arm.require_open = False
    jaw_sdk.command(arm.robot, round(target * 1000), 150, 1, 0)
    arm.touched_grip = True
    write_json(
        arm.run / "gripper_open_command.json",
        {
            "status": "commanded",
            "target_feedback_mm": target,
            "effort_mNm": 150,
            "wait_for_opening_feedback": False,
            "opening_position_verified": False,
        },
    )
    arm.event("opening", "张爪并开始接近", target_feedback_mm=target, wait_for_opening_feedback=False)


def transfer_hold_settings(c):
    """The transport hold is independent of the original close/lift effort."""
    settings = c["bag_transfer"]
    effort = settings.get("hold_effort_mNm", c["hold_effort_mNm"])
    preload = settings.get("hold_preload_feedback_mm", 0.75)
    if type(effort) is not int or not c["hold_effort_mNm"] <= effort <= 300:
        raise ValueError("袋子转运保持命令必须为原保持力矩至300mNm的整数")
    if (
        isinstance(preload, bool)
        or not isinstance(preload, (int, float))
        or not np.isfinite(preload)
        or not 0.0 <= preload <= 1.0
    ):
        raise ValueError("袋子转运闭合预压必须为0–1mm反馈量")
    return effort, float(preload)


def prepare_transfer_hold(arm, width, c):
    """Issue the stronger hold once after lift, before either transfer move.

    GripperCtrl limits motor effort while controlling position. A bounded
    inward preload lets the new effort act on the compressed paper handle;
    raising the effort ceiling alone need not increase the actual pinch.
    The position command stays at or above the SDK's zero close target.
    """
    effort, preload = transfer_hold_settings(c)
    arm.cancel_check()
    arm.state(holding=width)
    feedback = arm.grip()
    if (
        not feedback["enabled"]
        or feedback.get("status_code", 0) & 0x3F
        or not np.isfinite([width, feedback["opening_mm"], feedback["effort_nm"]]).all()
    ):
        raise RuntimeError("提升后夹爪保持反馈无效，未发送加强保持命令")
    reference = min(float(width), float(feedback["opening_mm"]))
    if c.get("close_mode") == "direct":
        reference = min(reference, c.get("grasp_target_feedback_mm", c["closed_feedback_mm"]))
    target = max(0.0, reference - preload)
    arm.cancel_check()
    jaw_sdk.command(arm.robot, round(target * 1000), effort, 1, 0)
    arm.touched_grip = True
    report = {
        "status": "commanded",
        "phase": "after_lift_before_image_1",
        "effort_mNm": effort,
        "previous_close_effort_mNm": c["close_effort_mNm"],
        "target_feedback_mm": target,
        "preload_feedback_mm": preload,
        "initial_gripper": feedback,
        "keep_until": "image_2_release",
        "extra_stability_wait_s": 0.0,
    }
    write_json(arm.run / "transfer_hold.json", report)
    arm.event(
        "transfer_holding",
        f"抬升后加强夹持至 {effort} mNm，保持至路径2释放",
        effort_mNm=effort,
        target_feedback_mm=target,
    )
    return report


def validate_motion(self, needs_open, holding):
    g = None
    if needs_open:
        g = self.grip()
        lower = self.config["open_motion_min_feedback_mm"]
        if not g["enabled"] or g.get("status_code", 0) & 0x3F or not np.isfinite(g["opening_mm"]):
            raise RuntimeError("夹爪运动期间反馈无效、失能或驱动故障")
        if common.feedback_trip(self, "bag_motion_opening", not lower <= g["opening_mm"] <= 86, g):
            write_json(
                self.run / "gripper_open_motion_failure.json",
                {"feedback": g, "minimum_feedback_mm": lower, "maximum_feedback_mm": 86},
            )
            raise RuntimeError(f"夹爪运动开口反馈 {g['opening_mm']:.1f} mm 不在 {lower:.1f}–86.0 mm 范围")
    else:
        common.feedback_monitor(self).reset("bag_motion_opening")
    if holding is not None:
        if g is None:
            g = self.grip()
        # Encoder zero is -0.6 mm, not physical jaw spacing. Use the
        # same 1 mm feedback arrival tolerance as the existing opener;
        # a -1.1 mm reading is only 0.5 mm from calibrated closure.
        minimum_feedback = self.config["closed_feedback_mm"] - 1.0
        maximum_feedback = min(86.0, float(holding) + 1.0)
        if not g["enabled"] or g.get("status_code", 0) & 0x3F or not np.isfinite(g["opening_mm"]):
            raise RuntimeError("带袋保持期间夹爪失能、驱动故障或反馈无效")
        if common.feedback_trip(
            self, "bag_holding_opening", not minimum_feedback <= g["opening_mm"] <= maximum_feedback, g
        ):
            write_json(
                self.run / "gripper_hold_failure.json",
                {
                    "feedback": g,
                    "minimum_feedback_mm": minimum_feedback,
                    "maximum_feedback_mm": maximum_feedback,
                    "holding_reference_mm": holding,
                    "torque_trip_enabled": False,
                },
            )
            raise RuntimeError(f"带袋保持期间夹爪失能、驱动故障或开口反馈越界：{g['opening_mm']:.3f} mm")
        # Once the paper handle is closed, motor effort is dynamic load
        # feedback rather than a reliable collision signal.  Do not stop a
        # planned carry for effort spikes; the gripper's enabled/fault bits
        # and closed-opening feedback above still prove that it is holding.
    else:
        common.feedback_monitor(self).reset("bag_holding_opening")


def close_handle_fast(arm, q, g, c):
    """Time-driven closure with the bag's original force and opening bounds."""
    target = float(c.get("grasp_target_feedback_mm", c["closed_feedback_mm"]))
    limit = c["closed_feedback_mm"] + max(
        1.0,
        (g.get("visible_strap_width_m", 0.0) + c["opening_margin_m"])
        / c["actual_max_opening_m"]
        * (c["open_feedback_mm"] - c["closed_feedback_mm"]),
    )
    started = time.monotonic()
    initial = None
    samples, overforce = [], []
    required = max(3, c.get("close_force_trip_samples", 3))
    for key in ("bag_fast_hard_force", "bag_fast_joint_drift"):
        common.feedback_monitor(arm).reset(key)
    sustained_limit = c["force_limit_nm"]
    instant_limit = c.get("close_instant_force_limit_nm", sustained_limit)
    last_command = None
    while time.monotonic() - started < c.get("close_timeout_s", 45.0):
        state = arm.state()
        feedback = arm.grip()
        now = time.monotonic()
        effort = abs(feedback["effort_nm"])
        if effort > sustained_limit:
            if not overforce or feedback["timestamp_s"] > overforce[-1]["timestamp_s"]:
                overforce = (overforce + [feedback])[-required:]
        else:
            overforce = []
        sustained = (
            len(overforce) >= required and overforce[-1]["timestamp_s"] - overforce[0]["timestamp_s"] >= 0.04
        )
        hard_force = common.feedback_trip(arm, "bag_fast_hard_force", effort > instant_limit, feedback)
        if not feedback["enabled"] or feedback.get("status_code", 0) & 0x3F or hard_force or sustained:
            reason = (
                f"袋子快速闭合力矩 {feedback['effort_nm']:.3f} N·m 触发保护"
                if feedback["enabled"]
                else "袋子快速闭合期间夹爪失能"
            )
            report = {
                "error": reason,
                "last_feedback": feedback,
                "lift_started": False,
                "sustained_force_limit_nm": sustained_limit,
                "instant_force_limit_nm": instant_limit,
                "required_consecutive_samples": required,
                "recent_overforce_samples": overforce,
            }
            arm.gripper_failure = report
            write_json(arm.run / "gripper_close_failure.json", report)
            raise RuntimeError(reason)
        common.check_feedback(
            arm,
            "bag_fast_joint_drift",
            np.max(abs(np.asarray(state["joints_mdeg"]) / 1000 - q)) > 0.4,
            "快速闭合时机械臂移动，未开始提升",
            state,
        )
        if (
            overforce
            or common.feedback_monitor(arm).pending("bag_fast_hard_force")
            or common.feedback_monitor(arm).pending("bag_fast_joint_drift")
        ):
            arm.wait(0.02)
            continue
        if initial is None:
            initial = float(feedback["opening_mm"])
        command = max(target, initial - 0.5 - 40.0 * (now - started))
        command_mdeg = round(command * 1000)
        if last_command != command_mdeg:
            jaw_sdk.command(arm.robot, command_mdeg, c["close_effort_mNm"], 1, 0)
            arm.touched_grip = True
            last_command = command_mdeg
        final = command_mdeg == round(target * 1000)
        if final and (not samples or feedback["timestamp_s"] > samples[-1]["timestamp_s"]):
            samples = (samples + [feedback])[-10:]
        with (arm.run / "gripper_direct_close.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    {
                        "close_motion": "fast",
                        "command_target_feedback_mm": command,
                        "target_feedback_mm": target,
                        "command_effort_mNm": c["close_effort_mNm"],
                        "elapsed_s": now - started,
                        **feedback,
                    }
                )
                + "\n"
            )
        if (
            final
            and len(samples) == 10
            and not overforce
            and not common.feedback_monitor(arm).pending("bag_fast_hard_force")
            and not common.feedback_monitor(arm).pending("bag_fast_joint_drift")
            and samples[-1]["timestamp_s"] - samples[0]["timestamp_s"] >= 0.18 - 1e-6
            and np.ptp([row["opening_mm"] for row in samples]) <= 0.2
        ):
            width = float(np.median([row["opening_mm"] for row in samples]))
            if width <= limit:
                write_json(
                    arm.run / "contact.json",
                    {
                        "status": "direct_close_settled",
                        "close_motion": "fast",
                        "elapsed_s": now - started,
                        "opening_feedback_mm": width,
                        "target_feedback_mm": target,
                        "command_effort_mNm": c["close_effort_mNm"],
                        "target_rate_feedback_mm_s": 40.0,
                        "samples": samples,
                        "grasp_verified": False,
                        "torque_window_required": False,
                        "requires_lift_verification": c.get("visual_lift_verification", False),
                    },
                )
                arm.event("direct_close_settled", "袋子快速闭合完成，允许开始提升", elapsed_s=now - started)
                return width
        arm.wait(0.02)
    raise RuntimeError("袋子快速闭合未进入夹持范围或反馈未稳定，未开始提升")


def tighten(arm, q, c):
    """One 150 mNm command; confirm feedback threshold trips three times."""
    initial = arm.grip()
    target = c["grasp_target_feedback_mm"]
    initial = common.confirm_feedback(
        arm,
        "regrip_start_range",
        arm.grip,
        lambda s: not target + 1 < s["opening_mm"] < 40,
        "当前位置不是可续夹的部分闭合状态，未发送命令",
        initial=initial,
    )
    started = time.monotonic()
    samples = []
    sent = False
    for key in ("regrip_force", "regrip_joint_drift", "regrip_opening"):
        common.feedback_monitor(arm).reset(key)
    with (arm.run / "regrip_samples.jsonl").open("a") as log:
        while time.monotonic() - started < 8:
            state = arm.state()
            feedback = arm.grip()
            if not feedback["enabled"] or feedback.get("status_code", 0) & 0x3F:
                raise RuntimeError("续夹驱动失能或异常，未允许抬升")
            force_clear = common.check_feedback(
                arm,
                "regrip_force",
                abs(feedback["effort_nm"]) > min(0.22, c["force_limit_nm"]),
                "续夹力矩超过 0.22 N·m，停止收紧",
                feedback,
            )
            joint_clear = common.check_feedback(
                arm,
                "regrip_joint_drift",
                np.max(abs(np.asarray(state["joints_mdeg"]) / 1000 - q)) > 0.4,
                "续夹时关节偏移超过 0.4°，停止收紧",
                state,
            )
            opening_clear = common.check_feedback(
                arm,
                "regrip_opening",
                feedback["opening_mm"] > initial["opening_mm"] + 0.8,
                "续夹时开度反向增大，未允许抬升",
                feedback,
            )
            log.write(
                json.dumps({"joint_deg": (np.asarray(state["joints_mdeg"]) / 1000).tolist(), **feedback})
                + "\n"
            )
            log.flush()
            if not (force_clear and joint_clear and opening_clear):
                arm.wait(0.05)
                continue
            if not sent:
                arm.cancel_check()
                jaw_sdk.command(arm.robot, round(target * 1000), 150, 1, 0)
                arm.touched_grip = True
                sent = True
                arm.event("regripping", "原位限力收紧至 0.7 mm 反馈目标，命令 150 mNm")
            elif not samples or feedback["timestamp_s"] > samples[-1]["timestamp_s"]:
                samples = (samples + [feedback])[-10:]
            if (
                len(samples) == 10
                and time.monotonic() - started >= 1
                and force_clear
                and joint_clear
                and opening_clear
            ):
                openings = np.array([s["opening_mm"] for s in samples])
                effort = np.array([abs(s["effort_nm"]) for s in samples])
                width = float(np.median(openings))
                if (
                    samples[-1]["timestamp_s"] - samples[0]["timestamp_s"] >= 0.4
                    and np.ptp(openings) <= 0.2
                    and initial["opening_mm"] - width >= 0.5
                    and c["contact_min_nm"] <= np.median(effort) <= c["contact_max_nm"]
                ):
                    result = {
                        "status": "regrip_settled",
                        "initial_feedback_mm": initial["opening_mm"],
                        "final_feedback_mm": width,
                        "command_effort_mNm": 150,
                        "median_abs_effort_nm": float(np.median(effort)),
                        "grasp_verified": False,
                        "lift_started": False,
                        "samples": samples,
                    }
                    write_json(arm.run / "regrip_result.json", result)
                    return result
            arm.wait(0.05)
    raise RuntimeError("限力续夹未获得进一步收拢和稳定接触证据，未允许抬升")


class BagApproachOpening:
    """Poll/reissue opening in the joint control thread without an arrival gate."""

    def __init__(self, arm, config, begin=open_before_approach):
        self.arm, self.config = arm, config
        self.target = float(config["open_feedback_mm"])
        self.started = time.monotonic()
        self.started_at = time.time()
        self.last_send = self.started
        self.next_poll = 0.0
        self.samples = []
        self.completed_at = None
        self.closed = False
        self.transmissions = 1
        begin(arm, config)

    def poll(self):
        if self.closed or self.completed_at is not None or time.monotonic() < self.next_poll:
            return
        self.arm.cancel_check()
        feedback = self.arm.grip()
        if not feedback["enabled"] or feedback.get("status_code", 0) & 0x3F:
            raise RuntimeError("途中张爪时夹爪失能或驱动故障")
        if not self.samples or feedback["timestamp_s"] > self.samples[-1]["timestamp_s"]:
            self.samples = (self.samples + [feedback])[-5:]
        if opening_settled(self.samples, self.target):
            self.completed_at = time.time()
        elif time.monotonic() - self.last_send >= 0.2 and feedback["opening_mm"] < self.target:
            self.arm.cancel_check()
            jaw_sdk.command(self.arm.robot, round(self.target * 1000), 150, 1, 0)
            self.arm.touched_grip = True
            self.transmissions += 1
            self.last_send = time.monotonic()
        self.next_poll = time.monotonic() + 0.05
        with (self.arm.run / "gripper_open.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    {
                        "time": time.time(),
                        "target_feedback_mm": self.target,
                        "transmissions": self.transmissions,
                        "effort_mNm": 150,
                        "wait_for_opening_feedback": False,
                        **feedback,
                    }
                )
                + "\n"
            )

    def close(self):
        if self.closed:
            return
        self.closed = True
        write_json(
            self.arm.run / "parallel_opening.json",
            {
                "status": "opened_during_approach"
                if self.completed_at is not None
                else "opening_wait_disabled",
                "started_at": self.started_at,
                "completed_at": self.completed_at,
                "finished_at": time.time(),
                "elapsed_s": time.monotonic() - self.started,
                "wait_before_grasp_s": 0.0,
                "wait_for_opening_feedback": False,
                "effort_mNm": 150,
                "transmissions": self.transmissions,
                "control_policy": "cooperative_single_can_writer",
            },
        )
