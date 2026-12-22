"""Feedback policies for explicitly requested bag continuations."""

import time
import numpy as np
from . import confirmation as common
from .journal import write_json
from .bag import contact_evidence


def stable_live_contact(arm, q, c, source_width, timeout_s=5.0, precontact=False):
    rows = []
    over = []
    deadline = time.monotonic() + timeout_s
    direct = c.get("close_mode") == "direct"
    required = c.get("close_force_trip_samples", 1)
    instant = c.get("close_instant_force_limit_nm", c["force_limit_nm"])
    while time.monotonic() < deadline:
        state = arm.state()
        sample = arm.grip()
        actual = np.asarray(state["joints_mdeg"]) / 1000
        if np.max(abs(actual - q)) > 0.3:
            raise RuntimeError("当前已离开来源夹持位，禁止续接")
        lower = source_width - 0.8 if precontact else c["grasp_target_feedback_mm"] + 0.25
        if (
            not sample["enabled"]
            or sample.get("status_code", 0) & 0x3F
            or not lower <= sample["opening_mm"] <= source_width + 0.8
        ):
            action = "继续闭爪" if precontact else "抬升"
            raise RuntimeError(f"当前夹爪不再满足来源状态，禁止{action}")
        effort = abs(sample["effort_nm"])
        if effort > instant:
            raise RuntimeError("当前夹爪力矩触发瞬时硬上限，禁止抬升")
        if effort > c["force_limit_nm"]:
            if not over or sample["timestamp_s"] > over[-1]["timestamp_s"]:
                over = (over + [sample])[-required:]
        else:
            over = []
        if len(over) >= required and (
            required == 1 or over[-1]["timestamp_s"] - over[0]["timestamp_s"] >= 0.04
        ):
            raise RuntimeError("当前夹爪力矩持续超限，禁止抬升")
        if not rows or sample["timestamp_s"] > rows[-1]["timestamp_s"]:
            rows = (rows + [sample])[-10:]
        stable = (
            len(rows) == 10
            and rows[-1]["timestamp_s"] - rows[0]["timestamp_s"] >= 0.4
            and np.ptp([row["opening_mm"] for row in rows]) <= 0.2
        )
        if stable and direct and not over:
            return float(np.median([row["opening_mm"] for row in rows])), rows
        if stable and not direct and contact_evidence(rows, c["grasp_target_feedback_mm"], c):
            return float(np.median([row["opening_mm"] for row in rows])), rows
        arm.wait(0.05)
    raise RuntimeError("当前夹持未形成稳定接触窗口，禁止抬升")


def stable_grip(arm, q, width, c):
    rows = []
    over = []
    deadline = time.monotonic() + 5
    direct = c.get("close_mode") == "direct"
    required = c.get("close_force_trip_samples", 1)
    instant = c.get("close_instant_force_limit_nm", c["force_limit_nm"])
    lower = c["closed_feedback_mm"] - 1.0 if direct else c["grasp_target_feedback_mm"] + 0.25
    while time.monotonic() < deadline:
        state = arm.state()
        grip = arm.grip()
        actual = np.asarray(state["joints_mdeg"]) / 1000
        if np.max(abs(actual - q)) > 0.3:
            raise RuntimeError("当前已离开抬升终点")
        if (
            not grip["enabled"]
            or grip.get("status_code", 0) & 0x3F
            or not lower <= grip["opening_mm"] <= width + 0.8
        ):
            raise RuntimeError("抬升终点夹持反馈异常")
        effort = abs(grip["effort_nm"])
        if effort > instant:
            raise RuntimeError("抬升终点夹持力矩触发瞬时硬上限")
        if effort > c["force_limit_nm"]:
            if not over or grip["timestamp_s"] > over[-1]["timestamp_s"]:
                over = (over + [grip])[-required:]
        else:
            over = []
        if len(over) >= required and (
            required == 1 or over[-1]["timestamp_s"] - over[0]["timestamp_s"] >= 0.04
        ):
            raise RuntimeError("抬升终点夹持力矩持续超限")
        if not rows or grip["timestamp_s"] > rows[-1]["timestamp_s"]:
            rows = (rows + [grip])[-10:]
        stable = (
            len(rows) == 10
            and rows[-1]["timestamp_s"] - rows[0]["timestamp_s"] >= 0.4
            and np.ptp([row["opening_mm"] for row in rows]) <= 0.2
        )
        if stable and direct and not over:
            return float(np.median([x["opening_mm"] for x in rows])), rows
        if stable and not direct and contact_evidence(rows, c["grasp_target_feedback_mm"], c):
            return float(np.median([x["opening_mm"] for x in rows])), rows
        arm.wait(0.05)
    raise RuntimeError("抬升终点夹持未形成稳定窗口")


def stable_held_gripper(arm, expected, reference, c, timeout_s=5.0):
    rows = []
    over = []
    deadline = time.monotonic() + timeout_s
    required = c.get("close_force_trip_samples", 1)
    hard = c.get("close_instant_force_limit_nm", c["force_limit_nm"])
    lower = c["closed_feedback_mm"] - 1.0
    upper = float(reference) + 0.8
    while time.monotonic() < deadline:
        state = arm.state()
        sample = arm.grip()
        actual = np.asarray(state["joints_mdeg"], float) / 1000
        if np.max(abs(actual - expected)) > 0.3:
            raise RuntimeError("当前已离开来源抬升位置")
        if (
            not sample["enabled"]
            or sample.get("status_code", 0) & 0x3F
            or not lower <= sample["opening_mm"] <= upper
        ):
            raise RuntimeError("当前夹爪不再满足来源闭合保持状态")
        effort = abs(sample["effort_nm"])
        if effort > hard:
            raise RuntimeError("当前夹爪力矩触发瞬时硬上限")
        if effort > c["force_limit_nm"]:
            if not over or sample["timestamp_s"] > over[-1]["timestamp_s"]:
                over = (over + [sample])[-required:]
        else:
            over = []
        if len(over) >= required and (
            required == 1 or over[-1]["timestamp_s"] - over[0]["timestamp_s"] >= 0.04
        ):
            raise RuntimeError("当前夹爪力矩持续超限")
        if not rows or sample["timestamp_s"] > rows[-1]["timestamp_s"]:
            rows = (rows + [sample])[-10:]
        if (
            len(rows) == 10
            and rows[-1]["timestamp_s"] - rows[0]["timestamp_s"] >= 0.4
            and np.ptp([row["opening_mm"] for row in rows]) <= 0.2
            and not over
        ):
            return float(np.median([row["opening_mm"] for row in rows])), rows
        arm.wait(0.05)
    raise RuntimeError("当前闭爪保持反馈未形成稳定窗口")


def stable_hold(arm, c, maximum_opening, joint_stable):
    rows = []
    joints = []
    stamps = []
    deadline = time.monotonic() + 3.0
    lower = c["closed_feedback_mm"] - 1.0
    upper = float(maximum_opening) + 1.0
    while time.monotonic() < deadline:
        state = arm.state()
        grip = arm.grip()
        stamp = grip["timestamp_s"]
        if not grip["enabled"] or grip.get("status_code", 0) & 0x3F:
            raise RuntimeError("当前夹爪未保持闭合或驱动状态异常")
        clear = common.check_feedback(
            arm,
            "resume_carry_grip",
            not lower <= grip["opening_mm"] <= upper,
            "当前夹爪未保持闭合或驱动状态异常",
            grip,
        )
        if not stamps or stamp > stamps[-1]:
            rows = (rows + [grip])[-10:]
            joints = (joints + [state["joints_mdeg"]])[-10:]
            stamps = (stamps + [stamp])[-10:]
        if (
            len(rows) == 10
            and stamps[-1] - stamps[0] >= 0.4
            and clear
            and joint_stable(joints)
            and np.ptp([row["opening_mm"] for row in rows]) <= 0.2
        ):
            return (
                np.median(np.asarray(joints, float), axis=0) / 1000,
                float(np.median([row["opening_mm"] for row in rows])),
                rows,
            )
        arm.wait(0.05)
    raise RuntimeError("当前关节或夹爪未形成稳定保持窗口")


def require_resume_grip_sample(grip, upper, hard_limit=0.35, owner=None):
    """Pure validation offline; runtime thresholds use distinct-feedback confirmation."""
    if (
        not grip["enabled"]
        or grip.get("status_code", 0) & 0x3F
        or not np.isfinite([grip["opening_mm"], grip["effort_nm"]]).all()
    ):
        raise RuntimeError("续接夹持反馈失能、松开或力矩硬上限触发，停止运动")
    bad = not 1.0 <= grip["opening_mm"] <= upper + 0.8 or abs(grip["effort_nm"]) > hard_limit
    message = "续接夹持反馈失能、松开或力矩硬上限触发，停止运动"
    if owner is not None:
        return common.check_feedback(owner, "resume_place_grip", bad, message, grip)
    if bad:
        raise RuntimeError(message)
    return True


def require_grip(grip, upper, owner=None):
    if (
        not grip["enabled"]
        or grip.get("status_code", 0) & 0x3F
        or not np.isfinite([grip["opening_mm"], grip["effort_nm"]]).all()
    ):
        raise RuntimeError("试提夹持反馈失能、松开或力矩异常，停止运动")
    bad = not 1.0 <= grip["opening_mm"] <= upper + 0.8 or not 0.045 <= abs(grip["effort_nm"]) <= 0.22
    message = "试提夹持反馈失能、松开或力矩异常，停止运动"
    if owner is not None:
        return common.check_feedback(owner, "trial_grip", bad, message, grip)
    if bad:
        raise RuntimeError(message)
    return True


def grip_window_stable(samples, c):
    if len(samples) < 10:
        return False
    rows = samples[-10:]
    # Compare encoder micrometres, avoiding 0.200000000000002 > 0.2.
    widths = np.rint(np.array([s["opening_mm"] for s in rows]) * 1000)
    stamps = np.array([s["timestamp_s"] for s in rows])
    return bool(
        np.ptp(widths) <= 200
        and np.all(np.diff(stamps) > 0)
        and stamps[-1] - stamps[0] >= 0.4
        and c["contact_min_nm"] <= np.median([abs(s["effort_nm"]) for s in rows]) <= c["contact_max_nm"]
    )


def gbag3_finish_release(arm, c):
    grip = arm.grip()
    if not grip["enabled"] or not 1.0 <= grip["opening_mm"] <= c["open_feedback_mm"] + 1.0:
        raise RuntimeError("夹爪当前反馈不允许续接张爪")
    return grip


def gbag3_resume_release_after_torque(arm, c):
    grip = arm.grip()
    if (
        not grip["enabled"]
        or grip.get("status_code", 0) & 0x3F
        or not c["closed_feedback_mm"] - 1.0 <= grip["opening_mm"] <= c["open_feedback_mm"] + 1.0
    ):
        raise RuntimeError("夹爪当前反馈不允许续接张爪")
    return grip


def check_carry(self, holding):
    if holding is not None:
        grip = self.grip()
        history = getattr(self, "_resume_grip_history", [])
        if not history or grip["timestamp_s"] > history[-1]["timestamp_s"]:
            history = (history + [grip])[-30:]
        self._resume_grip_history = history
        if common.feedback_trip(
            self, "resume_carry_opening", not 1.0 <= grip["opening_mm"] <= holding + 0.8, grip
        ):
            write_json(
                self.run / "gripper_resume_failure.json",
                {
                    "holding_reference_mm": holding,
                    "maximum_feedback_mm": holding + 0.8,
                    "feedback": grip,
                    "recent_samples": history,
                    "opening_fault": True,
                },
            )
            raise RuntimeError("续接转运时夹爪松开，停止运动")


def stable_boundary(arm, expected, maximum_opening, c, joint_stable):
    rows = []
    joints = []
    stamps = []
    deadline = time.monotonic() + 3.0
    lower = c["closed_feedback_mm"] - 1.0
    upper = float(maximum_opening) + 1.0
    while time.monotonic() < deadline:
        state = arm.state()
        grip = arm.grip()
        stamp = grip["timestamp_s"]
        if (
            not grip["enabled"]
            or grip.get("status_code", 0) & 0x3F
            or not lower <= grip["opening_mm"] <= upper
        ):
            raise RuntimeError("当前夹爪未保持闭合或驱动状态异常")
        q = np.asarray(state["joints_mdeg"], float) / 1000
        if np.max(abs(q - expected)) > 0.3:
            raise RuntimeError("当前六轴已离开来源任务的转运误停位置")
        if not stamps or stamp > stamps[-1]:
            rows = (rows + [grip])[-10:]
            joints = (joints + [state["joints_mdeg"]])[-10:]
            stamps = (stamps + [stamp])[-10:]
        if (
            len(rows) == 10
            and stamps[-1] - stamps[0] >= 0.4
            and joint_stable(joints)
            and np.ptp([row["opening_mm"] for row in rows]) <= 0.2
        ):
            current = np.median(np.asarray(joints, float), axis=0) / 1000
            return current, float(np.median([row["opening_mm"] for row in rows])), rows
        arm.wait(0.05)
    raise RuntimeError("当前关节或夹爪未形成稳定保持窗口")
