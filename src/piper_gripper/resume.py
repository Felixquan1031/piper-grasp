"""Read-only checks for previous task evidence and stationary payloads."""

import time
import numpy as np
from . import confirmation as common
from . import contact as bottle
from .limits import require


def motion_gripper_feedback(arm):
    """Healthy, read-only snapshot for resume/preflight validators."""
    state = arm.state()
    grip = arm.grip()
    q = np.asarray(state["joints_mdeg"], float) / 1000
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("关节反馈必须是六个有限数值")
    if (
        not grip.get("enabled")
        or grip.get("status_code", 0) & 0x3F
        or not np.isfinite([grip["opening_mm"], grip["effort_nm"]]).all()
    ):
        raise RuntimeError("夹爪反馈无效、失能或驱动故障")
    row = {**state, "state": state, "joint_deg": q.tolist(), "gripper": grip}
    stamps = list(state.get("timestamps", [])[:1])
    if "timestamp_s" in grip:
        if not 0 <= time.time() - grip["timestamp_s"] < 0.3:
            raise RuntimeError("夹爪反馈过期")
        stamps.append(grip["timestamp_s"])
    if stamps:
        row["timestamp_s"] = min(stamps)
    return row


def unloaded(q, grip, anchor=None):
    require(
        grip["enabled"]
        and abs(grip["effort_nm"]) <= 0.22
        and -0.6 <= grip["opening_mm"] <= 86
        and (anchor is None or max(abs(q - anchor)) < 0.30),
        "空爪、负载或停位不符合要求",
    )


def verify_empty_stop(source, q, grip, *, minimum_mm=84.0):
    q = np.asarray(q, float)
    if q.shape != (6,) or not np.isfinite(q).all() or np.max(abs(q - source["anchor_deg"])) > 0.4:
        raise RuntimeError("机械臂已离开原停位，不自动续接近")
    if (
        not grip.get("enabled")
        or not np.isfinite([grip["opening_mm"], grip["effort_nm"]]).all()
        or not minimum_mm <= grip["opening_mm"] <= 86
        or abs(grip["opening_mm"] - source["opening_mm"]) > 1
        or abs(grip["effort_nm"]) > 0.22
    ):
        raise RuntimeError("当前夹爪不是原停位的张开空载状态")


def verify_force_stop(source, q, grip):
    q = np.asarray(q, float)
    anchor = source["joint_deg"]
    change = float(np.max(abs(q - anchor)))
    opening = float(grip["opening_mm"])
    effort = abs(float(grip["effort_nm"]))
    lower = source["diameter_feedback_estimate_mm"] - bottle.MAX_DIAMETER_COMPRESSION_FEEDBACK_MM - 0.2
    upper = source["first_contact_opening_feedback_mm"] + 0.5
    if change > 0.5:
        raise RuntimeError("当前关节已离开本次力矩中止的抓取位 0.5° 以上")
    if (
        not grip["enabled"]
        or not np.isfinite([opening, effort]).all()
        or not lower <= opening <= upper
        or effort > bottle.CONTINUOUS_CONTACT_HARD_LIMIT_NM
    ):
        raise RuntimeError("当前夹爪反馈不再位于来源已验证的瓶身夹持范围")
    return {
        "joint_max_change_deg": change,
        "opening_feedback_mm": opening,
        "effort_nm": float(grip["effort_nm"]),
        "allowed_opening_mm": [lower, upper],
    }


def verify_failed_close_reset_state(q, grip, source):
    expected = np.asarray(source["motion"]["actual_deg"], float)
    if np.max(abs(np.asarray(q) - expected)) > 0.4:
        raise RuntimeError("当前位置不是指定失败夹取停位；未自动回零")
    previous = float(source["failure"]["last_feedback"]["opening_mm"])
    if (
        not grip.get("enabled")
        or not np.isfinite([grip["opening_mm"], grip["effort_nm"]]).all()
        or abs(grip["effort_nm"]) > 0.22
        or abs(grip["opening_mm"] - previous) > 1.0
    ):
        raise RuntimeError("失败夹取位的开口/负载已改变，不能按空爪复位")


def held_width(source, grip):
    width = float(grip["opening_mm"])
    force = abs(float(grip["effort_nm"]))
    expected = float(source["result"]["gripper"]["opening_mm"])
    minimum = 0.0 if source.get("restore_torque_hold") else 0.05
    opening_tolerance = 2.0 if source.get("restore_torque_hold") else 0.8
    if (
        not grip["enabled"]
        or not np.isfinite([width, force, expected]).all()
        or not 5 < width < 84
        or abs(width - expected) > opening_tolerance
        or not minimum <= force <= bottle.CONTINUOUS_CONTACT_FORCE_LIMIT_NM
    ):
        raise RuntimeError("当前夹持反馈与成功抬升记录不符；保持原位，不自动续抓")
    return width


def corridor_width(source, grip):
    opening = float(grip.get("opening_mm", float("nan")))
    effort = abs(float(grip.get("effort_nm", float("nan"))))
    minimum = 0.0 if source.get("force_stop") else 0.30
    maximum = (
        bottle.CONTINUOUS_CONTACT_FORCE_LIMIT_NM
        if source.get("force_stop")
        else bottle.CONTINUOUS_CONTACT_HARD_LIMIT_NM
    )
    if (
        not grip.get("enabled")
        or not np.isfinite([opening, effort]).all()
        or abs(opening - source["expected_opening_mm"]) > 0.8
        or not minimum <= effort <= maximum
    ):
        raise RuntimeError("当前夹持反馈与误停时的持瓶状态不符")
    return opening


def check_empty_closed_gripper(grip):
    # On 2026-09-12, the visually empty closed fingers returned -0.7..-0.5 mm
    # over 60 fresh samples. Preserve signed feedback, allowing only this small
    # zero offset; do not change the gripper's hardware zero or command it.
    opening = grip["opening_mm"]
    if not grip["enabled"] or not np.isfinite(opening) or not -1.0 <= opening <= 2.0:
        raise RuntimeError("本次观察位准备只接受已经核对为空的闭合夹爪（反馈 -1 到 2 mm）")


def check_unloaded(arm, *, minimum=None, confirm=False):
    if confirm:
        return common.confirm_feedback(
            arm,
            "approach_resume_gripper",
            arm.grip,
            lambda s: not 80 <= s["opening_mm"] <= 86 or abs(s["effort_nm"]) > 0.22,
            "续接近前夹爪不是无负载张开状态，不能继续",
        )
    g = arm.grip()
    require(g["enabled"] and abs(g["effort_nm"]) <= 0.22, "续抓前夹爪失能或已有过大负载")
    if minimum is not None:
        require(g["opening_mm"] >= minimum, "空爪开度或负载发生变化")
    return g


def check_wrist(arm, actual, minimum, message):
    g = arm.grip()
    unloaded(actual, g)
    require(minimum <= g["opening_mm"] <= 86.0, message)


def check_open_stop(actual, grip):
    unloaded(actual, grip)
    require(83.0 <= grip["opening_mm"] <= 86.0, "补拍空爪开度超出复核范围")


def hold_still(grip, width, *, validated):
    if not validated:
        require(
            grip["enabled"] and 0.05 <= abs(grip["effort_nm"]) <= bottle.CONTINUOUS_CONTACT_HARD_LIMIT_NM,
            "转运前夹持反馈变化",
        )
    require(abs(grip["opening_mm"] - width) <= 0.8 + 1e-9, "转运前夹持反馈变化")


def checked_preopen(grip, target):
    require(grip["opening_mm"] <= target, "张爪前位姿或反馈已改变")


def legacy_open(arm, c, ready):
    if getattr(arm, "bottle_hold_command", None) is not None:
        raise RuntimeError("仍有持瓶指令，禁止自动张爪")
    if arm.grip()["opening_mm"] < ready:
        arm.open_empty(c["open_feedback_mm"], effort_mNm=200, initial_effort_limit_nm=0.22)


def require_enabled(grip, message):
    require(grip["enabled"], message)
    return grip
