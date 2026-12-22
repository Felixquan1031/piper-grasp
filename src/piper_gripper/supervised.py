"""Compatibility with the separate supervised field experiment."""

import time
import numpy as np
from . import sdk
from . import contact as bp
from .limits import require


def monitored_width(self, q, holding):
    grip = self.grip()
    width, torque = grip["opening_mm"], abs(grip["effort_nm"])
    require(
        np.isfinite([width, torque]).all()
        and -5 <= width <= 86
        and torque <= bp.CONTINUOUS_CONTACT_HARD_LIMIT_NM,
        "夹爪力矩或位置超限",
    )
    if self.phase not in ("initial", "open"):
        require(grip["enabled"], "夹爪未使能")
    if holding is not None:
        require(abs(width - holding) <= self.holding_opening_tolerance_mm, "运动中夹爪反馈异常")
    if self.phase in ("pregrasp", "grasp"):
        require(84 <= width <= 86 and torque < 0.5, "空爪开度异常或提前接触")
    if self.phase in ("close", "lift", "return", "hold"):
        require(width >= self.minimum_width, "闭合量已超过双指接触范围")
    if self.load is not None:
        self.load.check(q, self.phase)
        require(
            torque >= 0.10 and abs(width - self.load.width) <= self.holding_opening_tolerance_mm,
            "持瓶时力矩或开口异常",
        )
    c = self.world.c
    opening = c["actual_max_opening_m"]
    if self.phase in ("initial", "open", "close", "pregrasp", "grasp"):
        frac = (width - c["closed_feedback_mm"]) / (c["open_feedback_mm"] - c["closed_feedback_mm"])
        opening *= np.clip(frac, 0.0, 1.0)
    return opening


def check_gripper(arm, c, home):
    g = arm.grip()
    require(-5 <= g["opening_mm"] <= 2 and abs(g["effort_nm"]) < 0.1, "夹爪不是已确认的空爪")
    conf = home.gripper_home_config(close=False)
    require(
        conf["target_feedback_mm"] == c["open_feedback_mm"] == 85.4
        and conf["actual_max_opening_m"] == c["actual_max_opening_m"] == 0.070
        and conf["effort_mNm"] == 200
        and not conf["encoder_zero_changed"],
        "张爪参数与已检查的扫掠不符",
    )
    # Query only. Never change gripper range or zero.
    deadline = time.monotonic() + 0.5
    sdk.request_range(arm.robot)
    while True:
        arm.cancel_check()
        params = sdk.range_reply(arm.robot)
        if 0 <= time.time() - params.time_stamp < 0.5:
            require(params.arm_gripper_teaching_param_feedback.max_range_config == 100, "夹爪反馈量程改变")
            return conf
        require(time.monotonic() < deadline, "读取夹爪量程超时")
        arm.wait(0.01)


def open_empty(arm, conf, home):
    # Only the existing jaw startup helper shares the current connection.
    # Never call home(), connect a second controller, or enable the six joints.
    jaw = home.HomingController(arm.camera_source, arm.stopped, arm.run, auto_enable=True)
    jaw.robot = arm.robot
    jaw.cancel_check = arm.cancel_check
    try:
        jaw._start_gripper_home(conf)
        while not jaw.gripper_ready:
            arm.state()
            arm.wait(0.05)
            jaw.update_gripper()
    finally:
        arm.touched_grip = jaw.touched_grip or arm.touched_grip
        jaw.robot = None
    arm.state(open_required=True)
    grip = arm.grip()
    require(
        grip["enabled"] and 84 <= grip["opening_mm"] <= 86 and abs(grip["effort_nm"]) < 0.5, "没有确认已张爪"
    )
    arm.approach_opening = grip["opening_mm"]


def verify_load(arm, width):
    samples = []
    start = time.monotonic()
    while time.monotonic() - start < 2.5:
        arm.state(holding=width)
        g = arm.grip()
        if not samples or g["timestamp_s"] > samples[-1]["timestamp_s"]:
            samples.append(g)
        if len(samples) >= 8 and samples[-1]["timestamp_s"] - samples[-8]["timestamp_s"] >= 0.3:
            recent = samples[-8:]
            torques = np.abs([s["effort_nm"] for s in recent])
            w = np.array([s["opening_mm"] for s in recent])
            if np.ptp(w) <= 0.4 and np.min(torques) >= 0.15 and 0.30 <= np.median(torques) <= 0.65:
                return dict(
                    samples=recent, median_torque=float(np.median(torques)), width_mm=float(np.median(w))
                )
        arm.wait(0.055)
    raise RuntimeError("没有建立稳定的夹持力矩和开度窗口，停止后续动作")


def verify_start(arm, q, before):
    jaw = arm.grip()
    require(
        jaw["enabled"]
        and 84 <= jaw["opening_mm"] <= 86
        and abs(jaw["effort_nm"]) < 0.20
        and max(abs(q - before["joint_deg"])) < 0.2,
        "预抓取位未确认张爪或起点变化",
    )
    arm.approach_opening = jaw["opening_mm"]
