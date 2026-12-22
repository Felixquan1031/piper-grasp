"""Controller-owned opening and feedback sampling."""

import json
import time

import numpy as np

from . import sdk
from .journal import write_json
from . import confirmation as common
from .channel import State, channel
from .confirmation import confirm_feedback, feedback_monitor, feedback_trip
from .contact import fresh_grip_window, CONTINUOUS_CONTACT_HARD_LIMIT_NM
from .home import HomingJaw
from .limits import (
    BOTTLE_HOLDING_OPENING_TOLERANCE_MM,
    StopRequested,
    opening_settled,
    open_ready_mm,
    require,
)


class OpeningCommands:
    def open_empty(
        self,
        target=85.4,
        effort_mNm=200,
        initial_effort_limit_nm=0.22,
        require_arm_stationary=False,
        release=False,
    ):
        """Open and wait for verified feedback on the calling control thread."""
        operation = self.open_empty_steps(
            target, effort_mNm, initial_effort_limit_nm, require_arm_stationary, release
        )
        try:
            while True:
                try:
                    delay = next(operation)
                except StopIteration as done:
                    return done.value
                self.wait(delay)
        finally:
            operation.close()

    def open_empty_steps(
        self,
        target=85.4,
        effort_mNm=200,
        initial_effort_limit_nm=0.22,
        require_arm_stationary=False,
        release=False,
        settle=True,
    ):
        """Open an empty gripper directly to its verified maximum feedback.

        The former implementation stopped at every 10 mm feedback waypoint.
        Opening is a single prismatic motion, so those intermediate settling
        checks added pauses without changing the checked swept volume.  Send
        only the final target, monitor fresh feedback while it moves, and
        require the same final stability by default. The bottle's parallel
        opening accepts one in-range feedback sample instead. Each yield gives
        the caller the polling delay while approach motion advances.
        Callers handling
        deformable material or the bottle opening policy may pass
        ``initial_effort_limit_nm=None`` when
        gripper effort is not a reliable obstruction signal. The legacy
        ``require_arm_stationary`` argument is accepted for caller
        compatibility; arm movement never aborts this opening operation.
        For the bottle approach, the caller joins this operation before the
        final grasp segment.
        Enabled/fault and fresh opening feedback checks remain active.
        """
        if (
            isinstance(effort_mNm, bool)
            or not isinstance(effort_mNm, (int, np.integer))
            or not 50 <= effort_mNm <= 200
        ):
            raise ValueError("张爪力矩参数必须为 50–200 mNm 的整数")
        if initial_effort_limit_nm is not None and not 0.22 <= initial_effort_limit_nm <= 0.65:
            raise ValueError("张爪起始负载上限必须在 0.22–0.65 N·m 范围")
        # Observation opening remains strict; release only needs a settled open gap.
        opening_tolerance_mm = 10.0 if release else 1.0
        sdk.request_range(self.robot)
        self.wait(0.2)
        p = sdk.range_reply(self.robot)
        if not 0 <= time.time() - p.time_stamp < 0.5:
            raise RuntimeError("夹爪量程反馈缺失")
        maximum = p.arm_gripper_teaching_param_feedback.max_range_config
        if maximum not in (70, 100) or target > maximum:
            raise RuntimeError("夹爪反馈量程与配置不符，未改写量程")
        g = self.grip()
        if not g["enabled"]:
            raise RuntimeError("请先在上位机使能夹爪")
        if not np.isfinite([g["opening_mm"], g["effort_nm"], g["timestamp_s"]]).all():
            raise RuntimeError("张爪反馈包含无效数值")
        g = confirm_feedback(
            self,
            "opening_start_range",
            self.grip,
            lambda s: s["opening_mm"] > target + 1,
            "当前开口大于目标；空夹爪准备不自动闭合",
            initial=g,
        )
        starting_opening = g["opening_mm"]
        peak_abs_effort_nm = abs(g["effort_nm"])
        started = time.monotonic()
        deadline = started + 25.0
        last_send = -float("inf")
        samples = []
        sends = 0
        feedback_monitor(self).reset("opening_effort")
        self.event(
            "opening",
            f"夹爪连续张开至最大反馈 {target:.1f} mm，当前 {g['opening_mm']:.1f} mm",
            target_feedback_mm=target,
            arrival_tolerance_mm=opening_tolerance_mm,
        )
        with (self.run / "gripper_open.jsonl").open("a") as log:
            while time.monotonic() < deadline:
                self.state()
                g = self.grip()
                if not g["enabled"]:
                    raise RuntimeError("张爪期间夹爪失能")
                if not np.isfinite([g["opening_mm"], g["effort_nm"], g["timestamp_s"]]).all():
                    raise RuntimeError("张爪反馈包含无效数值")
                peak_abs_effort_nm = max(peak_abs_effort_nm, abs(g["effort_nm"]))
                row = {
                    "time": time.time(),
                    "target_feedback_mm": target,
                    "error_mm": target - g["opening_mm"],
                    "transmissions": sends,
                    "continuous_direct_target": True,
                    "arrival_tolerance_mm": opening_tolerance_mm,
                    **g,
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                if initial_effort_limit_nm is not None:
                    force_limit = initial_effort_limit_nm if g["opening_mm"] < starting_opening + 1 else 0.22
                    if feedback_trip(self, "opening_effort", abs(g["effort_nm"]) > force_limit, g):
                        write_json(self.run / "gripper_open_failure.json", row)
                        raise RuntimeError(f"张爪力矩超过 {force_limit:.2f} N·m，已停止")
                    if feedback_monitor(self).pending("opening_effort"):
                        yield 0.05
                        continue
                if not samples or g["timestamp_s"] > samples[-1]["timestamp_s"]:
                    samples = (samples + [g])[-5:]
                opened = (
                    opening_settled(samples, target, opening_tolerance_mm)
                    if settle
                    else g["opening_mm"] >= target - opening_tolerance_mm
                )
                if opened and not feedback_monitor(self).pending("opening_effort"):
                    break
                if time.monotonic() - last_send >= 0.2 and g["opening_mm"] < target:
                    self.cancel_check()
                    self.before_gripper_open_command()
                    channel(self).report(State.OPENING)
                    sdk.command(self.robot, round(target * 1000), effort_mNm, 1, 0)
                    self.touched_grip = True
                    last_send = time.monotonic()
                    sends += 1
                yield 0.05
            else:
                write_json(self.run / "gripper_open_failure.json", row)
                raise RuntimeError(
                    f"夹爪连续张开未到位：目标反馈 {target:.1f} mm，实际 {g['opening_mm']:.1f} mm，误差 {target - g['opening_mm']:.1f} mm；停止，不增加力矩"
                )
        if not release and settle:
            g = self.require_opening(g)
        actual = float(np.median([x["opening_mm"] for x in samples])) if settle else float(g["opening_mm"])
        write_json(
            self.run / "gripper_open_result.json",
            {
                "target_feedback_mm": target,
                "settled_feedback_mm": actual,
                "opening_feedback_mm": actual,
                "samples": samples,
                "continuous_direct_target": True,
                "elapsed_s": time.monotonic() - started,
                "transmissions": sends,
                "effort_mNm": effort_mNm,
                "arrival_tolerance_mm": opening_tolerance_mm,
                "release": release,
                "stability_required": bool(settle),
                "peak_abs_effort_nm": peak_abs_effort_nm,
                "initial_effort_limit_nm": initial_effort_limit_nm,
                "torque_trip_enabled": initial_effort_limit_nm is not None,
                "arm_stationarity_trip_enabled": False,
            },
        )
        channel(self).report(State.OPEN)
        self.event("open", f"空夹爪已张开，{'稳定反馈' if settle else '到位反馈'} {actual:.1f} mm")
        return actual


def observation_gripper(
    arm,
    run,
    phase,
    *,
    closed_preload_limit_nm=None,
    closed_preload_max_opening_mm=None,
    minimum_opening_mm=-2.0,
):
    """Read only: validate stable feedback before an observation movement.

    Effort is recorded without a load threshold. The legacy closed-preload
    options are accepted for call compatibility and no longer gate readiness.
    """
    if (
        isinstance(minimum_opening_mm, bool)
        or not isinstance(minimum_opening_mm, (int, float))
        or not np.isfinite(minimum_opening_mm)
        or not -2 <= minimum_opening_mm <= -1
    ):
        raise ValueError("观察前夹爪反馈下限必须在 -2 至 -1 mm 内")
    rows = []
    started = time.monotonic()
    common.feedback_monitor(arm).reset("observation_opening_range")
    report = {
        "phase": phase,
        "samples": rows,
        "observed_samples": [],
        "minimum_opening_mm": minimum_opening_mm,
        "maximum_opening_mm": 86.0,
        "peak_abs_effort_nm": 0.0,
        "effort_check_enabled": False,
        "immediate_effort_limit_nm": None,
        "settling_timeout_s": 2.0,
    }
    try:
        while time.monotonic() - started < 2.0:
            arm.cancel_check()
            arm.state()
            g = arm.grip()
            report["last_feedback"] = {
                k: (str(v) if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v)
                for k, v in g.items()
            }
            if not all(np.isfinite(g[k]) for k in ("opening_mm", "effort_nm", "timestamp_s")):
                raise RuntimeError("夹爪反馈包含无效数值")
            if not 0 <= time.time() - g["timestamp_s"] < 0.3:
                raise RuntimeError("夹爪反馈过期")
            if not g["enabled"] or g.get("status_code", 0) & 0x3F:
                raise RuntimeError("夹爪未使能或驱动故障")
            if not common.check_feedback(
                arm,
                "observation_opening_range",
                not minimum_opening_mm <= g["opening_mm"] <= 86,
                f"夹爪反馈开口超出本机范围 {minimum_opening_mm:g}–86 mm",
                g,
            ):
                rows.clear()
                arm.wait(0.05)
                continue
            if rows and g["timestamp_s"] < rows[-1]["timestamp_s"]:
                raise RuntimeError("夹爪反馈时间倒退")
            if not rows or g["timestamp_s"] > rows[-1]["timestamp_s"]:
                rows.append(g.copy())
                rows[:] = rows[-10:]
                report["observed_samples"].append(g.copy())
            report["peak_abs_effort_nm"] = max(report["peak_abs_effort_nm"], abs(g["effort_nm"]))
            if fresh_grip_window(rows):
                efforts = np.abs([s["effort_nm"] for s in rows])
                report.update(
                    opening_mm=float(np.median([s["opening_mm"] for s in rows])),
                    median_abs_effort_nm=float(np.median(efforts)),
                    p90_abs_effort_nm=float(np.percentile(efforts, 90)),
                    status="stable_feedback",
                    elapsed_s=time.monotonic() - started,
                )
                write_json(run / f"view_retry_gripper_{phase}.json", report)
                return report
            arm.wait(0.05)
        raise RuntimeError("夹爪反馈未形成连续新鲜停稳窗口")
    except StopRequested as error:
        report.update(status="stopped_by_request", error=str(error))
        write_json(run / f"view_retry_gripper_{phase}.json", report)
        raise
    except Exception as error:
        report.update(status="stopped", error=str(error))
        write_json(run / f"view_retry_gripper_{phase}.json", report)
        detail = report.get("last_feedback", rows[-1] if rows else {})
        raise RuntimeError(f"{error}；夹爪反馈：{detail}") from error


def read_view_grip(arm, reference=None, *, closed=True):
    """Watch a confirmed empty jaw. Never change its opening during motion."""

    def read():
        grip = arm.grip()
        if closed:
            require(-5.0 <= grip["opening_mm"] <= 2.0, "闭合空爪开度超限")
        else:
            require(-5.0 <= grip["opening_mm"] <= 86.0, "空爪开度反馈超出量程")
        require(abs(grip["effort_nm"]) <= CONTINUOUS_CONTACT_HARD_LIMIT_NM, "夹爪过力")
        if reference is not None:
            require(
                grip["enabled"] == reference["enabled"]
                and abs(grip["opening_mm"] - reference["opening_mm"]) <= BOTTLE_HOLDING_OPENING_TOLERANCE_MM,
                f"观察途中空爪状态变化，出发 {reference['opening_mm']:.1f} mm，"
                f"当前 {grip['opening_mm']:.1f} mm，使能 {grip['enabled']}",
            )
        return grip

    return common.confirm_feedback(
        arm,
        "empty_load",
        read,
        lambda g: abs(g["effort_nm"]) > 0.22,
        "空爪持续负载异常",
        require_enabled=False,
    )


class _ViewJaw(HomingJaw):
    """The same homing driver, sharing the main task clock, STOP and SDK."""

    def __init__(self, arm):
        self.arm = arm
        self.cancel_check = arm.cancel_check
        self.robot = arm.robot
        self.wait, self.event, self.run = arm.wait, arm.event, arm.run
        self.auto_enable, self.touched_grip = True, False

    def grip(self):
        sample = self.arm.grip()
        require(abs(sample["effort_nm"]) <= CONTINUOUS_CONTACT_HARD_LIMIT_NM, "张爪过力")
        return sample


def _measure_open(arm):
    """Measure a conservative lower bound despite small encoder oscillations."""
    samples = []
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        arm.cancel_check()
        arm.state()
        g = arm.grip()
        require(g["enabled"] and not g.get("status_code", 0) & 0x3F, "夹爪失能或驱动故障")
        require(0 <= time.time() - g["timestamp_s"] < 0.3, "夹爪反馈过期")
        require(-2 <= g["opening_mm"] <= 86, "空爪开度反馈超出量程")
        require(abs(g["effort_nm"]) <= CONTINUOUS_CONTACT_HARD_LIMIT_NM, "张爪过力")
        if samples and g["timestamp_s"] < samples[-1]["timestamp_s"]:
            raise RuntimeError("夹爪反馈时间倒退")
        if not samples or g["timestamp_s"] > samples[-1]["timestamp_s"]:
            samples = (samples + [g.copy()])[-5:]
            if (
                len(samples) == 5
                and samples[-1]["timestamp_s"] - samples[0]["timestamp_s"] >= 0.18
                and np.ptp([round(x["opening_mm"] * 1000) for x in samples]) <= 500
            ):
                return samples
        arm.wait(0.05)
    raise RuntimeError("张爪后未获得可用于规划的稳定反馈")


def ensure_open(bus, request):
    """Converge to an open jaw; allow one correction after a settled rebound."""
    from .limits import use_settled_opening

    arm, c = bus.arm, request.config
    require(
        c["open_feedback_mm"] == 85.4
        and c["closed_feedback_mm"] == -0.6
        and c["actual_max_opening_m"] == 0.070,
        "张爪设置不符",
    )
    ready = open_ready_mm(c)
    if request.required_gap_m:
        require(0 < request.required_gap_m < 0.069, "瓶径超过可用开度")
        # Same 0.1 mm downward rounding and 0.2 feedback-mm deadband as the
        # planning model. Never change the calibrated command or its effort.
        physical = (np.floor(request.required_gap_m * 10000) + 1) / 10000
        needed = (
            c["closed_feedback_mm"]
            + 0.2
            + physical * (c["open_feedback_mm"] - c["closed_feedback_mm"]) / c["actual_max_opening_m"]
        )
        ready = max(ready, float(needed))
    conf = dict(
        zero_definition="full_open",
        target_feedback_mm=c["open_feedback_mm"],
        open_ready_mm=ready,
        effort_mNm=200,
        encoder_zero_changed=False,
    )
    bus.opening = None
    changed = False
    for attempt in range(2):
        arm.cancel_check()
        request.check_view()
        require(getattr(arm, "bottle_hold_command", None) is None, "仍有持瓶指令")
        g = read_view_grip(arm, closed=False)
        if not g["enabled"] or g["opening_mm"] < ready:
            # Recheck after waiting for initial-load confirmation, before the first send.
            request.check_view()
            bus.report(State.OPENING, "补张" if attempt else request.location)
            arm.event("table_open", f"{request.location}已检查，原位张开空爪")
            jaw = _ViewJaw(arm)
            try:
                jaw._start_gripper_home(conf)
                while not jaw.gripper_ready:
                    arm.wait(0.05)
                    arm.state()
                    jaw.update_gripper()
            finally:
                arm.touched_grip = jaw.touched_grip or arm.touched_grip
                changed |= jaw.touched_grip
        samples = request.read_window(lambda: _measure_open(arm))
        measured = {}
        use_settled_opening(measured, c, samples, measured_scene=True)
        if measured["opening_mm"] >= open_ready_mm(c) and measured["opening_m"] > request.required_gap_m:
            bus.opening = measured
            write_json(
                arm.run / "view_retry_gripper_opened.json",
                dict(
                    status="stable_feedback",
                    samples=samples,
                    opening_mm=measured["opening_mm"],
                    peak_abs_effort_nm=max(abs(s["effort_nm"]) for s in samples),
                    corrections=attempt,
                    changed=changed,
                ),
            )
            arm.event("table_open_ready", f"{request.location}空爪已张开，按实测几何规划")
            return changed
    raise RuntimeError("原位补张后开度仍不足，未开始接近")
