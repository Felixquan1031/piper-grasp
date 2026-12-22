"""Confirm released-gripper feedback without treating one sample as a load.

No hardware access or motion commands. One monitor belongs to one controller's
release/return phase; callers can poll it without changing trajectory timing.
"""

from collections import deque
import json
from .journal import write_json
import math
import time


class ReleaseFeedbackError(RuntimeError):
    def __init__(self, reason, report):
        self.release_evidence = report
        super().__init__("松爪反馈未保持张开或仍有负载，不执行撤离/回零：" + reason)


class ReleaseOpeningMonitor:
    opening_tolerance_mm = 10.0
    effort_limit_nm = 0.22
    opening_confirm_s = 0.15
    effort_confirm_s = 0.30
    minimum_samples = 3
    maximum_feedback_age_s = 0.30

    def __init__(self, target_feedback_mm):
        self.target = float(target_feedback_mm)
        if not math.isfinite(self.target):
            raise ValueError("松爪目标反馈必须为有限数值")
        self.windows = {}
        self.recent = deque(maxlen=24)
        self.last_stamp = None
        self.last_poll = None
        self.status = "clear"

    def update(self, grip):
        now = time.monotonic()
        stamp = grip.get("timestamp_s", now)
        opening = float(grip["opening_mm"])
        effort = float(grip["effort_nm"])
        previous_status = self.status
        report = {
            "time": time.time(),
            "target_feedback_mm": self.target,
            "gripper": dict(grip),
            "opening_deviation_mm": abs(opening - self.target),
            "opening_tolerance_mm": self.opening_tolerance_mm,
            "effort_limit_nm": self.effort_limit_nm,
            "opening_confirm_s": self.opening_confirm_s,
            "effort_confirm_s": self.effort_confirm_s,
            "minimum_samples": self.minimum_samples,
            "timestamp_source": "device" if "timestamp_s" in grip else "host_monotonic",
        }

        def reject(code, reason):
            self.status = "rejected"
            report.update(
                status=self.status, reason_code=code, reason=reason, recent_samples=list(self.recent)
            )
            raise ReleaseFeedbackError(reason, report)

        if not grip["enabled"]:
            reject("gripper_disabled", "夹爪失能")
        if grip.get("status_code", 64) & 0x3F:
            reject("gripper_driver_fault", "夹爪驱动报告故障")
        if not all(math.isfinite(x) for x in (opening, effort, stamp)):
            reject("invalid_gripper_feedback", "夹爪反馈含无效数值")
        if "timestamp_s" in grip and not 0 <= time.time() - stamp < self.maximum_feedback_age_s:
            reject("stale_gripper_feedback", "夹爪反馈过期或时间无效")

        fresh = self.last_stamp is None or stamp > self.last_stamp
        report["new_feedback"] = fresh
        if fresh:
            # A pause or a gap in device evidence cannot prove persistence.
            if (
                self.last_poll is not None
                and max(now - self.last_poll, stamp - self.last_stamp) >= self.maximum_feedback_age_s
            ):
                self.windows.clear()
            self.last_stamp, self.last_poll = stamp, now
            self.recent.append({"time": report["time"], **grip})
            active = {
                "opening": round(report["opening_deviation_mm"] * 1000)
                > round(self.opening_tolerance_mm * 1000),
                "effort": abs(effort) > self.effort_limit_nm,
            }
            for name, bad in active.items():
                if not bad:
                    self.windows.pop(name, None)
                    continue
                window = self.windows.setdefault(
                    name, {"started_at": now, "first_timestamp_s": stamp, "samples": 0}
                )
                window["samples"] += 1
                window["duration_s"] = max(
                    0.0, min(now - window["started_at"], stamp - window["first_timestamp_s"])
                )
        report["pending"] = {
            name: {"samples": window["samples"], "duration_s": window["duration_s"]}
            for name, window in self.windows.items()
        }
        for name, window in self.windows.items():
            duration = self.opening_confirm_s if name == "opening" else self.effort_confirm_s
            if window["samples"] >= self.minimum_samples and window["duration_s"] + 1e-9 >= duration:
                if name == "opening":
                    reject(
                        "opening_not_maintained",
                        f"开度偏差 {report['opening_deviation_mm']:.1f} mm 持续 "
                        f"{window['duration_s']:.3f} 秒（{window['samples']} 次新反馈）",
                    )
                reject(
                    "sustained_empty_gripper_effort",
                    f"空爪力矩 {effort:.3f} N·m 持续超限 "
                    f"{window['duration_s']:.3f} 秒（{window['samples']} 次新反馈，"
                    f"当前开度 {opening:.1f} mm）",
                )
        self.status = "pending" if self.windows else "clear"
        report.update(status=self.status, recovered=previous_status == "pending" and self.status == "clear")
        return report


def _empty_gripper_check(arm, config, *, confirm=True):
    """Reuse release evidence; only pending start/endpoint checks wait in place."""
    target = float(config["open_feedback_mm"])
    monitor = getattr(arm, "release_opening_monitor", None)
    if monitor is None or monitor.target != target:
        monitor = arm.release_opening_monitor = ReleaseOpeningMonitor(target)
    while True:
        try:
            report = monitor.update(arm.grip())
        except ReleaseFeedbackError as error:
            write_json(arm.run / "empty_gripper_failure.json", error.release_evidence)
            raise
        if report["new_feedback"] and (report["status"] == "pending" or report["recovered"]):
            with (arm.run / "empty_gripper_guard.jsonl").open("a") as stream:
                stream.write(json.dumps(report) + "\n")
        if not confirm or report["status"] == "clear":
            return report
        # Never begin another movement on unconfirmed abnormal feedback.
        # Polls during a trajectory use confirm=False and never pause its clock.
        arm.cancel_check()
        getattr(arm, "wait", time.sleep)(0.02)


def confirmed_empty(arm, monitor, config):
    grip = arm.grip()
    target = getattr(monitor, "target", config.get("open_feedback_mm", 85.4))
    tolerance = getattr(monitor, "opening_tolerance_mm", 10.0)
    effort_limit = getattr(monitor, "effort_limit_nm", 0.22)
    if (
        not grip.get("enabled")
        or grip.get("status_code", 0) & 0x3F
        or not all(
            type(grip.get(k)) in (int, float) and math.isfinite(grip[k]) for k in ("opening_mm", "effort_nm")
        )
        or abs(grip["opening_mm"] - target) > tolerance
        or abs(grip["effort_nm"]) > effort_limit
    ):
        return False
    if "timestamp_s" in grip and not 0 <= time.time() - grip["timestamp_s"] < 0.3:
        return False
    return True
