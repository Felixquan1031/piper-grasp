"""Consecutive, distinct-feedback confirmation for software trip thresholds.

Pure bookkeeping: never sends commands, changes thresholds or paces a motion.
Driver faults, stale/invalid data and operator stop are checked by the caller.
"""

import json
import math
import time
from collections import deque


MINIMUM_TRIP_SAMPLES = 3
MAXIMUM_EVIDENCE_GAP_S = 0.30
CONFIRMATION_TIMEOUT_S = MINIMUM_TRIP_SAMPLES * MAXIMUM_EVIDENCE_GAP_S


def feedback_stamp(sample):
    if sample is not None:
        if "timestamp_s" in sample:
            return float(sample["timestamp_s"]), "gripper"
        if sample.get("timestamps"):
            return float(sample["timestamps"][0]), "joint"
    # Some offline test doubles and old tools do not expose device stamps.
    return time.monotonic(), "host_monotonic"


class FeedbackConfirmation:
    def __init__(self):
        self.conditions = {}
        self.last_report = None

    def update(self, key, bad, sample=None, *, message="", minimum_samples=3, minimum_duration_s=0.0):
        now = time.monotonic()
        stamp, source = feedback_stamp(sample)
        if not math.isfinite(stamp):
            raise ValueError("异常确认所用反馈时间戳无效")
        required = max(MINIMUM_TRIP_SAMPLES, int(minimum_samples))
        previous = self.conditions.get(key)
        fresh = previous is None or stamp > previous["last_stamp"]
        if previous is not None and (
            stamp < previous["last_stamp"]
            or max(now - previous["last_poll"], stamp - previous["last_stamp"]) >= MAXIMUM_EVIDENCE_GAP_S
        ):
            previous = None
            fresh = True
        row = previous or {
            "count": 0,
            "first_stamp": stamp,
            "started": now,
            "last_stamp": stamp,
            "last_poll": now,
            "recent_samples": deque(maxlen=12),
        }
        previous_count = row["count"]
        if fresh:
            if bad:
                if not row["count"]:
                    row["first_stamp"], row["started"] = stamp, now
                    row["recent_samples"].clear()
                row["count"] += 1
                row["recent_samples"].append(dict(sample or {}, evidence_timestamp_s=stamp))
            else:
                row["count"] = 0
                row["recent_samples"].clear()
            row["last_stamp"], row["last_poll"] = stamp, now
        self.conditions[key] = row
        duration = (
            max(0.0, min(row["last_stamp"] - row["first_stamp"], row["last_poll"] - row["started"]))
            if row["count"]
            else 0.0
        )
        confirmed = row["count"] >= required and duration + 1e-9 >= minimum_duration_s
        status = "confirmed" if confirmed else "pending" if row["count"] else "clear"
        self.last_report = {
            "time": time.time(),
            "condition": key,
            "status": status,
            "message": message,
            "consecutive_samples": row["count"],
            "required_consecutive_samples": required,
            "duration_s": duration,
            "minimum_duration_s": minimum_duration_s,
            "timestamp_source": source,
            "timestamp_s": stamp,
            "new_feedback": fresh,
            "recovered": bool(previous_count and not row["count"]),
            "recent_samples": list(row["recent_samples"]),
        }
        return self.last_report

    def pending(self, key=None):
        return (
            bool(self.conditions.get(key, {}).get("count", 0))
            if key is not None
            else any(row["count"] for row in self.conditions.values())
        )

    def reset(self, key):
        self.conditions.pop(key, None)


class FeedbackTripError(RuntimeError):
    def __init__(self, message, evidence):
        self.feedback_evidence = evidence
        super().__init__(message)


def feedback_monitor(owner):
    monitor = getattr(owner, "_feedback_confirmation", None)
    if monitor is None:
        monitor = owner._feedback_confirmation = FeedbackConfirmation()
    return monitor


def feedback_trip(owner, key, bad, sample=None, *, message="", minimum_samples=3, minimum_duration_s=0.0):
    """Poll once; only new, consecutive abnormal feedback can confirm a trip."""
    report = feedback_monitor(owner).update(
        key,
        bad,
        sample,
        message=message,
        minimum_samples=minimum_samples,
        minimum_duration_s=minimum_duration_s,
    )
    run = getattr(owner, "run", None)
    if run is not None and report["new_feedback"] and (report["status"] != "clear" or report["recovered"]):
        from pathlib import Path

        with (Path(run) / "feedback_guard.jsonl").open("a") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, default=str) + "\n")
    if report["status"] == "confirmed":
        owner.feedback_failure = report
        if run is not None:
            from pathlib import Path

            (Path(run) / "feedback_guard_failure.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n"
            )
        return True
    return False


def check_feedback(owner, key, bad, message, sample=None, **policy):
    """Raise on confirmed failure; return False while evidence is pending."""
    if feedback_trip(owner, key, bad, sample, message=message, **policy):
        raise FeedbackTripError(message, feedback_monitor(owner).last_report)
    return not feedback_monitor(owner).pending(key)


def confirm_feedback(owner, key, read, bad, message, *, initial=None, require_enabled=True):
    """Resolve a precondition in place, without accepting a pending bad sample.

    ``read`` must return healthy feedback and must not send motor commands.
    Existing stale/driver/stop checks run through that reader on every poll.
    """
    feedback_monitor(owner).reset(key)
    sample = read() if initial is None else initial
    started = time.monotonic()
    while True:
        owner.cancel_check()
        if require_enabled and "enabled" in sample and not sample["enabled"]:
            raise RuntimeError("复核期间夹爪失能")
        if sample.get("status_code", 0) & 0x3F:
            raise RuntimeError("复核期间夹爪驱动故障")
        for field in ("opening_mm", "effort_nm", "timestamp_s"):
            if field in sample and not math.isfinite(float(sample[field])):
                raise ValueError("复核期间反馈包含无效数值")
        if "timestamp_s" in sample and not 0 <= time.time() - sample["timestamp_s"] < 0.3:
            raise RuntimeError("复核期间夹爪反馈过期")
        abnormal = bool(bad(sample))
        detail = message(sample) if callable(message) else message
        if check_feedback(owner, key, abnormal, detail, sample):
            return sample
        if time.monotonic() - started >= CONFIRMATION_TIMEOUT_S:
            raise FeedbackTripError(
                "异常复核未形成连续的新鲜反馈：" + detail, feedback_monitor(owner).last_report
            )
        owner.wait(0.02)
        sample = read()


def confirm_feedback_validation(owner, key, read, validate, *, initial=None):
    """Confirm a pure snapshot validator; exceptions retain their original type."""
    result = [None]
    failure = [None]

    def abnormal(sample):
        try:
            result[0] = validate(sample)
        except (ValueError, RuntimeError) as error:
            if getattr(error, "stop_requested", False):
                raise
            failure[0] = error
            return True
        return False

    try:
        sample = confirm_feedback(
            owner,
            key,
            read,
            abnormal,
            lambda s: str(failure[0]) if failure[0] is not None else "",
            initial=initial,
        )
    except FeedbackTripError as error:
        if failure[0] is not None:
            failure[0].feedback_evidence = error.feedback_evidence
            raise failure[0] from error
        raise
    return sample, result[0]
