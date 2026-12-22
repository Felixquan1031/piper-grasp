"""Measured opening, conservative physical model and tolerances."""

import numpy as np

BOTTLE_HOLDING_OPENING_TOLERANCE_MM = 2.0
MIN_OPEN_FEEDBACK_MM = 84.2  # prior stops planned with the legacy 69 mm model


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class StopRequested(RuntimeError):
    """An explicit stop request, not a sensor or actuation failure."""

    stop_requested = True


def opening_settled(samples, target, tolerance_mm=1.0):
    """Opening-only tolerance from successful local tests; not a contact rule."""
    if len(samples) < 5:
        return False
    rows = samples[-5:]
    stamps = [x["timestamp_s"] for x in rows]
    widths = np.array([round(x["opening_mm"] * 1000) for x in rows])
    return (
        all(x["enabled"] for x in rows)
        and np.all(np.diff(stamps) > 0)
        and stamps[-1] - stamps[0] >= 0.18
        and np.ptp(widths) <= 500
        and np.max(abs(widths - round(target * 1000))) <= round(tolerance_mm * 1000)
    )


def open_ready_mm(c):
    """90% travel between the two existing encoder endpoints."""
    closed = c["closed_feedback_mm"]
    return round(closed + 0.90 * (c["open_feedback_mm"] - closed), 3)


def use_settled_opening(source, c, samples, *, measured_scene=False):
    # Account for encoder deadband, using the minimum of fresh measurements
    # rather than assuming that the requested position has been reached.
    widths = [row["opening_mm"] for row in samples]
    require(
        len(widths) >= 5
        and np.isfinite(widths).all()
        and max(widths) <= 86
        and (measured_scene or np.ptp(widths) <= 0.5),
        "张开反馈不稳定",
    )
    # New scenes use the measured width. Never promote a narrower reading to
    # the legacy 69 mm assumption or to the commanded full-open position.
    if measured_scene:
        floor = min(min(widths), max(open_ready_mm(c), min(widths) - 0.2))
        floor = min(floor, c["open_feedback_mm"])
    else:
        require(min(widths) >= MIN_OPEN_FEEDBACK_MM, "开度不足以复用原停点的 69 mm 模型")
        floor = max(MIN_OPEN_FEEDBACK_MM, min(min(widths), c["open_feedback_mm"]) - 0.2)
    width = (
        c["actual_max_opening_m"]
        * (floor - c["closed_feedback_mm"])
        / (c["open_feedback_mm"] - c["closed_feedback_mm"])
    )
    # Round down to 0.1 mm. Keep the original lower bound with unchanged jaws.
    source.update(
        opening_mm=float(np.median(widths)),
        feedback_floor=floor,
        opening_m=float(np.floor(width * 10000) / 10000),
    )
    require(0 < source["opening_m"] <= c["actual_max_opening_m"], "开口标定不一致")
