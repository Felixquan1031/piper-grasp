"""Bounded manual probes. CLI retains process locking, vision and joint checks."""

import json
import time
from . import sdk as jaw_sdk


def open_step(r, a, emit, s, read_state, check_state):
    def grip():
        return jaw_sdk.feedback(r)

    before = grip()
    jaw_sdk.request_range(r)
    time.sleep(0.15)
    param = jaw_sdk.range_reply(r)
    if not 0 <= time.time() - param.time_stamp < 0.5:
        raise RuntimeError("Missing live gripper range feedback")
    maximum = param.arm_gripper_teaching_param_feedback.max_range_config
    if maximum not in (70, 100) or a.open_mm > maximum:
        raise ValueError("Requested opening exceeds the controller-configured range")
    emit({"event": "read_controller_gripper_range", "maximum": maximum, "configuration_modified": False})
    if not 0.5 <= a.open_mm - before["opening_mm"] <= 25:
        raise ValueError("Only an opening increment of 0.5..25 mm is allowed")
    emit(
        {
            "event": "before_open",
            "arm": s,
            "gripper": before,
            "target_opening_mm": a.open_mm,
            "command_effort_nm": 0.3,
        }
    )
    if a.initialize_disabled:
        if before["enabled"]:
            raise RuntimeError("Initialization is restricted to an already disabled gripper")
        # grip() has already rejected every reported fault. No arm disable,
        # controller reset, or encoder-zero command is sent here.
        jaw_sdk.command(r, round(a.open_mm * 1000), 0, 0x02, 0)
        emit({"event": "vendor_disabled_gripper_init", "code": 2, "zero_setting": 0})
        time.sleep(0.2)
    end = time.monotonic() + 5
    last_send = -1
    while time.monotonic() < end:
        if (a.output / "STOP").exists():
            raise RuntimeError("STOP requested")
        now = read_state(r)
        check_state(now)
        if max(abs(x - y) for x, y in zip(s["joints_mdeg"], now["joints_mdeg"])) > 350:
            raise RuntimeError("Arm joints changed unexpectedly during gripper-only check")
        g = grip()
        if g["enabled"] and abs(g["opening_mm"] - a.open_mm) < 1:
            emit({"event": "opening_reached", "gripper": g, "arm": now})
            return
        if time.monotonic() - last_send > 0.2:
            jaw_sdk.command(r, round(a.open_mm * 1000), 300, 0x01, 0)
            last_send = time.monotonic()
        time.sleep(0.05)
    emit({"event": "final_gripper_feedback", "gripper": grip()})
    raise RuntimeError("Opening did not reach target; no further commands")


def cancel_open(r, a):
    jaw_sdk.command(r, round(a.open_mm * 1000), 0, 0x00, 0)


def close_step(
    r, a, emit, state, grip, g0, alignment, capture, vision_check, before, q, geometry, OUT, cv2, progress
):
    if g0["opening_mm"] - a.close_mm < 50:
        raise RuntimeError("Closing would pass the bounded empty-grasp limit")
    emit(
        {
            "event": "prepared",
            "alignment_mm": alignment,
            "gripper": g0,
            "max_closing_mm": a.close_mm,
            "effort_limit_nm": 0.2,
        }
    )
    if not a.execute:
        return
    if not g0["enabled"]:
        jaw_sdk.command(r, round(g0["opening_mm"] * 1000), 0, 2, 0)
        time.sleep(0.2)
        emit({"event": "initialize_already_disabled_fault_free_gripper", "zero_written": False})
    for i in range(round(a.close_mm / a.step_mm)):
        state()
        previous = grip()
        target = g0["opening_mm"] - (i + 1) * a.step_mm
        jaw_sdk.command(r, round(target * 1000), 200, 1, 0)
        progress["touched"] = True
        deadline = time.monotonic() + 2.0
        last_send = time.monotonic()
        contact = False
        while time.monotonic() < deadline:
            state()
            g = grip()
            if g["enabled"] and abs(g["opening_mm"] - target) < 0.25:
                break
            if time.monotonic() - last_send > 0.2:
                jaw_sdk.command(r, round(target * 1000), 200, 1, 0)
                last_send = time.monotonic()
            time.sleep(0.05)
        else:
            g = grip()
            if g["enabled"] and g["opening_mm"] - target > 0.25 and abs(g["effort_nm"]) > 0.10:
                contact = True
            else:
                raise RuntimeError("Closing did not track the small position command")
        time.sleep(0.25)
        now = capture()
        check = vision_check(before, now, q, geometry["reference_roi"])
        if check["median_error_mm"] > 2 or check["p90_error_mm"] > 8:
            raise RuntimeError("Can displaced during closing; inspect before continuing")
        settled = grip()
        if abs(settled["effort_nm"]) >= 0.15 and previous["opening_mm"] - settled["opening_mm"] < 0.25:
            contact = True
        emit(
            {
                "event": "contact_candidate" if contact else "closing_increment",
                "gripper": grip(),
                "object_consistency": check,
            }
        )
        cv2.imwrite(str(OUT / "latest_closing.png"), now["color"])
        if contact:
            (OUT / "contact_candidate.json").write_text(
                json.dumps(
                    {
                        "state": state(),
                        "gripper": grip(),
                        "geometry": geometry,
                        "time": time.time(),
                        "lift_verified": False,
                    },
                    indent=2,
                )
            )
            break


def hold_probe(r):
    g = jaw_sdk.feedback(r)
    jaw_sdk.command(r, round(g["opening_mm"] * 1000), 100)
