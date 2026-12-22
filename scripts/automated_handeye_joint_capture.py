#!/usr/bin/env python3
"""Safely acquire diverse eye-in-hand poses with PiPER direct CAN control.

The script never enables, disables, resets, or homes the arm. It requires the arm
to already be enabled in CAN/MOVE J mode and aborts on feedback, fault, ROSbag, or
target-tracking failures.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from piper_sdk import C_PiperInterface_V2

PROJECT = Path("/home/user/Eye in hand")
sys.path.insert(0, str(PROJECT / "src"))
from eye_in_hand_toolkit.jog_control import (  # noqa: E402
    check_feedback_health,
    check_targets,
    read_state,
)


def emit(event: dict, log_path: Path) -> None:
    event = {"time": datetime.now().isoformat(timespec="milliseconds"), **event}
    line = json.dumps(event, ensure_ascii=False)
    print(line, flush=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


class CaptureRun:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.run_dir = Path(args.output)
        self.frames_dir = self.run_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / "poses.jsonl"
        self.robot = C_PiperInterface_V2(args.can, judge_flag=False)
        self.robot.ConnectPort(piper_init=False)
        # SDK feedback objects start with zero timestamps until its receive
        # thread has observed the first full CAN status cycle.
        time.sleep(1.5)
        self.last_valid = None
        self.baseline = None
        self.valid = []

    def close(self) -> None:
        try:
            self.robot.DisconnectPort()
        except Exception:
            pass

    def ensure_recording(self) -> None:
        failure = Path(self.args.bag_dir) / "stream_failure.txt"
        if failure.exists():
            raise RuntimeError(f"ROS stream monitor stopped the recording: {failure}")
        search = f"ros2 bag record --output {self.args.bag_dir}"
        probe = subprocess.run(["pgrep", "-f", search], capture_output=True, text=True)
        if probe.returncode != 0:
            raise RuntimeError("formal ROSbag recorder is no longer running")

    def state(self):
        if (self.run_dir / "STOP").exists():
            raise RuntimeError("operator STOP file detected; no further commands")
        state = read_state(self.robot)
        check_feedback_health(state)
        if state["mode"] != 1:
            raise RuntimeError(f"arm is not in CAN mode (mode={state['mode']})")
        if state["move_mode"] != 1:
            raise RuntimeError(f"arm is not in MOVE J mode (move_mode={state['move_mode']})")
        enabled = [motor["enabled"] for motor in state["motors"]]
        faults = [motor["fault"] for motor in state["motors"]]
        if not all(enabled):
            raise RuntimeError(f"six-axis enable is not 111111: {enabled}")
        if any(faults):
            raise RuntimeError(f"joint fault feedback: {faults}")
        return state

    def wait_target(self, target, timeout=6.0):
        deadline = time.monotonic() + timeout
        settled = []
        last = None
        while time.monotonic() < deadline:
            last = self.state()
            error = max(abs(a - b) for a, b in zip(last["joints_mdeg"], target))
            settled.append(last["joints_mdeg"])
            settled = settled[-6:]
            # PiPER may settle a few tenths of a degree away from a command,
            # especially while crossing zero. Calibration uses measured feedback,
            # so exact command tracking is not required here.
            if error <= 500 and len(settled) >= 5:
                span = max(
                    max(row[j] for row in settled) - min(row[j] for row in settled)
                    for j in range(6)
                )
                if span <= 120:
                    return last
            time.sleep(0.05)
        raise RuntimeError(
            f"target timeout, target={target}, "
            f"feedback={None if last is None else last['joints_mdeg']}"
        )

    def move(self, target):
        self.ensure_recording()
        current = self.state()["joints_mdeg"]
        check_targets(current)
        check_targets(target)
        max_delta = max(abs(a - b) for a, b in zip(target, current))
        steps = max(1, int(math.ceil(max_delta / 1800.0)))
        for step in range(1, steps + 1):
            self.ensure_recording()
            self.state()
            waypoint = tuple(
                int(round(a + (b - a) * step / steps)) for a, b in zip(current, target)
            )
            self.robot.MotionCtrl_2(0x01, 0x01, self.args.speed, 0x00)
            self.robot.JointCtrl(*waypoint)
            self.wait_target(waypoint)
        return self.wait_target(tuple(target))

    def quality(self, index: int) -> dict:
        image = self.frames_dir / f"pose_{index:03d}.jpg"
        report = self.frames_dir / f"pose_{index:03d}.json"
        command = (
            'source /opt/ros/humble/setup.bash && '
            'exec /usr/bin/python3 "$1" --image "$2" --json "$3" --timeout 4'
        )
        result = subprocess.run(
            ["bash", "-lc", command, "bash", str(PROJECT / "scripts/capture_charuco_quality.py"),
             str(image), str(report)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if not report.exists():
            raise RuntimeError(f"frame quality helper failed: {result.stderr.strip()}")
        data = json.loads(report.read_text(encoding="utf-8"))
        margins = data.get("margins_px") or {}
        margin_min = min(margins.values()) if len(margins) == 4 else -999.0
        accepted = bool(
            data.get("ok")
            and int(data.get("corners", 0)) >= self.args.min_corners
            and float(data.get("reprojection_rms_px", 999.0)) <= self.args.max_rms
            and margin_min >= self.args.min_margin
            and float(data.get("camera_board_plane_distance_m", 0.0)) >= self.args.min_board_distance
        )
        data["accepted"] = accepted
        data["min_margin_px"] = margin_min
        data["helper_exit"] = result.returncode
        return data

    def record_candidate(self, index: int, name: str, target) -> bool:
        emit({"event": "move_start", "index": index, "name": name, "target_mdeg": target}, self.log_path)
        state = self.move(target)
        quality = self.quality(index)
        event = {
            "event": "quality",
            "index": index,
            "name": name,
            "target_mdeg": target,
            "feedback_mdeg": state["joints_mdeg"],
            "quality": quality,
        }
        emit(event, self.log_path)
        if quality["accepted"]:
            self.last_valid = tuple(state["joints_mdeg"])
            self.valid.append(event)
            # This interval supplies an unambiguous static sample to the bag importer.
            deadline = time.monotonic() + self.args.hold
            while time.monotonic() < deadline:
                self.ensure_recording()
                self.state()
                time.sleep(0.2)
            return True

        if self.last_valid is not None:
            emit({"event": "invalid_return", "index": index, "return_mdeg": self.last_valid}, self.log_path)
            self.move(self.last_valid)
        return False


def offsets_to_target(baseline, offsets_deg):
    return tuple(int(round(value + offset * 1000.0)) for value, offset in zip(baseline, offsets_deg))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--can", default="can0")
    parser.add_argument("--bag-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--speed", type=int, default=5)
    parser.add_argument("--hold", type=float, default=3.0)
    parser.add_argument("--min-valid", type=int, default=20)
    parser.add_argument("--target-valid", type=int, default=24)
    parser.add_argument("--min-corners", type=int, default=65)
    parser.add_argument("--max-rms", type=float, default=0.8)
    parser.add_argument("--min-margin", type=float, default=8.0)
    parser.add_argument("--min-board-distance", type=float, default=0.22)
    parser.add_argument("--plan", choices=("calibration", "validation"), default="calibration")
    args = parser.parse_args()
    if not 1 <= args.speed <= 5:
        parser.error("automatic acquisition speed must be between 1 and 5 percent")
    if Path(args.output, "poses.jsonl").exists():
        parser.error("refusing to append motion to an existing run")

    # Relative joint offsets [J1..J6], degrees. The first set emphasizes wrist
    # rotation; later sets add only small shoulder/elbow translation. Consecutive
    # commands are interpolated into <=1.8 degree waypoints.
    primary = [
        (0, 0, 0, 0, 0, 0),
        (0, 0, 0, -4, -1, -5),
        (-1, 0, 0, -8, -2, -10),
        (-2, 0, 0, -4, -3, -5),
        (-3, 0, 0, 0, -4, 0),
        (-3, 0, 0, 4, -3, 5),
        (-2, 0, 0, 8, -2, 10),
        (-1, 0, 0, 4, -1, 14),
        (0, 0, 0, 0, 0, 10),
        (1, 0, 0, -4, -1, 5),
        (0, 0, 0, -8, -2, 0),
        (-2, 0, 0, -4, -4, -5),
        (-3, 0, 0, 0, -2, -10),
        (-2, 0, 0, 4, 0, -5),
        (0, 0, 0, 8, -1, 0),
        (1, 0, 0, 4, -3, 5),
        (0, 2, -2, 0, -4, 10),
        (-1, 4, -2, -4, -3, 5),
        (-2, 4, -4, -8, -2, 0),
        (-3, 2, -4, -4, -1, -5),
        (-3, 2, -2, 0, -3, -10),
        (-2, 3, -3, 4, -4, -5),
        (-1, 3, -2, 8, -3, 0),
        (0, 2, -3, 4, -2, 8),
        (1, 2, -2, 0, -1, 12),
    ]
    fallback = [
        (-1, 1, -1, -6, -2, -8),
        (-2, 1, -1, -2, -3, -8),
        (-2, 2, -1, 2, -2, -4),
        (-1, 2, -2, 6, -1, 4),
        (0, 1, -2, 6, -3, 8),
        (0, 3, -1, 2, -4, 4),
        (-1, 3, -3, -2, -2, 0),
        (-2, 2, -3, 2, -1, 8),
        (-3, 1, -2, 6, -2, 12),
        (0, 0, -1, -2, -3, 12),
    ]
    validation = [
        (0.0, 0, 0, -6, -2, 3),
        (-1.5, 1, -1, -2, -4, 8),
        (-2.5, 2, -1, 2, -1, 12),
        (-0.5, 3, -3, 6, -2, 6),
        (0.5, 4, -2, 3, -3, 0),
        (-2.0, 4, -1, -5, -4, -6),
        (-3.0, 3, -4, -2, -2, -12),
        (-1.0, 1, -3, 7, -4, -8),
        (0.7, 2, -4, -6, -1, 10),
        (-2.7, 1, -2, 5, -3, 14),
        (-0.4, 3, -1, -4, -3, -10),
        (-2.2, 2, -3, 4, -1, 2),
        (0.3, 0.8, -0.5, -7, -1.5, -3),
        (-2.8, 3.8, -2.8, 3.5, -3.5, 5.5),
        (-0.8, 2.6, -3.5, 5.5, -2.5, -9),
        (-1.8, 1.6, -1.5, -3.5, -1.5, 11),
        (0.8, 3.6, -2.5, 1.5, -3.5, -7),
        (-2.4, 0.6, -3.8, -5.5, -2.5, 4),
    ]

    run = CaptureRun(args)
    failure = None
    try:
        initial = run.state()
        run.baseline = tuple(initial["joints_mdeg"])
        run.last_valid = run.baseline
        emit({
            "event": "start",
            "baseline_mdeg": run.baseline,
            "bag_dir": os.path.abspath(args.bag_dir),
            "speed_percent": args.speed,
            "hold_seconds": args.hold,
        }, run.log_path)
        if args.plan == "validation":
            candidates = [(f"validation_{i:02d}", item) for i, item in enumerate(validation)]
        else:
            candidates = [(f"primary_{i:02d}", item) for i, item in enumerate(primary)]
            candidates += [(f"fallback_{i:02d}", item) for i, item in enumerate(fallback)]
        for index, (name, offsets) in enumerate(candidates):
            if len(run.valid) >= args.target_valid:
                break
            target = offsets_to_target(run.baseline, offsets)
            run.record_candidate(index, name, target)
        if run.last_valid is not None and tuple(run.state()["joints_mdeg"]) != run.baseline:
            emit({"event": "return_baseline", "target_mdeg": run.baseline}, run.log_path)
            run.move(run.baseline)
        emit({"event": "complete", "valid_count": len(run.valid)}, run.log_path)
        if len(run.valid) < args.min_valid:
            failure = f"only {len(run.valid)} valid poses; require {args.min_valid}"
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        emit({"event": "abort", "error": failure}, run.log_path)
        # An unexpected tracking/control failure needs inspection, not another
        # automatic movement. Leave the arm holding its last commanded pose.
    finally:
        run.close()

    summary = {
        "ok": failure is None,
        "valid_count": len(run.valid),
        "required": args.min_valid,
        "baseline_mdeg": run.baseline,
        "error": failure,
        "run_dir": str(run.run_dir.resolve()),
    }
    (run.run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if failure is None else 2


if __name__ == "__main__":
    sys.exit(main())
