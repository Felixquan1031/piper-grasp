#!/usr/bin/env python3
"""Inspect or recover a stationary Joy-Con MOVE_P target-limit trip."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eye_in_hand_toolkit.jog_control import read_state
from eye_in_hand_toolkit.joycon_teleop import PiperTeleopBridge
from eye_in_hand_toolkit.target_limit_recovery import (
    apply_current_hold, apply_zero_hold, plan_current_hold, plan_zero_hold,
)
from recover_collision_trip import ensure_no_project_controller


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--can", default="can0")
    parser.add_argument("--execute", action="store_true", help="apply a same-position joint hold; no reset or drive enable")
    parser.add_argument("--current-pose", action="store_true", help="hold a proven stationary in-range nonzero pose, including an unreached rejected target")
    args = parser.parse_args(argv)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    output = ROOT / "results" / "joycon_setup_20261117" / f"target_limit_recovery_{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"mode": "execute" if args.execute else "inspect", "status": "starting"}
    with (ROOT / ".piper-ui.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_no_project_controller()
        bridge = PiperTeleopBridge(args.can, 5)
        try:
            bridge.wait_for_feedback()
            samples = []
            for index in range(4):
                if index:
                    time.sleep(0.05)
                samples.append(read_state(bridge.robot))
            planner = plan_current_hold if args.current_pose else plan_zero_hold
            recover = apply_current_hold if args.current_pose else apply_zero_hold
            report['before'] = samples
            hold = planner(samples, now=time.time())
            report.update(before=samples, hold_joints_mdeg=hold,
                          plan=["pause", "clear_rejected_current_plan", "preload_same_joint_hold",
                                "select_CAN_MOVE_J_5_percent", "repeat_same_joint_hold", "leave_paused"],
                          resets_sent=False, drive_enable_commands_sent=False, zero_or_limit_writes=False)
            print("恢复计划：清除本次被拒绝的规划，切回 MOVE_J 并保持实时关节角。", flush=True)
            print("保持目标 (度)：", [value / 1000 for value in hold], flush=True)
            if not args.execute:
                report["status"] = "planned_only"
                print("只读检查完成；没有发送控制指令。", flush=True)
                return 0
            report["after"] = recover(bridge.robot, hold, lambda: read_state(bridge.robot))
            report["status"] = "recovered_and_paused"
            print("目标超限已清除，已切回关节控制并保持原位暂停。", flush=True)
            return 0
        except Exception as exc:
            report.update(status="failed", error=str(exc))
            raise
        finally:
            bridge.close()
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print("恢复记录：", output, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
