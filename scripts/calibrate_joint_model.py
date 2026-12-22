#!/usr/bin/env python3
"""Offline joint-model fitting and independent validation. No hardware commands."""
import argparse
from pathlib import Path
import yaml
from eye_in_hand_toolkit.joint_model import create_candidate, evaluate_session

p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="command", required=True)
fit = sub.add_parser("fit")
fit.add_argument("--session", type=Path, required=True)
fit.add_argument("--output", type=Path, required=True)
validate = sub.add_parser("validate")
validate.add_argument("--session", type=Path, required=True)
validate.add_argument("--calibration", type=Path, required=True)
validate.add_argument("--output", type=Path, required=True)
validate.add_argument("--promote", action="store_true")
a = p.parse_args()
if a.command == "fit":
    r = create_candidate(a.session, a.output)
    print("软件偏置（度）:", r["robot_model"]["joint_zero_offsets_deg"])
    print("拟合与留出检查:", "PASS" if r["fitting_passed"] else "FAIL")
    print("等待独立多轴验证，accepted: false")
else:
    c = yaml.safe_load(a.calibration.read_text())
    r = evaluate_session(a.session, c)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(yaml.safe_dump(r, allow_unicode=True, sort_keys=False))
    print("独立验证:", "PASS" if r["accepted"] else "FAIL")
    print("平移 RMS (mm):", r["board_in_base_translation_rms_mm"])
    print("旋转 RMS (deg):", r["board_in_base_rotation_rms_deg"])
    if a.promote:
        c.update(accepted=bool(r["accepted"]),
                 status="independently_validated" if r["accepted"] else "independent_validation_failed",
                 independent_validation=r)
        a.calibration.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False))
        if r["accepted"]:
            print("已标记可用于定位；控制器笛卡尔抓放仍禁用。")
        else:
            print("独立验证未通过；已撤销定位可用标记。")
    if not r["accepted"]:
        raise SystemExit(2)
print("报告:", a.output)
