"""Read hardware feedback and RGB-D frames without enabling or moving the arm."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from piper_sdk import C_PiperForwardKinematics

from eye_in_hand_toolkit.board import BoardSpec, detect_charuco, draw_detection
from eye_in_hand_toolkit.hardware import OrbbecCamera, PiperRobot
from eye_in_hand_toolkit.transforms import pose_xyz_deg_to_transform, rotation_angle_deg

ROOT = Path(__file__).resolve().parents[1]
output = ROOT / "results" / "host_20260911"
output.mkdir(parents=True, exist_ok=True)
config = yaml.safe_load((ROOT / "configs" / "my_setup.yaml").read_text())
report = {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S%z")}

robot = PiperRobot(**config["robot"])
try:
    poses = [robot.read_pose() for _ in range(10)]
    last = poses[-1]
    report["robot"] = {
        "pose_xyz_deg": last["pose_xyz_deg"].tolist(),
        "joint_deg": last["joint_deg"].tolist(),
        "max_feedback_age_s": max(p["feedback_age_s"] for p in poses),
        "max_position_spread_mm": max(p["position_spread_mm"] for p in poses),
        "max_angle_spread_deg": max(p["angle_spread_deg"] for p in poses),
        "fk_comparison": {},
    }
    for offset in (0, 1):
        fk = np.array(C_PiperForwardKinematics(offset).CalFK(np.deg2rad(last["joint_deg"]))[-1])
        fk[:3] /= 1000
        T = pose_xyz_deg_to_transform(fk)
        report["robot"]["fk_comparison"][str(offset)] = {
            "translation_error_mm": float(np.linalg.norm(fk[:3] - last["pose_xyz_deg"][:3]) * 1000),
            "rotation_error_deg": rotation_angle_deg(T[:3, :3].T @ last["T_base_gripper"][:3, :3]),
        }
finally:
    robot.piper.DisconnectPort()

spec = BoardSpec(**config["board"])
best = None
saved_frame = None
fractions = []
detected = 0
with OrbbecCamera(align_depth=True) as camera:
    started = time.monotonic()
    for _ in range(30):
        frame = camera.read()
        if saved_frame is None:
            saved_frame = frame
        if frame.depth_m is not None:
            fractions.append(float(np.mean(np.isfinite(frame.depth_m) & (frame.depth_m > 0))))
        detection = detect_charuco(frame.color_bgr, spec, frame.camera_matrix, frame.distortion)
        if detection is not None:
            detected += 1
            if best is None or detection["corner_count"] > best["corner_count"]:
                best, saved_frame = detection, frame
    report["camera"] = {
        "device": camera.device_info,
        "color_shape": list(saved_frame.color_bgr.shape),
        "aligned_depth_shape": None if saved_frame.depth_m is None else list(saved_frame.depth_m.shape),
        "frames_checked": 30,
        "elapsed_s": time.monotonic() - started,
        "frames_with_depth": len(fractions),
        "mean_valid_depth_fraction": float(np.mean(fractions)) if fractions else 0,
        "camera_matrix": camera.camera_matrix.tolist(),
        "distortion_policy": camera.distortion_policy,
    }

cv2.imwrite(str(output / "color.png"), saved_frame.color_bgr)
cv2.imwrite(str(output / "board_preflight.png"), draw_detection(saved_frame.color_bgr, best))
if saved_frame.depth_m is not None:
    np.save(output / "aligned_depth_m.npy", saved_frame.depth_m)
report["board"] = {"detected_frames": detected, "frames_checked": 30}
if best is not None:
    report["board"].update({
        "corner_count": best["corner_count"],
        "reprojection_rms_px": best["reprojection_rms_px"],
        "distance_m": float(best["T_camera_target"][2, 3]),
    })
(output / "preflight.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(report, indent=2, ensure_ascii=False))
