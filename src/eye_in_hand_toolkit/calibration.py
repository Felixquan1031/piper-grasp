"""Eye-in-hand calibration, scoring and serialization."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from .board import BoardSpec, detect_charuco, detect_charuco_points
from .transforms import (
    invert_transform,
    mean_transform,
    rotation_angle_deg,
)


METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def rigid_motion_consistency(pairs: list[dict]) -> dict:
    """Evaluate a hand-eye invariant without knowing the hand-eye transform.

    With a fixed target and rigid camera mount, every pair of robot and vision
    poses has the same relative rotation angle.  Violations reveal a moving
    base/target/camera mount or badly synchronized measurements.
    """
    differences = []
    for index, left in enumerate(pairs):
        for right in pairs[:index]:
            robot_angle = rotation_angle_deg(
                right["T_base_gripper"][:3, :3].T
                @ left["T_base_gripper"][:3, :3]
            )
            vision_angle = rotation_angle_deg(
                right["T_camera_target"][:3, :3].T
                @ left["T_camera_target"][:3, :3]
            )
            differences.append(abs(robot_angle - vision_angle))
    if not differences:
        raise ValueError("至少需要两个姿态才能检查刚体运动一致性")
    values = np.asarray(differences, dtype=np.float64)
    return {
        "pair_count": int(values.size),
        "rotation_angle_difference_median_deg": float(np.median(values)),
        "rotation_angle_difference_rms_deg": float(np.sqrt(np.mean(values**2))),
        "rotation_angle_difference_p95_deg": float(np.percentile(values, 95)),
        "rotation_angle_difference_max_deg": float(np.max(values)),
    }


def refine_camera_intrinsics(
    session_dir: Path,
    samples: list[dict],
    spec: BoardSpec,
    initial_camera_matrix: np.ndarray,
) -> dict:
    """Re-estimate color K/D from the same diverse ChArUco image set."""
    object_points = []
    image_points = []
    image_size = None
    for sample in samples:
        image = cv2.imread(str(session_dir / sample["image"]))
        if image is None:
            continue
        size = (image.shape[1], image.shape[0])
        if image_size is None:
            image_size = size
        elif image_size != size:
            raise ValueError("标定集包含不同图像分辨率，不能重估统一内参")
        detection = detect_charuco_points(image, spec)
        if detection is None:
            continue
        object_points.append(detection["object_points"].astype(np.float32))
        image_points.append(detection["image_points"].astype(np.float32))
    if len(object_points) < 8 or image_size is None:
        raise ValueError(f"可用于重估彩色内参的图像仅 {len(object_points)} 张，至少需要 8 张")
    rms, camera_matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        np.asarray(initial_camera_matrix, dtype=np.float64).copy(),
        np.zeros(5, dtype=np.float64),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS,
    )
    return {
        "camera_matrix": camera_matrix,
        "distortion": np.asarray(distortion, dtype=np.float64).reshape(-1),
        "rms_px": float(rms),
        "image_count": len(object_points),
        "image_size_px": list(image_size),
    }


def load_session(session_dir: Path) -> tuple[dict, list[dict]]:
    metadata = yaml.safe_load((session_dir / "session.yaml").read_text())
    rows = []
    with (session_dir / "samples.jsonl").open() as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return metadata, rows


def _score(T_gripper_camera: np.ndarray, pairs: list[dict]) -> dict:
    # In eye-in-hand, the board is fixed in the robot base/world frame.
    board_in_base = [
        p["T_base_gripper"] @ T_gripper_camera @ p["T_camera_target"]
        for p in pairs
    ]
    center = mean_transform(board_in_base)
    translation_errors = np.array([
        np.linalg.norm(t[:3, 3] - center[:3, 3]) * 1000.0 for t in board_in_base
    ])
    rotation_errors = np.array([
        rotation_angle_deg(center[:3, :3].T @ t[:3, :3]) for t in board_in_base
    ])
    return {
        "board_in_base_translation_rms_mm": float(np.sqrt(np.mean(translation_errors**2))),
        "board_in_base_translation_max_mm": float(np.max(translation_errors)),
        "board_in_base_rotation_rms_deg": float(np.sqrt(np.mean(rotation_errors**2))),
        "board_in_base_rotation_max_deg": float(np.max(rotation_errors)),
        "T_base_target_mean": center.tolist(),
    }


def solve_eye_in_hand(pairs: list[dict]) -> list[dict]:
    """Solve T_gripper_camera for a camera rigidly mounted on the end-effector."""
    if len(pairs) < 3:
        raise ValueError("至少需要 3 个姿态；实际建议 12–25 个")
    gripper_to_base = [p["T_base_gripper"] for p in pairs]
    target_to_camera = [p["T_camera_target"] for p in pairs]
    results = []
    for name, method in METHODS.items():
        try:
            rotation, translation = cv2.calibrateHandEye(
                [t[:3, :3] for t in gripper_to_base],
                [t[:3, 3] for t in gripper_to_base],
                [t[:3, :3] for t in target_to_camera],
                [t[:3, 3] for t in target_to_camera],
                method=method,
            )
            T = np.eye(4)
            T[:3, :3] = rotation
            T[:3, 3] = np.asarray(translation).reshape(3)
            if not np.isfinite(T).all() or np.linalg.det(rotation) < 0.9:
                continue
            score = _score(T, pairs)
            score.update({"method": name, "T_gripper_camera": T.tolist()})
            results.append(score)
        except cv2.error:
            continue
    if not results:
        raise RuntimeError("所有手眼标定算法均失败；通常是姿态旋转变化不足")
    results.sort(key=lambda x: (
        x["board_in_base_translation_rms_mm"],
        x["board_in_base_rotation_rms_deg"],
    ))
    return results


def calibrate_session(session_dir: Path, output: Path) -> dict:
    metadata, samples = load_session(session_dir)
    K_factory = np.asarray(metadata["camera_matrix"], dtype=np.float64)
    spec = BoardSpec(**metadata["board"])
    refine = bool(metadata.get("calibration", {}).get("refine_color_intrinsics", False))
    intrinsic_report = None
    if refine:
        intrinsic_report = refine_camera_intrinsics(session_dir, samples, spec, K_factory)
        K = intrinsic_report["camera_matrix"]
        distortion = intrinsic_report["distortion"]
        intrinsics_source = "charuco_refined"
    else:
        K = K_factory
        distortion = np.asarray(metadata["distortion"], dtype=np.float64)
        intrinsics_source = metadata.get("distortion_policy", "session_factory")
    max_reprojection = float(
        metadata.get("calibration", {}).get("max_reprojection_error_px", 1.5)
    )
    pairs = []
    rejected = []
    for sample in samples:
        image = cv2.imread(str(session_dir / sample["image"]))
        detection = None if image is None else detect_charuco(image, spec, K, distortion)
        if detection is None:
            rejected.append({"index": sample["index"], "reason": "board_not_detected"})
            continue
        if detection["reprojection_rms_px"] > max_reprojection:
            rejected.append({
                "index": sample["index"],
                "reason": "reprojection_error",
                "value_px": detection["reprojection_rms_px"],
            })
            continue
        pairs.append({
            "index": sample["index"],
            "T_base_gripper": np.asarray(sample["T_base_gripper"], dtype=np.float64),
            "T_camera_target": detection["T_camera_target"],
            "reprojection_rms_px": detection["reprojection_rms_px"],
        })
    minimum = int(metadata.get("calibration", {}).get("min_samples", 12))
    if len(pairs) < minimum:
        raise ValueError(f"有效样本仅 {len(pairs)} 个，配置要求至少 {minimum} 个")
    results = solve_eye_in_hand(pairs)
    motion_check = rigid_motion_consistency(pairs)
    calibration_cfg = metadata.get("calibration", {})
    limits = {
        "max_pair_rotation_rms_deg": float(
            calibration_cfg.get("max_pair_rotation_rms_deg", 2.0)
        ),
        "max_pair_rotation_median_deg": float(
            calibration_cfg.get("max_pair_rotation_median_deg", 1.0)
        ),
        "max_board_translation_rms_mm": float(
            calibration_cfg.get("max_board_translation_rms_mm", 5.0)
        ),
        "max_board_rotation_rms_deg": float(
            calibration_cfg.get("max_board_rotation_rms_deg", 1.0)
        ),
    }
    best = results[0]
    failures = []
    checks = (
        ("pair_rotation_rms", motion_check["rotation_angle_difference_rms_deg"],
         limits["max_pair_rotation_rms_deg"], "deg"),
        ("pair_rotation_median", motion_check["rotation_angle_difference_median_deg"],
         limits["max_pair_rotation_median_deg"], "deg"),
        ("board_translation_rms", best["board_in_base_translation_rms_mm"],
         limits["max_board_translation_rms_mm"], "mm"),
        ("board_rotation_rms", best["board_in_base_rotation_rms_deg"],
         limits["max_board_rotation_rms_deg"], "deg"),
    )
    for name, value, limit, unit in checks:
        if value > limit:
            failures.append({"check": name, "value": value, "limit": limit, "unit": unit})
    report = {
        "schema_version": 1,
        "convention": "T_A_B maps coordinates from frame B to frame A",
        "sample_count": len(pairs),
        "rejected": rejected,
        "mean_reprojection_rms_px": float(np.mean([p["reprojection_rms_px"] for p in pairs])),
        "intrinsics_source": intrinsics_source,
        "camera_matrix": K.tolist(),
        "distortion": distortion.tolist(),
        "intrinsic_calibration": None if intrinsic_report is None else {
            "rms_px": intrinsic_report["rms_px"],
            "image_count": intrinsic_report["image_count"],
            "image_size_px": intrinsic_report["image_size_px"],
        },
        "accepted": not failures,
        "quality": {
            "accepted": not failures,
            "rigid_motion_consistency": motion_check,
            "limits": limits,
            "failures": failures,
        },
        "selected_method": results[0]["method"],
        "T_gripper_camera": results[0]["T_gripper_camera"],
        "T_camera_gripper": invert_transform(
            np.asarray(results[0]["T_gripper_camera"], dtype=np.float64)
        ).tolist(),
        "methods": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True))
    return report


def validate_session(session_dir: Path, calibration_file: Path) -> dict:
    """Evaluate a saved calibration on a preferably independent capture session."""
    metadata, samples = load_session(session_dir)
    calibration = yaml.safe_load(calibration_file.read_text())
    if calibration.get("accepted") is not True:
        raise ValueError("标定结果未通过质量门槛（accepted != true），拒绝用于验证")
    if calibration.get("robot_model") is not None:
        from .joint_model import evaluate_session
        return evaluate_session(session_dir, calibration)
    T_gripper_camera = np.asarray(calibration["T_gripper_camera"], dtype=np.float64)
    K = np.asarray(calibration["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(calibration["distortion"], dtype=np.float64)
    spec = BoardSpec(**metadata["board"])
    pairs = []
    for sample in samples:
        image = cv2.imread(str(session_dir / sample["image"]))
        detection = None if image is None else detect_charuco(image, spec, K, distortion)
        if detection is not None:
            pairs.append({
                "T_base_gripper": np.asarray(sample["T_base_gripper"], dtype=np.float64),
                "T_camera_target": detection["T_camera_target"],
                "reprojection_rms_px": detection["reprojection_rms_px"],
            })
    if len(pairs) < 3:
        raise ValueError("验证集有效样本不足 3 个")
    report = _score(T_gripper_camera, pairs)
    report["sample_count"] = len(pairs)
    report["mean_reprojection_rms_px"] = float(
        np.mean([p["reprojection_rms_px"] for p in pairs])
    )
    return report
