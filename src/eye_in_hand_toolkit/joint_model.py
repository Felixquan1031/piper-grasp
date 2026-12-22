"""Joint-offset calibration. Offsets are software-only, never motor zero writes."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .board import BoardSpec, detect_charuco
from .calibration import load_session, refine_camera_intrinsics, rigid_motion_consistency, solve_eye_in_hand, _score
from .transforms import invert_transform, mean_transform

MODEL_KIND = "piper_dh_zero_offsets_v1"


def forward_kinematics(joints_deg, offsets_deg, dh_is_offset=0):
    """PiPER SDK modified DH, output metres; accepts (6,) or (N,6)."""
    q = np.asarray(joints_deg, dtype=float)
    single = q.ndim == 1
    q = np.atleast_2d(q)
    offsets = np.asarray(offsets_deg, dtype=float)
    if q.shape[1:] != (6,) or offsets.shape != (6,) or not np.isfinite(q).all() or not np.isfinite(offsets).all():
        raise ValueError("关节角与软件偏置必须为有限的六维向量")
    if dh_is_offset not in (0, 1):
        raise ValueError("未知 PiPER DH 模型")
    alpha = np.radians([0, -90, 0, 90, -90, 90])
    theta = np.array([0, -174.22, -100.78, 0, 0, 0])
    if dh_is_offset:
        theta[1:3] += [2, -2]
    angles = np.radians(q + offsets + theta)
    lengths = np.array([0, 0, 285.03, -21.98, 0, 0]) / 1000
    distances = np.array([123, 0, 0, 250.75, 0, 91]) / 1000
    result = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    for k in range(6):
        ca, sa = np.cos(alpha[k]), np.sin(alpha[k])
        ct, st = np.cos(angles[:, k]), np.sin(angles[:, k])
        t = np.broadcast_to(np.eye(4), result.shape).copy()
        t[:, 0, 0], t[:, 0, 1], t[:, 0, 3] = ct, -st, lengths[k]
        t[:, 1, 0], t[:, 1, 1], t[:, 1, 2], t[:, 1, 3] = st * ca, ct * ca, -sa, -sa * distances[k]
        t[:, 2, 0], t[:, 2, 1], t[:, 2, 2], t[:, 2, 3] = st * sa, ct * sa, ca, ca * distances[k]
        result = result @ t
    return result[0] if single else result


def model_pose(joints_deg, model):
    if model.get("kind") != MODEL_KIND:
        raise ValueError("不支持的机器人修正模型")
    return forward_kinematics(joints_deg, model["joint_zero_offsets_deg"], model["dh_is_offset"])


def _transform(vector):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec(vector[:3]).as_matrix()
    t[:3, 3] = vector[3:]
    return t


def _vector(t):
    return np.r_[Rotation.from_matrix(t[:3, :3]).as_rotvec(), t[:3, 3]]


def fit_model(joints_deg, camera_poses, train_mask, dh_is_offset=0):
    """Fit J2--J5 offsets plus hand-eye and board pose; J1/J6 are fixed gauges."""
    q, c, mask = np.asarray(joints_deg), np.asarray(camera_poses), np.asarray(train_mask, dtype=bool)
    if len(q) != len(c) or len(mask) != len(q) or mask.sum() < 12:
        raise ValueError("运动学拟合至少需要 12 个训练样本")
    qt, ct = q[mask], c[mask]
    ii, jj = np.triu_indices(len(qt), 1)
    visual_angles = Rotation.from_matrix(ct[ii, :3, :3] @ ct[jj, :3, :3].transpose(0, 2, 1)).magnitude()

    def rotation_residual(b):
        g = forward_kinematics(qt, [0, 0, *b, 0], dh_is_offset)
        angles = Rotation.from_matrix(g[ii, :3, :3].transpose(0, 2, 1) @ g[jj, :3, :3]).magnitude()
        return np.degrees(angles - visual_angles)

    rotation_fit = least_squares(rotation_residual, [0, 0, 0], bounds=(-45, 45))
    b = np.r_[0, rotation_fit.x]
    g = forward_kinematics(qt, [0, *b, 0], dh_is_offset)
    x = np.asarray(solve_eye_in_hand([{"T_base_gripper": a, "T_camera_target": v} for a, v in zip(g, ct)])[0]["T_gripper_camera"])
    y = mean_transform(list(g @ x @ ct))
    initial = np.r_[b, _vector(x), _vector(y)]

    def residual(v):
        h = forward_kinematics(qt, [0, *v[:4], 0], dh_is_offset) @ _transform(v[4:10]) @ ct
        target = _transform(v[10:16])
        return np.r_[((h[:, :3, 3] - target[:3, 3]) / .005).ravel(),
                     (Rotation.from_matrix(target[:3, :3].T @ h[:, :3, :3]).as_rotvec() / np.radians(1)).ravel()]

    fit = least_squares(residual, initial, bounds=(np.r_[[-45] * 4, [-np.inf] * 12], np.r_[[45] * 4, [np.inf] * 12]), max_nfev=500)
    if not fit.success or not np.isfinite(fit.x).all() or np.max(abs(fit.x[:4])) > 44.9:
        raise ValueError("运动学修正拟合未可靠收敛")
    return {"kind": MODEL_KIND, "dh_is_offset": dh_is_offset,
            "joint_zero_offsets_deg": [0., *fit.x[:4].tolist(), 0.],
            "offset_application": "q_model_deg = q_feedback_deg + joint_zero_offsets_deg",
            "controller_zero_modified": False}, _transform(fit.x[4:10]), _transform(fit.x[10:16])


def score_model(q, c, model, x, reference=None):
    g = model_pose(q, model)
    pairs = [{"T_base_gripper": a, "T_camera_target": b} for a, b in zip(g, c)]
    score = _score(x, pairs)
    score["rigid_motion_consistency"] = rigid_motion_consistency(pairs)
    if reference is not None:
        h = g @ x @ c
        score["reference_translation_rms_mm"] = float(np.sqrt(np.mean(np.sum((h[:, :3, 3] - reference[:3, 3]) ** 2, axis=1))) * 1000)
        score["reference_rotation_rms_deg"] = float(np.degrees(np.sqrt(np.mean(Rotation.from_matrix(reference[:3, :3].T @ h[:, :3, :3]).magnitude() ** 2))))
    return score


def passes(score):
    motion = score["rigid_motion_consistency"]
    values = [score["board_in_base_translation_rms_mm"], score["board_in_base_rotation_rms_deg"],
              motion["rotation_angle_difference_rms_deg"], motion["rotation_angle_difference_median_deg"]]
    return bool(np.isfinite(values).all() and all(a <= b for a, b in zip(values, [5., 1., 2., 1.])))


def observations(session, k, distortion, board):
    metadata, rows = load_session(session)
    if metadata["board"] != board:
        raise ValueError("验证集标定板配置与拟合集不同")
    q, c, hashes, errors = [], [], [], []
    for row in rows:
        path = session / row["image"]
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (530, 848):
            raise ValueError(f"图像缺失或分辨率不匹配: {path}")
        detected = detect_charuco(image, BoardSpec(**board), k, distortion)
        if detected is None or detected["reprojection_rms_px"] > 1.5:
            raise ValueError(f"样本 {row['index']} 未通过角点/重投影质量检查")
        q.append(row["joint_deg"])
        c.append(detected["T_camera_target"])
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        errors.append(detected["reprojection_rms_px"])
    if len(hashes) != len(set(hashes)):
        raise ValueError("采集包含重复图像")
    return np.asarray(q), np.asarray(c), hashes, errors


def create_candidate(session: Path, output: Path):
    meta, rows = load_session(session)
    if len(rows) < 18:
        raise ValueError("至少需要 18 组数据以保留运动学验证样本")
    refine = bool(meta.get('calibration', {}).get('refine_color_intrinsics', False))
    if refine:
        intr = refine_camera_intrinsics(session, rows, BoardSpec(**meta["board"]), np.array(meta["camera_matrix"]))
    else:
        intr = {'camera_matrix': np.array(meta['camera_matrix']),
                'distortion': np.array(meta['distortion']), 'rms_px': None}
    q, c, hashes, errors = observations(session, intr["camera_matrix"], intr["distortion"], meta["board"])
    mask = np.arange(len(q)) % 3 != 0
    model, x, y = fit_model(q, c, mask, meta["robot"]["dh_is_offset"])
    train, held = score_model(q[mask], c[mask], model, x, y), score_model(q[~mask], c[~mask], model, x, y)
    fitting_passed = passes(train) and passes(held) and held["reference_translation_rms_mm"] <= 5 and held["reference_rotation_rms_deg"] <= 1
    report = {"schema_version": 2, "accepted": False, "usage": "localization_only",
              "status": "awaiting_independent_validation" if fitting_passed else "fitting_failed",
              "robot_model": model, "source_session": str(session.resolve()), "source_image_hashes": hashes,
              "board": meta["board"], "camera_matrix": intr["camera_matrix"].tolist(),
              "distortion": intr["distortion"].tolist(), "intrinsic_rms_px": intr["rms_px"],
              "sample_count": len(q), "kinematic_train_count": int(mask.sum()),
              "kinematic_holdout_count": int((~mask).sum()),
              "holdout_note": ("K/D use source images; holdout is for joint/hand-eye model, not independent camera calibration."
                               if refine else "K/D fixed from session camera calibration; not fitted on source images."),
              "intrinsics_source": "refined_from_charuco" if refine else meta.get('distortion_policy', 'session_factory'),
              "T_gripper_camera": x.tolist(), "T_camera_gripper": invert_transform(x).tolist(),
              "T_base_target_train": y.tolist(), "mean_reprojection_rms_px": float(np.mean(errors)),
              "fitting_passed": bool(fitting_passed), "training": train, "kinematic_holdout": held}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(report, allow_unicode=True, sort_keys=False))
    return report


def evaluate_session(session: Path, calibration: dict):
    q, c, hashes, errors = observations(session, np.array(calibration["camera_matrix"]), np.array(calibration["distortion"]), calibration["board"])
    if len(q) < 5:
        raise ValueError("独立验证至少需要 5 个不同姿态，建议 8–10 个")
    if set(hashes) & set(calibration["source_image_hashes"]):
        raise ValueError("验证集与拟合集包含相同图像，不能作为独立验证")
    g = model_pose(q, calibration["robot_model"])
    rv = Rotation.from_matrix(g[0, :3, :3].T @ g[:, :3, :3]).as_rotvec()
    singular = np.linalg.svd(rv, compute_uv=False)
    diverse = bool(singular[1] >= np.radians(3) and np.max(np.linalg.norm(rv, axis=1)) >= np.radians(10))
    if "T_base_target_train" not in calibration:
        raise ValueError("修正模型缺少训练时的固定板基座参考，不能做独立验证")
    report = score_model(q, c, calibration["robot_model"], np.array(calibration["T_gripper_camera"]),
                         np.array(calibration["T_base_target_train"]))
    report.update(sample_count=len(q), mean_reprojection_rms_px=float(np.mean(errors)),
                  multi_axis_motion=diverse, motion_singular_values_deg=np.degrees(singular).tolist(),
                  source_session=str(session.resolve()), image_hashes=hashes)
    reference_passed = bool(report["reference_translation_rms_mm"] <= 5 and
                            report["reference_rotation_rms_deg"] <= 1)
    report["absolute_reference_passed"] = reference_passed
    report["accepted"] = bool(calibration["fitting_passed"] and diverse and
                              passes(report) and reference_passed)
    return report
