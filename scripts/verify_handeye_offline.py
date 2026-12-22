#!/usr/bin/env python3
"""Repeatable independent fixed-board test. Reads files only; no hardware I/O."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from eye_in_hand_toolkit.board import BoardSpec, detect_charuco
from eye_in_hand_toolkit.calibration import load_session, _score, rigid_motion_consistency
from eye_in_hand_toolkit.joint_model import model_pose


def verify(session, training_session, calibration):
    meta, rows = load_session(session)
    train_meta, train_rows = load_session(training_session)
    if session.resolve() == training_session.resolve() or meta['board'] != train_meta['board']:
        raise ValueError('必须使用同一规格标定板的新验证会话')
    training_hashes = {hashlib.sha256((training_session / row['image']).read_bytes()).hexdigest()
                       for row in train_rows}
    k = np.array(calibration['camera_matrix'])
    d = np.array(calibration['distortion'])
    x = np.array(calibration['T_gripper_camera'])
    pairs, hashes, rejected = [], [], []
    for row in rows:
        path = session / row['image']
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in training_hashes or digest in hashes:
            raise ValueError('验证图像与训练集或另一验证图像重复')
        hashes.append(digest)
        im = cv2.imread(str(path))
        obs = None if im is None else detect_charuco(im, BoardSpec(**meta['board']), k, d)
        if obs is None or obs['reprojection_rms_px'] > 1.5:
            rejected.append(row['index'])
            continue
        g = (model_pose(row['joint_deg'], calibration['robot_model'])
             if calibration.get('robot_model') else np.array(row['T_base_gripper']))
        pairs.append({'T_base_gripper': g, 'T_camera_target': obs['T_camera_target'],
                      'reprojection_rms_px': obs['reprojection_rms_px']})
    if len(pairs) < 5:
        raise ValueError('独立验证至少需要 5 个有效姿态，建议 10 个')
    report = _score(x, pairs)
    motion = rigid_motion_consistency(pairs)
    g = np.array([p['T_base_gripper'] for p in pairs])
    rv = Rotation.from_matrix(g[0, :3, :3].T @ g[:, :3, :3]).as_rotvec()
    singular = np.rad2deg(np.linalg.svd(rv, compute_uv=False))
    max_angle = np.rad2deg(np.max(np.linalg.norm(rv, axis=1)))
    diverse = bool(singular[1] >= 3 and max_angle >= 10)
    ref = calibration.get('T_base_target_train')
    if ref is None:
        ref = calibration['methods'][0]['T_base_target_mean']
    ref = np.array(ref)
    boards = np.array([p['T_base_gripper'] @ x @ p['T_camera_target'] for p in pairs])
    trans = np.linalg.norm(boards[:, :3, 3] - ref[:3, 3], axis=1) * 1000
    rot = np.rad2deg(Rotation.from_matrix(ref[:3, :3].T @ boards[:, :3, :3]).magnitude())
    reproj = [p['reprojection_rms_px'] for p in pairs]
    report.update(
        sample_count=len(pairs), rejected_indices=rejected,
        independent_images=True, image_hashes=hashes,
        source_session=str(session.resolve()), training_session=str(training_session.resolve()),
        mean_reprojection_rms_px=float(np.mean(reproj)), max_reprojection_rms_px=float(max(reproj)),
        rigid_motion_consistency=motion, multi_axis_motion=diverse,
        motion_singular_values_deg=singular.tolist(), max_relative_rotation_deg=float(max_angle),
        training_reference_translation_rms_mm=float(np.sqrt(np.mean(trans ** 2))),
        training_reference_rotation_rms_deg=float(np.sqrt(np.mean(rot ** 2))),
        training_reference_translation_max_mm=float(max(trans)),
        training_reference_rotation_max_deg=float(max(rot)),
        target_positions_base_m=boards[:, :3, 3].tolist(),
        joint_range_deg={'min': np.min([row['joint_deg'] for row in rows], axis=0).tolist(),
                         'max': np.max([row['joint_deg'] for row in rows], axis=0).tolist()},
        limitations='固定板在本次姿态范围内的一致性；不是外部量具测得的基座绝对精度，也不是抓取验收。',
    )
    fitted = calibration.get('fitting_passed', calibration.get('quality', {}).get('accepted', False))
    checks = {
        'training_passed': bool(fitted), 'no_rejected_images': not rejected,
        'multi_axis_motion': diverse,
        'translation_rms_le_5mm': report['board_in_base_translation_rms_mm'] <= 5,
        'rotation_rms_le_1deg': report['board_in_base_rotation_rms_deg'] <= 1,
        'relative_rotation_rms_le_2deg': motion['rotation_angle_difference_rms_deg'] <= 2,
        'relative_rotation_median_le_1deg': motion['rotation_angle_difference_median_deg'] <= 1,
        'training_reference_translation_le_5mm': report['training_reference_translation_rms_mm'] <= 5,
        'training_reference_rotation_le_1deg': report['training_reference_rotation_rms_deg'] <= 1,
    }
    report['checks'] = {k: bool(v) for k, v in checks.items()}
    report['accepted'] = all(checks.values())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--training-session', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--promote', action='store_true')
    args = p.parse_args()
    c = yaml.safe_load(args.calibration.read_text())
    report = verify(args.session, args.training_session, c)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(report, allow_unicode=True, sort_keys=False))
    if args.promote:
        c.update(accepted=report['accepted'], usage='localization_only',
                 status='independently_validated' if report['accepted'] else 'independent_validation_failed',
                 independent_validation=report)
        args.calibration.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False))
    print(json.dumps({k: report[k] for k in ('accepted', 'sample_count',
        'board_in_base_translation_rms_mm', 'board_in_base_rotation_rms_deg',
        'training_reference_translation_rms_mm', 'training_reference_rotation_rms_deg', 'checks')},
        ensure_ascii=False, indent=2))
    return 0 if report['accepted'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
