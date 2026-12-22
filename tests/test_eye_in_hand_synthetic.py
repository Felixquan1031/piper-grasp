import numpy as np

from eye_in_hand_toolkit.calibration import rigid_motion_consistency, solve_eye_in_hand
from eye_in_hand_toolkit.transforms import (
    invert_transform,
    pose_xyz_deg_to_transform,
    rotation_angle_deg,
)


def test_eye_in_hand_recovers_camera_to_gripper_transform():
    T_gripper_camera = pose_xyz_deg_to_transform([0.04, -0.02, 0.10, 2, -12, 4])
    T_base_target = pose_xyz_deg_to_transform([0.42, -0.18, 0.03, 0, 0, 92])
    robot_poses = [
        [0.25, -0.12, 0.30, 170, -15, -20],
        [0.31, -0.08, 0.34, 145, 10, 15],
        [0.28, 0.03, 0.38, -160, 20, 35],
        [0.20, 0.10, 0.32, 135, -25, 65],
        [0.36, 0.05, 0.28, -145, 12, -55],
        [0.23, -0.02, 0.41, 155, 30, 80],
        [0.33, 0.12, 0.36, -175, -18, 110],
        [0.27, -0.15, 0.37, 125, 22, -90],
    ]
    pairs = []
    for pose in robot_poses:
        T_base_gripper = pose_xyz_deg_to_transform(pose)
        T_camera_target = (
            invert_transform(T_gripper_camera)
            @ invert_transform(T_base_gripper)
            @ T_base_target
        )
        pairs.append({
            "T_base_gripper": T_base_gripper,
            "T_camera_target": T_camera_target,
        })
    result = solve_eye_in_hand(pairs)[0]
    estimated = np.asarray(result["T_gripper_camera"])
    translation_error = np.linalg.norm(
        estimated[:3, 3] - T_gripper_camera[:3, 3]
    )
    rotation_error = rotation_angle_deg(
        estimated[:3, :3].T @ T_gripper_camera[:3, :3]
    )
    assert translation_error < 1e-7
    assert rotation_error < 1e-5
    consistency = rigid_motion_consistency(pairs)
    assert consistency["rotation_angle_difference_rms_deg"] < 1e-6


def test_rigid_motion_consistency_detects_non_rigid_sample():
    pairs = []
    for angle in (0, 20, 40, 60):
        pairs.append({
            "T_base_gripper": pose_xyz_deg_to_transform([0, 0, 0, 0, 0, angle]),
            "T_camera_target": pose_xyz_deg_to_transform([0, 0, 1, 0, 0, -angle]),
        })
    pairs[-1]["T_camera_target"] = pose_xyz_deg_to_transform(
        [0, 0, 1, 0, 0, -35]
    )
    consistency = rigid_motion_consistency(pairs)
    assert consistency["rotation_angle_difference_rms_deg"] > 5.0
