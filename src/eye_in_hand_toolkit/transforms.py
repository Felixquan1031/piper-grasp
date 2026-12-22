"""Rigid-transform helpers and the coordinate convention used by this project.

``T_A_B`` maps a point represented in frame B into frame A::

    p_A = T_A_B @ p_B
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return make_transform(rotation.T, -(rotation.T @ translation))


def pose_xyz_deg_to_transform(pose: list[float] | np.ndarray) -> np.ndarray:
    """Convert ``[x_m,y_m,z_m,rx,ry,rz]`` using PiPER's Rz*Ry*Rx convention."""
    pose = np.asarray(pose, dtype=np.float64).reshape(6)
    rotation = Rotation.from_euler("xyz", pose[3:], degrees=True).as_matrix()
    return make_transform(rotation, pose[:3])


def transform_to_pose_xyz_deg(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    angles = Rotation.from_matrix(transform[:3, :3]).as_euler("xyz", degrees=True)
    return np.r_[transform[:3, 3], angles]


def transform_point(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
    point = np.asarray(point, dtype=np.float64).reshape(3)
    return (np.asarray(transform, dtype=np.float64)[:3, :3] @ point
            + np.asarray(transform, dtype=np.float64)[:3, 3])


def rotation_angle_deg(rotation: np.ndarray) -> float:
    return float(np.degrees(Rotation.from_matrix(rotation).magnitude()))


def mean_transform(transforms: list[np.ndarray]) -> np.ndarray:
    if not transforms:
        raise ValueError("transforms must not be empty")
    rotations = Rotation.from_matrix(np.stack([t[:3, :3] for t in transforms]))
    translation = np.mean([t[:3, 3] for t in transforms], axis=0)
    return make_transform(rotations.mean().as_matrix(), translation)

