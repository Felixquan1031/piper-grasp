import numpy as np
import cv2

from eye_in_hand_toolkit.board import BoardSpec, detect_charuco
from eye_in_hand_toolkit.picker import depth_pixel_to_camera, point_camera_to_base
from eye_in_hand_toolkit.transforms import (
    invert_transform,
    pose_xyz_deg_to_transform,
    transform_to_pose_xyz_deg,
)


def test_transform_inverse_and_pose_roundtrip():
    pose = np.array([0.31, -0.12, 0.25, 20.0, -15.0, 35.0])
    transform = pose_xyz_deg_to_transform(pose)
    assert np.allclose(transform @ invert_transform(transform), np.eye(4), atol=1e-12)
    assert np.allclose(transform_to_pose_xyz_deg(transform), pose, atol=1e-10)


def test_depth_projection_and_base_transform():
    depth = np.ones((9, 9), dtype=np.float32) * 0.8
    K = np.array([[400.0, 0, 4.0], [0, 400.0, 4.0], [0, 0, 1]])
    point_c = depth_pixel_to_camera(4, 4, depth, K, 5)
    assert np.allclose(point_c, [0, 0, 0.8])
    T_b_c = pose_xyz_deg_to_transform([0.1, 0.2, 0.3, 0, 0, 0])
    assert np.allclose(
        point_camera_to_base(point_c, T_b_c, np.eye(4)),
        [0.1, 0.2, 1.1],
    )


def test_generated_board_is_detectable(tmp_path):
    from eye_in_hand_toolkit.board import draw_board

    spec = BoardSpec()
    path = tmp_path / "board.png"
    draw_board(spec, path)
    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    K = np.array([[1400.0, 0, w / 2], [0, 1400.0, h / 2], [0, 0, 1]])
    detection = detect_charuco(image, spec, K, np.zeros(5))
    assert detection is not None
    assert detection["corner_count"] >= 20
