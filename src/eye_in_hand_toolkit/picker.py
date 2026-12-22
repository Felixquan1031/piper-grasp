"""Depth-pixel projection and guarded top-down pick/place execution."""

from __future__ import annotations

import cv2
import numpy as np

from .transforms import (
    invert_transform,
    pose_xyz_deg_to_transform,
    transform_point,
)


def depth_pixel_to_camera(
    u: int,
    v: int,
    depth_m: np.ndarray,
    camera_matrix: np.ndarray,
    window_px: int = 7,
    distortion: np.ndarray | None = None,
) -> np.ndarray:
    if depth_m is None:
        raise ValueError("没有对齐深度图")
    radius = max(1, window_px // 2)
    h, w = depth_m.shape
    x0, x1 = max(0, u - radius), min(w, u + radius + 1)
    y0, y1 = max(0, v - radius), min(h, v + radius + 1)
    valid = depth_m[y0:y1, x0:x1]
    valid = valid[np.isfinite(valid) & (valid > 0.01)]
    if valid.size < 3:
        raise ValueError("点击处没有足够的有效深度像素")
    z = float(np.median(valid))
    pixel = np.array([[[float(u), float(v)]]], dtype=np.float64)
    if distortion is not None and np.any(np.abs(distortion) > 1e-12):
        pixel = cv2.undistortPoints(
            pixel,
            np.asarray(camera_matrix, dtype=np.float64),
            np.asarray(distortion, dtype=np.float64),
            P=np.asarray(camera_matrix, dtype=np.float64),
        )
    u_ray, v_ray = pixel.reshape(2)
    fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
    cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
    return np.array([(u_ray - cx) * z / fx, (v_ray - cy) * z / fy, z])


def point_camera_to_base(
    point_camera: np.ndarray,
    T_base_gripper: np.ndarray,
    T_gripper_camera: np.ndarray,
) -> np.ndarray:
    """Transform a camera point using the robot pose at image acquisition time."""
    return transform_point(T_base_gripper @ T_gripper_camera, point_camera)


def inside_workspace(point: np.ndarray, workspace: dict) -> bool:
    names = ("x", "y", "z")
    return all(float(workspace[name][0]) <= float(point[i]) <= float(workspace[name][1])
               for i, name in enumerate(names))


def build_flange_target(
    tcp_position_m: np.ndarray,
    tcp_orientation_xyz_deg: list[float],
    T_gripper_tcp: np.ndarray,
) -> np.ndarray:
    desired_tcp = pose_xyz_deg_to_transform(
        [*np.asarray(tcp_position_m, dtype=float), *tcp_orientation_xyz_deg]
    )
    return desired_tcp @ invert_transform(T_gripper_tcp)


def execute_pick_place(robot, point_base: np.ndarray, config: dict) -> None:
    pp = config["pick_place"]
    tool = config["tool"]
    if not tool.get("confirmed", False):
        raise ValueError("tool.confirmed=false；请先实测 TCP 偏移并改为 true")
    orientation = pp.get("tcp_orientation_xyz_deg")
    place_pose = pp.get("place_tcp_pose")
    if orientation is None or place_pose is None:
        raise ValueError("必须在配置中填写抓取姿态和 place_tcp_pose")
    workspace = pp["workspace_m"]
    pick = np.asarray(point_base, dtype=float).copy()
    pick[2] += float(pp.get("grasp_z_offset_m", 0.0))
    hover = pick.copy()
    hover[2] += float(pp["hover_m"])
    place = np.asarray(place_pose[:3], dtype=float)
    place_hover = place.copy()
    place_hover[2] += float(pp["hover_m"])
    for name, point in (("pick", pick), ("pick_hover", hover),
                        ("place", place), ("place_hover", place_hover)):
        if not inside_workspace(point, workspace):
            raise ValueError(f"{name} {point.tolist()} 超出 workspace_m，拒绝运动")
    T_gripper_tcp = pose_xyz_deg_to_transform([
        *tool["translation_m"], *tool["rotation_xyz_deg"]
    ])
    speed = int(pp["speed_percent"])
    effort = float(pp["gripper_effort_nm"])
    open_mm, closed_mm = float(pp["gripper_open_mm"]), float(pp["gripper_closed_mm"])
    robot.enable()
    robot.gripper(open_mm, effort)
    robot.move_transform(build_flange_target(hover, orientation, T_gripper_tcp), speed)
    robot.move_transform(build_flange_target(pick, orientation, T_gripper_tcp), speed)
    robot.gripper(closed_mm, effort)
    robot.move_transform(build_flange_target(hover, orientation, T_gripper_tcp), speed)
    robot.move_transform(build_flange_target(place_hover, place_pose[3:], T_gripper_tcp), speed)
    robot.move_transform(build_flange_target(place, place_pose[3:], T_gripper_tcp), speed)
    robot.gripper(open_mm, effort)
    robot.move_transform(build_flange_target(place_hover, place_pose[3:], T_gripper_tcp), speed)
