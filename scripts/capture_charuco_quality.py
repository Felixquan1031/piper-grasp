#!/usr/bin/env python3
"""Capture one ROS 2 compressed color frame and score the configured ChArUco board."""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage


class OneFrame(Node):
    def __init__(self, topic: str):
        super().__init__(f"handeye_quality_{os.getpid()}")
        self.frame = None
        self.frame_sequence = 0
        self.subscription = self.create_subscription(
            CompressedImage, topic, self._on_image, qos_profile_sensor_data
        )

    def _on_image(self, msg: CompressedImage) -> None:
        data = np.frombuffer(msg.data, dtype=np.uint8)
        self.frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        self.frame_sequence += 1


def detect(frame: np.ndarray) -> dict:
    # Project configuration: 12 x 9 ChArUco, 15 mm squares, 11 mm markers.
    dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_100)
    board = cv2.aruco.CharucoBoard_create(12, 9, 0.015, 0.011, dictionary)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
    result = {
        "ok": False,
        "markers": 0 if marker_ids is None else int(len(marker_ids)),
        "corners": 0,
        "reprojection_rms_px": None,
        "margins_px": None,
    }
    if marker_ids is None or len(marker_ids) < 4:
        return result

    count, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners, marker_ids, gray, board
    )
    if charuco_corners is None or charuco_ids is None or int(count) < 6:
        return result

    result["corners"] = int(count)
    camera_matrix = np.array(
        [[410.0702209472656, 0.0, 422.5442810058594],
         [0.0, 410.1741027832031, 265.53338623046875],
         [0.0, 0.0, 1.0]], dtype=np.float64
    )
    distortion = np.zeros((5, 1), dtype=np.float64)
    object_points = board.chessboardCorners[charuco_ids.reshape(-1)].astype(np.float64)
    image_points = charuco_corners.reshape(-1, 2).astype(np.float64)
    pnp_ok, rvec, tvec = cv2.solvePnP(
        object_points, image_points, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not pnp_ok:
        return result

    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, distortion)
    residual = projected.reshape(-1, 2) - image_points
    result["reprojection_rms_px"] = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))

    # OpenCV puts the board origin at the outer corner; the first INNER corner
    # is (square, square). Do not shift the physical boundary by one square.
    square = 0.015
    outer = np.array(
        [[0.0, 0.0, 0.0],
         [12.0 * square, 0.0, 0.0],
         [12.0 * square, 9.0 * square, 0.0],
         [0.0, 9.0 * square, 0.0]], dtype=np.float64
    )
    outer_image, _ = cv2.projectPoints(outer, rvec, tvec, camera_matrix, distortion)
    outer_image = outer_image.reshape(-1, 2)
    height, width = frame.shape[:2]
    result["margins_px"] = {
        "left": float(np.min(outer_image[:, 0])),
        "top": float(np.min(outer_image[:, 1])),
        "right": float(width - 1 - np.max(outer_image[:, 0])),
        "bottom": float(height - 1 - np.max(outer_image[:, 1])),
    }
    result["outer_corners_px"] = outer_image.tolist()
    normal = cv2.Rodrigues(rvec)[0][:, 2]
    result["camera_board_plane_distance_m"] = float(abs(normal @ tvec.reshape(3)))
    result["ok"] = True

    cv2.aruco.drawDetectedMarkers(frame, marker_corners, marker_ids)
    cv2.aruco.drawDetectedCornersCharuco(frame, charuco_corners, charuco_ids)
    cv2.polylines(frame, [np.rint(outer_image).astype(np.int32)], True, (0, 255, 0), 2)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="/camera/color/image_raw/compressed")
    parser.add_argument("--image", required=True)
    parser.add_argument("--json", required=True)
    parser.add_argument("--timeout", type=float, default=4.0)
    parser.add_argument("--frames", type=int, default=5)
    args = parser.parse_args()

    rclpy.init()
    node = OneFrame(args.topic)
    deadline = time.monotonic() + args.timeout
    try:
        best = None
        last_sequence = -1
        inspected = 0
        while time.monotonic() < deadline and inspected < args.frames:
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.frame is None or node.frame_sequence == last_sequence:
                continue
            last_sequence = node.frame_sequence
            inspected += 1
            candidate_frame = node.frame.copy()
            candidate = detect(candidate_frame)
            key = (bool(candidate.get('ok')), candidate.get('corners', 0),
                   -float(candidate.get('reprojection_rms_px') or 999))
            if best is None or key > best[0]:
                best = (key, candidate, candidate_frame)
        if best is None:
            result = {"ok": False, "error": "camera_timeout"}
        else:
            _, result, frame = best
            result['frames_inspected'] = inspected
            os.makedirs(os.path.dirname(os.path.abspath(args.image)), exist_ok=True)
            if not cv2.imwrite(args.image, frame):
                result = {"ok": False, "error": "image_write_failed"}
            result["image"] = os.path.abspath(args.image)
    except Exception as exc:
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        node.destroy_node()
        rclpy.shutdown()

    os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
