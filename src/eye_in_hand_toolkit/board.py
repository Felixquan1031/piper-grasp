"""ChArUco board creation and pose estimation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int = 12
    squares_y: int = 9
    square_length_m: float = 0.015
    marker_length_m: float = 0.011
    dictionary: str = "DICT_4X4_100"
    min_charuco_corners: int = 20


def make_dictionary(name: str):
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"OpenCV 不支持 ArUco 字典 {name}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def make_board(spec: BoardSpec):
    dictionary = make_dictionary(spec.dictionary)
    if hasattr(cv2.aruco, "CharucoBoard"):
        try:
            return cv2.aruco.CharucoBoard(
                (spec.squares_x, spec.squares_y),
                spec.square_length_m,
                spec.marker_length_m,
                dictionary,
            )
        except TypeError:
            pass
    return cv2.aruco.CharucoBoard_create(
        spec.squares_x,
        spec.squares_y,
        spec.square_length_m,
        spec.marker_length_m,
        dictionary,
    )


def draw_board(spec: BoardSpec, output: Path, dpi: int = 300) -> tuple[int, int]:
    """Generate a board PNG at physical size; caller must print at 100% scale."""
    board = make_board(spec)
    width_m = spec.squares_x * spec.square_length_m
    height_m = spec.squares_y * spec.square_length_m
    width_px = round(width_m / 0.0254 * dpi)
    height_px = round(height_m / 0.0254 * dpi)
    size = (width_px, height_px)
    if hasattr(board, "generateImage"):
        image = board.generateImage(size, marginSize=0, borderBits=1)
    else:
        image = board.draw(size, marginSize=0, borderBits=1)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(output, dpi=(dpi, dpi))
    return size


def _board_corners(board) -> np.ndarray:
    corners = (board.getChessboardCorners() if hasattr(board, "getChessboardCorners")
               else board.chessboardCorners)
    return np.asarray(corners, dtype=np.float32)


def detect_charuco_points(
    image_bgr: np.ndarray,
    spec: BoardSpec,
    camera_matrix: np.ndarray | None = None,
    distortion: np.ndarray | None = None,
) -> dict | None:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    dictionary = make_dictionary(spec.dictionary)
    board = make_board(spec)
    marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
    if marker_ids is None or len(marker_ids) < 2:
        return None
    kwargs = {}
    if camera_matrix is not None:
        kwargs["cameraMatrix"] = np.asarray(camera_matrix, np.float64)
        kwargs["distCoeffs"] = np.asarray(
            np.zeros(5) if distortion is None else distortion, np.float64
        )
    count, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners, marker_ids, gray, board, **kwargs
    )
    if charuco_ids is None or int(count) < spec.min_charuco_corners:
        return None
    object_points = _board_corners(board)[charuco_ids.reshape(-1)]
    image_points = charuco_corners.reshape(-1, 2)
    return {
        "object_points": object_points,
        "image_points": image_points,
        "corner_count": int(count),
        "marker_corners": marker_corners,
        "marker_ids": marker_ids,
        "charuco_corners": charuco_corners,
        "charuco_ids": charuco_ids,
    }


def detect_charuco(
    image_bgr: np.ndarray,
    spec: BoardSpec,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> dict | None:
    points = detect_charuco_points(
        image_bgr, spec, camera_matrix=camera_matrix, distortion=distortion
    )
    if points is None:
        return None
    object_points = points["object_points"]
    image_points = points["image_points"]
    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        np.asarray(camera_matrix, np.float64),
        np.asarray(distortion, np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    projected, _ = cv2.projectPoints(
        object_points, rvec, tvec, camera_matrix, distortion
    )
    errors = np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)
    return {
        **points,
        "T_camera_target": np.block([
            [rotation, tvec.reshape(3, 1)],
            [np.zeros((1, 3)), np.ones((1, 1))],
        ]),
        "reprojection_rms_px": float(np.sqrt(np.mean(errors**2))),
    }


def draw_detection(image: np.ndarray, detection: dict | None) -> np.ndarray:
    shown = image.copy()
    if detection is None:
        return shown
    # OpenCV's helpers print every ID, which obscures this dense 12x9 board.
    for corners in detection["marker_corners"]:
        polygon = np.rint(corners.reshape(-1, 2)).astype(np.int32)
        cv2.polylines(shown, [polygon], True, (0, 220, 0), 1, cv2.LINE_AA)
    for point in detection["charuco_corners"].reshape(-1, 2):
        cv2.circle(shown, tuple(np.rint(point).astype(int)), 2, (0, 0, 255), -1,
                   cv2.LINE_AA)
    return shown
