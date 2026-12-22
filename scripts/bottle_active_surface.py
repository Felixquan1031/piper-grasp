"""Measured PiPER RGB-D surfaces and active selection of an existing pregrasp.

Adapted from go2-piper-mobile-manipulation/experiments/active_grasp/surface.py
(090e40c3). All transforms are optical camera -> arm base, in metres. No SDK.
"""

import json
from dataclasses import dataclass

import cv2
import numpy as np
from grasp_ipc import write_json
from scipy.spatial import cKDTree

VOXEL = 0.003


def enabled(config):
    settings = config.get("bottle_active_perception", {})
    return bool(settings.get("enabled") and settings.get("max_extra_views", 0) > 0)


def segment_near(client, folder, frames, cancel):
    """Segment the measured visible portion once per stationary viewpoint."""
    result = client.analyze_bottle_near(
        folder / "observed.npz", folder / "network", cancel=cancel
    )
    objects = result["objects"]
    if not objects:
        # An empty result is not a negative depth observation.
        return False
    if len(objects) != 1 or objects[0]["category"] != "bottle":
        raise RuntimeError("近景有多个目标或目标不明确，不能合并瓶身")
    with np.load(folder / "network/masks.npz", allow_pickle=False) as data:
        mask = data[objects[0]["mask_key"]].astype(bool)
    if mask.shape != frames[-1]["depth"].shape:
        raise ValueError("近景掩膜与深度图尺寸不同")
    if not mask.any():
        return False
    for frame in frames:
        frame["near_target_mask"] = mask
    return True


def inside(points, geometry):
    """Limit only the grasp proposal cloud. Never crop the collision scene."""
    offset = points - geometry["bottom_center_m"]
    axis = np.asarray(geometry["axis"])
    height = offset @ axis
    radial = np.linalg.norm(offset - height[:, None] * axis, axis=1)
    return (
        (height > 0.002)
        & (height < geometry["height_m"] + VOXEL)
        & (radial < geometry["radius_m"] + 2 * VOXEL)
    )


@dataclass
class Surface:
    points: np.ndarray
    normals: np.ndarray

    @classmethod
    def capture(cls, frame, mask, camera):
        depth = frame["depth"]
        valid = mask & np.isfinite(depth) & (depth > 0.04) & (depth < 1.5)
        y, x = np.nonzero(valid)
        xyz = np.zeros((*depth.shape, 3), float)
        if len(x):
            rays = cv2.undistortPoints(
                np.column_stack([x, y]).astype(float)[:, None],
                frame["camera_matrix"],
                frame["distortion"],
            ).reshape(-1, 2)
            xyz[y, x] = np.c_[rays, np.ones(len(x))] * depth[y, x, None]
        # Exclude silhouette edges and depth jumps from the normal estimate.
        y, x = np.nonzero(
            cv2.erode(
                valid.astype("uint8"),
                cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        )
        u, v = xyz[y, x + 1] - xyz[y, x - 1], xyz[y + 1, x] - xyz[y - 1, x]
        normals = np.cross(u, v)
        length = np.linalg.norm(normals, axis=1)
        good = (
            (length > 1.0e-10)
            & (np.linalg.norm(u, axis=1) < 0.018)
            & (np.linalg.norm(v, axis=1) < 0.018)
        )
        p = xyz[y, x][good]
        n = normals[good] / length[good, None]
        n[(n * p).sum(axis=1) > 0] *= -1
        return cls(p @ camera[:3, :3].T + camera[:3, 3], n @ camera[:3, :3].T)

    def restrict(self, geometry):
        use = inside(self.points, geometry)
        return Surface(self.points[use], self.normals[use])

    def voxels(self):
        keys, ids = np.unique(
            np.floor(self.points / VOXEL).astype(np.int32), axis=0, return_inverse=True
        )
        ids = ids.reshape(-1)
        counts = np.bincount(ids)

        def average(data):
            return np.column_stack(
                [np.bincount(ids, weights=x) / counts for x in data.T]
            )

        normals = average(self.normals)
        length = np.linalg.norm(normals, axis=1)
        keep = length > 0.40
        return keys[keep], Surface(
            average(self.points)[keep], normals[keep] / length[keep, None]
        )


def fuse(far, near):
    """Each camera gets one vote per occupied voxel, regardless of range."""
    keys_a, a = far.voxels()
    keys_b, b = near.voxels()
    _, ids = np.unique(np.vstack((keys_a, keys_b)), axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    counts = np.bincount(ids)

    def combine(one, two):
        data = np.vstack((one, two))
        return np.column_stack([np.bincount(ids, weights=x) / counts for x in data.T])

    normals = combine(a.normals, b.normals)
    length = np.linalg.norm(normals, axis=1)
    keep = length > 0.40
    return Surface(
        combine(a.points, b.points)[keep], normals[keep] / length[keep, None]
    ), counts[keep]


def prepare_cloud(folder, ref, near, old, geometry, camera):
    """Register only the bottle. Use exactly the rotation accepted by relocate."""
    report = {"mode": "registered_far", "voxel_mm": VOXEL * 1000}

    def finish(reason):
        report["reason"] = reason
        write_json(folder / "fusion.json", report)
        return report

    if "near_target_mask" not in near:
        return finish("no_near_mask")
    reg = json.loads((folder / "secondary.json").read_text())
    rotation = np.asarray(reg["rotation"])
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = geometry["bottom_center_m"] - rotation @ old["bottom_center_m"]
    far = Surface.capture(
        ref, ref["bottle_target_mask"], transform @ camera(ref["joint_deg"])
    )
    close = Surface.capture(near, near["near_target_mask"], camera(near["joint_deg"]))
    far, close = far.restrict(geometry), close.restrict(geometry)
    report.update(
        registration=reg["registration_mode"],
        far_points=len(far.points),
        near_points=len(close.points),
        target_transform=transform.tolist(),
    )
    if not len(far.points) or not len(close.points):
        return finish("no_depth_support")
    # If support is disjoint, retain the existing registered-far planner.
    # This metric never authorizes movement or invalidates an obstacle.
    distances = cKDTree(far.points).query(close.points)[0]
    report.update(
        median_mm=float(np.median(distances) * 1000),
        within_voxel=float(np.mean(distances <= VOXEL)),
    )
    if np.median(distances) > 2 * VOXEL:
        return finish("no_reliable_overlap")
    model, support = fuse(far, close)
    report.update(voxels=len(model.points), shared_voxels=int(np.sum(support == 2)))
    if not report["shared_voxels"]:
        return finish("no_shared_voxel")
    cloud = model.points.astype(np.float32)
    np.savez_compressed(
        folder / "surface.npz",
        points_base_m=cloud,
        normals_base=model.normals.astype(np.float32),
        view_count=support,
    )
    near["fused_points_base_m"] = cloud
    report.update(mode="fused", point_count=len(cloud))
    return finish("registered_rgbd")


def view_score(previous, eye, center, side, seen):
    """Score directions in the real base. Prefer the missing jaw contact."""
    a, b = previous - center, eye - center
    a, b = a / max(np.linalg.norm(a), 1.0e-9), b / max(np.linalg.norm(b), 1.0e-9)
    novelty = 1.0 - np.clip(a @ b, -1.0, 1.0)
    facing = np.maximum(np.array([-side @ b, side @ b]), 0.0)
    need = float(np.max(facing / (1.0 + np.asarray(seen))))
    return float(novelty + 0.40 * need - 0.12 * np.linalg.norm(eye - previous))


def rank_views(frame, geometry, candidates, endpoints, camera):
    """Next best view from GraspGenX poses with reachable cuRobo endpoints.

    Score observations before path search. This function never produces a
    joint command, removes an IK solution, or certifies a path.
    """
    reachable = [
        r for r in endpoints if r["grasp_reachable"] and r["pregrasp_reachable"]
    ]
    if not reachable:
        return endpoints, []
    old = camera(frame["joint_deg"])
    surface = Surface.capture(frame, frame["bottle_target_mask"], old).restrict(
        geometry
    )
    if not len(surface.points):
        return endpoints, []
    tree = cKDTree(surface.points)
    bottom = np.asarray(geometry["bottom_center_m"])
    axis = np.asarray(geometry["axis"])
    radius = geometry["radius_m"]
    height = geometry["height_m"]
    rows = []
    for row in reachable:
        candidate = candidates[row["index"]]
        center = bottom + axis * candidate["grasp_location"]["height_m"]
        jaw = candidate["T_base_flange"][:3, 1]
        side = jaw - axis * (axis @ jaw)
        side /= max(np.linalg.norm(side), 1.0e-9)
        contact = center + np.array([[-radius], [radius]]) * side
        distance, index = tree.query(contact)
        alignment = (surface.normals[index] @ side) * [-1.0, 1.0]
        seen = (distance <= 2 * VOXEL) & (alignment > 0)
        pose = camera(row["pregrasp_deg"])
        score = view_score(old[:3, 3], pose[:3, 3], center, side, seen)
        # Score both the grip band and its table support using calibrated
        # optics. An upside-down view puts the table outside the measured ROI.
        landmarks = np.vstack(
            [
                bottom,
                bottom + height * axis,
                contact,
                bottom + np.array([[0.25], [0.72]]) * height * axis,
            ]
        )
        local = (landmarks - pose[:3, 3]) @ pose[:3, :3]
        uv = cv2.projectPoints(
            local, np.zeros(3), np.zeros(3), frame["camera_matrix"], frame["distortion"]
        )[0].reshape(-1, 2)
        h, w = frame["depth"].shape
        visible = (
            (local[:, 2] > 0.04)
            & (local[:, 2] < 1.5)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < w)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < h)
        )
        upright = bool(uv[0, 1] > uv[1, 1])
        coverage = float(visible.mean())
        score += coverage - float(not upright)
        rows.append(
            {
                "index": row["index"],
                "proposal": candidate["proposal"],
                "eye_m": pose[:3, 3].tolist(),
                "visible_contacts": seen.tolist(),
                "expected_coverage": coverage,
                "upright": upright,
                "score": score,
            }
        )
    # Stable sort preserves grasp quality order on ties.
    rows.sort(key=lambda r: -r["score"])
    order = {r["index"]: i for i, r in enumerate(rows)}
    return sorted(endpoints, key=lambda r: order.get(r["index"], len(order))), rows
