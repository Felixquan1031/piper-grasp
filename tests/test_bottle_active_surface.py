"""Offline geometry, active observation, and GPU payload tests. No hardware."""

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("scripts", "src", "examples/piper_samples")]
import bottle_active_surface as active
import bottle_high_table_start as ht
import go2_gpu_host as host
import high_table_gpu as link


def frame():
    return {
        "camera_matrix": np.array([[80.0, 0, 5], [0, 80.0, 5], [0, 0, 1.0]]),
        "distortion": np.zeros(8),
        "depth": np.full((11, 11), 0.10),
        "joint_deg": np.zeros(6),
        "timestamp_s": 1.0,
        "color": np.zeros((11, 11, 3), np.uint8),
        "bottle_target_mask": np.ones((11, 11), bool),
    }


def geometry(x=0):
    return {
        "bottom_center_m": [x, 0, 0],
        "height_m": 0.17,
        "radius_m": 0.027,
        "axis": [0.0, 0.0, 1.0],
    }


def test_deproject_valid_neighbours_and_face_camera():
    f = frame()
    f["depth"][2, 2] = np.nan
    f["depth"][6, 6] = 0.0
    cloud = active.Surface.capture(f, f["bottle_target_mask"], np.eye(4))
    assert len(cloud.points) == 81 - 10
    assert np.allclose(cloud.normals, [0.0, 0.0, -1.0])
    assert np.allclose(cloud.points[:, 2], 0.1)


def test_voxel_weights_do_not_depend_on_pixel_density():
    far = active.Surface(
        np.tile([0.001, 0.001, 0.1], (50, 1)), np.tile([1.0, 0, 0], (50, 1))
    )
    near = active.Surface(
        np.array([[0.002, 0.001, 0.1], [0.02, 0, 0.1]]),
        np.array([[1.0, 0, 0], [0, 1.0, 0]]),
    )
    fused, votes = active.fuse(far, near)
    assert votes.tolist() == [2, 1]
    np.testing.assert_allclose(fused.points[0], [0.0015, 0.001, 0.1])
    near.normals[0] *= -1
    assert active.fuse(far, near)[1].tolist() == [1]


def test_next_view_flips_with_missing_contact():
    def score(sign, seen):
        return active.view_score(
            np.array([-0.24, 0, 0.1]),
            np.array([-0.22, 0.09 * sign, 0.1]),
            np.zeros(3),
            np.array([0, 1.0, 0]),
            seen,
        )

    assert score(1, [True, False]) > score(-1, [True, False])
    assert score(1, [False, True]) < score(-1, [False, True])


def test_infeasible_targets_never_used_as_observation():
    rows = [{"index": 0, "grasp_reachable": False, "pregrasp_reachable": True}]
    assert active.rank_views({}, {}, [], rows, None) == (rows, [])


def test_view_priority_preserves_goalset_fallback(monkeypatch, tmp_path):
    calls = []

    def plan(self, q, g, c, candidates, *args, **kw):
        calls.append(list(candidates))
        return {"success": len(candidates) > 1}

    monkeypatch.setattr(host.cu.CuroboClient, "plan", plan)
    client = host.ViewPreference(tmp_path)
    client.ranked_views = [{"index": 0}]
    result = client.plan(None, None, None, [2, 1], None, lambda: None, None)
    assert calls == [[2], [2, 1]] and result["success"]


def test_fusion_uses_registered_target_and_pose_once(tmp_path):
    ref, close = frame(), frame()
    ref["joint_deg"][0] = 1
    close["near_target_mask"] = ref["bottle_target_mask"]

    def camera(q):
        result = np.eye(4)
        result[0, 3] = q[0] * 0.02
        return result

    (tmp_path / "secondary.json").write_text(
        json.dumps({"rotation": np.eye(3).tolist(), "registration_mode": "sift"})
    )
    result = active.prepare_cloud(
        tmp_path, ref, close, geometry(0.02), geometry(), camera
    )
    assert result["mode"] == "fused" and result["median_mm"] < 1e-8
    with np.load(tmp_path / "surface.npz") as data:
        assert np.all(data["view_count"] == 2)
        assert abs(data["points_base_m"][:, 0].mean()) < 0.001
        np.testing.assert_array_equal(
            data["points_base_m"], close["fused_points_base_m"]
        )
    prior = {"id": "a", "rotation": np.eye(3).tolist()}
    config = {"gpu_approach_speed": 9, "bottle_transfer": {"speed_percent": 9}}
    raw = link.encode(close, geometry(), [geometry()], config, True, prior, "b")
    with np.load(io.BytesIO(raw), allow_pickle=False) as payload:
        assert json.loads(str(payload["meta"]))["pair"] == "a"
        np.testing.assert_array_equal(
            payload["fused_points_base_m"], close["fused_points_base_m"]
        )


@pytest.mark.parametrize(
    "cause", ["no_near_mask", "no_depth_support", "no_reliable_overlap"]
)
def test_missing_geometry_cannot_replace_approved_far_cloud(tmp_path, cause):
    a, b = frame(), frame()
    (tmp_path / "secondary.json").write_text(
        json.dumps(
            {"rotation": np.eye(3).tolist(), "registration_mode": "depth_cylinder"}
        )
    )
    if cause != "no_near_mask":
        b["near_target_mask"] = a["bottle_target_mask"]
        b["depth"][:] = 0.0 if cause == "no_depth_support" else 0.13
    result = active.prepare_cloud(
        tmp_path, a, b, geometry(), geometry(), lambda q: np.eye(4)
    )
    assert result["reason"] == cause
    assert "fused_points_base_m" not in b


def test_near_localize_calls_separate_detector_before_fit(tmp_path, monkeypatch):
    seen = []

    def analyze(path, output, cancel):
        seen.append(path)
        output.mkdir()
        np.savez(output / "masks.npz", latest=np.ones((11, 11), bool))
        return {"objects": [{"category": "bottle", "mask_key": "latest"}]}

    def fit(folder, g, ref, near, *args, **kwargs):
        assert "near_target_mask" in near[0] and "near_target_mask" not in ref
        return g, None

    monkeypatch.setattr(ht, "capture_scene", lambda *a: [frame()])
    monkeypatch.setattr(ht, "relocate", fit)
    monkeypatch.setattr(
        active, "prepare_cloud", lambda *a: {"mode": "fused", "voxels": 41}
    )
    arm = SimpleNamespace(cancel_check=lambda: None, event=lambda *args: None)
    config = {
        "gpu_high_table_socket": "offline",
        "bottle_active_perception": {"enabled": True, "max_extra_views": 2},
    }
    ht.localize_near(
        arm,
        {},
        tmp_path,
        geometry(),
        frame(),
        np.zeros(6),
        config,
        client=SimpleNamespace(analyze_bottle_near=analyze),
    )
    assert seen == [tmp_path / "observed.npz"]
    config["bottle_active_perception"]["enabled"] = False
    assert not active.enabled(config)


def test_ambiguous_near_image_does_not_merge_targets(tmp_path):
    client = SimpleNamespace(analyze_bottle_near=lambda *a, **kw: {"objects": [{}, {}]})
    with pytest.raises(RuntimeError, match="多个目标"):
        active.segment_near(client, tmp_path, [frame()], lambda: None)
