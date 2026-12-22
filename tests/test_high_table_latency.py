"""Offline checks for the workstation detector and exact path screening."""

import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "examples/piper_samples")]
import high_table_gpu as gpu
from plan_bottle_approach import Scene


@pytest.mark.parametrize("phase", ["bottle", "bottle_near"])
@pytest.mark.parametrize(
    "fault", [None, "wrong_frame", "wrong_phase", "wrong_mask", "bad_shape"]
)
def test_rgb_is_bound_to_current_capture(monkeypatch, tmp_path, phase, fault):
    rgb = np.arange(180, dtype=np.uint8).reshape(6, 10, 3)
    source = tmp_path / "observed.npz"
    output = tmp_path / "network"
    np.savez(source, color=rgb, depth=np.ones((6, 10)))
    monkeypatch.setattr(gpu, "signature", dict)

    def peer(path, raw, check):
        check()
        with np.load(io.BytesIO(raw), allow_pickle=False) as payload:
            assert set(payload.files) == {"color", "meta"}
            np.testing.assert_array_equal(payload["color"], rgb)
            meta = json.loads(str(payload["meta"]))
        assert meta["target"] == phase
        masks = io.BytesIO()
        np.savez_compressed(
            masks, object_1=np.ones((6, 9 if fault == "bad_shape" else 10), bool)
        )
        blob = masks.getvalue()
        return {
            "stage": "vision",
            "id": "old" if fault == "wrong_frame" else meta["nonce"],
            "audit": {
                "objects": [{"mask_key": "object_1"}],
                "target_type": "other" if fault == "wrong_phase" else phase,
                "mask_sha256": ""
                if fault == "wrong_mask"
                else hashlib.sha256(blob).hexdigest(),
            },
            "masks": base64.b64encode(blob).decode(),
        }

    monkeypatch.setattr(gpu, "request", peer)
    vision = gpu.WorkstationVision("offline")
    method = vision.analyze_bottle if phase == "bottle" else vision.analyze_bottle_near
    if fault:
        with pytest.raises(RuntimeError):
            method(source, output, lambda: None)
        assert not output.exists()
    else:
        result = method(source, output, lambda: None)
        assert result["origin"] == "workstation"
        assert json.loads((output / "network.json").read_text()) == result
        with np.load(result["masks_path"]) as data:
            assert data["object_1"].all()


def test_screening_matches_full_checks_including_contacts_and_table():
    rng = np.random.default_rng(410)
    scene = Scene(
        gpu.bp.guard.CAL,
        [0.0, 0.0, 0.029],
        can_height=0.198,
        opening=0.066,
        attached_geometry={"radius_m": 0.029, "height_m": 0.194},
    )
    issues = set()
    for i in range(56):
        q = rng.uniform(
            [-135.0, 0.0, -150.0, -91.0, -68.0, -105.0],
            [135.0, 140.0, 0.0, 91.0, 68.0, 105.0],
        )
        origin = scene.transforms(q)["link7"][:3, 3]
        center = origin + rng.normal(size=3) * (0.0001, 0.045, 0.3, 1.0)[i % 4]
        axis = rng.normal(size=3)
        scene.move_attached(center, axis)
        full = scene.check(q)
        fast = scene.check_path_pose(q)
        assert full["problems"] == fast["problems"]
        assert full["camera_can_clearance_m"] == fast["camera_can_clearance_m"]
        assert fast["closest_arm_can_m"] is None
        issues.update(p.split(":")[0] for p in fast["problems"])
    assert {"can", "table"} <= issues


def test_reuse_only_moves_rigid_attached_geometry():
    cal = gpu.bp.guard.CAL
    dims = {"radius_m": 0.028, "height_m": 0.168}

    def at(center, axis):
        return Scene(
            cal,
            [*center[:2], dims["radius_m"]],
            can_center_z=center[2],
            can_axis=axis,
            can_height=dims["height_m"] + 0.004,
            attached_geometry=dims,
        )

    scene = at([0.0, 0.0, 0.5], np.array([0.0, 0.0, 1.0]))
    q = np.array([-74.42, 74.774, -75.636, -87.0, 0.28, 86.82])
    for xyz in [[0.07, -0.48, 0.35], [0.1, -0.46, 0.29], [0.3, -0.17, 0.6]]:
        axis = np.array([0.2, -0.1, 0.95])
        scene.move_attached(np.array(xyz), axis)
        other = at(xyz, axis)
        for name in ("can", "attached_can"):
            a, b = getattr(scene, name), getattr(other, name)
            np.testing.assert_allclose(a.getTranslation(), b.getTranslation())
            np.testing.assert_allclose(a.getRotation(), b.getRotation())
        assert scene.check_path_pose(q) == other.check_path_pose(q)
