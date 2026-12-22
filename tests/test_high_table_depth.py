"""Near-view fallback. All fixtures are synthetic or recorded, without arm I/O."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/piper_samples"))
import bottle_high_table_start as ht


def read(path):
    return json.loads(path.read_text())


def recorded(tag):
    for folder in (
        ROOT / "results/go2_gpu_link/jetson" / tag,
        ROOT / "results/user_samples" / f"{tag}_bottle",
    ):
        if (folder / "secondary/observed.npz").is_file():
            return folder
    pytest.skip("Missing recorded RGB-D sample " + tag)


def test_failed_two_match_run_continues_with_real_cloud(tmp_path):
    d = recorded("20261215_192053")
    ref = ht.read_frame(d / "observed.npz")
    mask = ht.read_frame(d / "network/masks.npz")["object_1"]
    ref["can_mask"] = cv2.erode(mask.astype("uint8") * 255, np.ones((5, 5), np.uint8))
    near = ht.read_frame(d / "secondary/observed.npz")
    src = read(d / "measured.json")["geometry"]
    c = ht.configuration(ht.bp.load_config(ht.bp.CONFIG), 9, return_speed=9)
    c.update(
        prepared_opening=read(d / "prepared_opening.json"),
        gpu_high_table_socket="offline",
    )
    g, dims = ht.relocate(tmp_path, src, ref, [near], near["joint_deg"], c)
    receipt = read(tmp_path / "registration.json")
    result = read(tmp_path / "secondary.json")
    assert receipt["accepted"] and receipt["sift_count"] < 12
    assert result["registration_mode"] == receipt["mode"] == "depth_cylinder"
    assert receipt["groups"][0]["body_inliers"] > 10000
    assert dims is None
    assert 2 * g["radius_m"] == pytest.approx(0.0558, abs=0.001)
    np.testing.assert_allclose(g["bottom_center_m"], [0.142, -0.572, 0.243], atol=0.002)
    np.testing.assert_allclose(np.array(result["rotation"]) @ src["axis"], g["axis"])
    assert (
        abs(np.dot(g["bottom_center_m"], g["table"]["normal"]) + g["table"]["offset"])
        < 1e-6
    )
    assert g["table"]["edge"]["guard_y_m"] >= src["table"]["edge"]["guard_y_m"]


@pytest.fixture
def plain(monkeypatch):
    # A textureless cylinder on a horizontal support, full-depth side strips.
    cam = np.eye(4)
    cam[:3, 3] = [0.0, 0.25, 0.38]
    monkeypatch.setattr(ht.bp.guard, "camera", lambda _: cam)
    frame = {
        "color": np.zeros((530, 848, 3), np.uint8),
        "joint_deg": np.zeros(6),
        "can_mask": np.full((530, 848), 255, np.uint8),
    }
    src = {
        "radius_m": 0.027,
        "depth_only_radius_m": 0.027,
        "height_m": 0.17,
        "axis": [0.0, 0.0, 1.0],
        "bottom_center_m": [0.0, 0.0, 0.18],
        "top_center_m": [0.0, 0.0, 0.35],
        "grip_center_m": [0.0, 0.0, 0.28],
        "grip_centers_m": [[0.0, 0.0, 0.28]],
        "table": {
            "normal": [0.0, 0.0, 1.0],
            "offset": -0.18,
            "edge": {"center_m": [0.0, 0.0, 0.18], "radius_m": 0.4, "guard_y_m": 0.44},
        },
    }
    config = {
        "actual_max_opening_m": 0.070,
        "bottle_opening_policy": "maximum_opening_checked_sweep",
        "bottle_capture": {"stability_gate_enabled": False},
    }
    y, x = np.mgrid[260:390:2, 80:780:4].reshape(2, -1)
    sides = (x < 265) | (x > 625)
    table = np.c_[
        x[sides] * 0.0006 - 0.26, y[sides] * 0.0006 - 0.20, np.full(sides.sum(), 0.2)
    ]
    uv = np.c_[x[sides], y[sides]]

    def cloud(kind):
        z, a = np.mgrid[0.045:0.12:40j, -1.15:1.15:64j].reshape(2, -1)
        if kind == "narrow":
            a *= 0.15
        b = np.c_[0.005 + 0.027 * np.sin(a), 0.006 + 0.027 * np.cos(a), z + 0.2]
        if kind == "flat":
            b[:, 1] = 0.029
        if kind == "missing":
            b = b[:0]
        if kind == "no_table":
            return b, np.tile([430, 275], (len(b), 1))
        return np.vstack([table, b]), np.vstack([uv, np.tile([430, 275], (len(b), 1))])

    def run(folder, kind="plain"):
        monkeypatch.setattr(
            ht.perception, "cloud_from_frame", lambda *a, **kw: cloud(kind)
        )
        return ht.relocate(folder, src, frame, [frame], frame["joint_deg"], config)

    return run, src, config


def test_no_descriptors_or_red_ink_needed(tmp_path, plain):
    run, src, _ = plain
    g, _ = run(tmp_path)
    np.testing.assert_allclose(g["bottom_center_m"], [0.005, 0.006, 0.2], atol=1e-5)
    assert src["bottom_center_m"] == [0.0, 0.0, 0.18]
    assert read(tmp_path / "registration.json")["sift_count"] == 0


@pytest.mark.parametrize("kind", ["flat", "narrow", "missing", "no_table"])
def test_no_cylinder_or_support_cannot_publish_geometry(tmp_path, plain, kind):
    with pytest.raises(RuntimeError, match="点云|瓶身|桌面|半径"):
        plain[0](tmp_path, kind)
    assert not read(tmp_path / "registration.json")["accepted"]
    assert not (tmp_path / "secondary.json").exists()


def test_insufficient_features_cannot_clear_independent_obstacles(tmp_path, plain):
    run, src, config = plain
    config["bottle_scene_obstacles"] = True
    src["surface_components"] = [{"points": [[0.0, 0.0, 0.2]]}]
    with pytest.raises(RuntimeError, match="独立凸起"):
        run(tmp_path)


@pytest.mark.parametrize("where", ["matched_points", "near_registration"])
def test_unrelated_or_conflicting_registration_never_falls_back(
    tmp_path, plain, monkeypatch, where
):
    def fail(*args, **kwargs):
        raise RuntimeError("inconsistent transform")

    monkeypatch.setattr(ht, "matched_points", lambda *args: (None, None))
    monkeypatch.setattr(ht, where, fail)
    with pytest.raises(RuntimeError, match="inconsistent transform"):
        plain[0](tmp_path)
    assert not (tmp_path / "secondary.json").exists()
    assert not (tmp_path / "registration.json").exists()


def test_recorded_large_shift_rebuilds_geometry_after_table_check(tmp_path):
    d = recorded("20261215_195854")
    ref = ht.read_frame(d / "observed.npz")
    mask = ht.read_frame(d / "network/masks.npz")["object_1"]
    ref["can_mask"] = cv2.erode(mask.astype("uint8") * 255, np.ones((5, 5), np.uint8))
    f = ht.read_frame(d / "secondary/observed.npz")
    src = read(d / "measured.json")["geometry"]
    cfg = ht.configuration(ht.bp.load_config(ht.bp.CONFIG), 9, return_speed=9)
    cfg.update(
        prepared_opening=read(d / "prepared_opening.json"),
        gpu_high_table_socket="offline",
    )
    g, _ = ht.relocate(tmp_path, src, ref, [f], f["joint_deg"], cfg)
    report = read(tmp_path / "registration.json")
    assert report["accepted"] and report["trigger"] == "translation"
    assert report["sift_shift_mm"] == pytest.approx(22.16, abs=0.03)
    assert report["groups"][0]["matched_points"] >= 12
    agreement = report["agreement"]
    assert agreement["support_mm"] == pytest.approx(19.2, abs=0.5)
    assert max(agreement["residual_shift_mm"]) < 22
    assert max(agreement["grip_error_mm"]) < 2
    assert 2 * g["radius_m"] == pytest.approx(0.0565, abs=0.001)
    assert read(tmp_path / "secondary.json")["registration_mode"] == "depth_cylinder"


@pytest.mark.parametrize("y_shift,ok", [(0.006, True), (0.0085, False)])
def test_support_corrected_sift_must_agree_with_measured_grip_band(
    tmp_path, plain, monkeypatch, y_shift, ok
):
    run, _, cfg = plain
    cfg["grasp_height_range_m"] = [0.07, 0.11]
    a = np.random.default_rng(42).normal(0, 0.02, (32, 3))
    b = a + [0.005, y_shift, 0.021]
    monkeypatch.setattr(ht, "matched_points", lambda *args: (a, b))
    with pytest.raises(ht.RegistrationShiftExceeded):
        ht.registration(a, b, jitter_groups=1)
    if ok:
        g, _ = run(tmp_path)
        # The output must use the actual support, never the failed SIFT transform.
        np.testing.assert_allclose(g["bottom_center_m"], [0.005, 0.006, 0.2], atol=1e-5)
    else:
        with pytest.raises(RuntimeError, match="点云与标签定位不一致"):
            run(tmp_path)
        assert not (tmp_path / "secondary.json").exists()
    assert read(tmp_path / "registration.json")["accepted"] is ok


def test_table_correction_never_subtracts_lateral_target_error(tmp_path, plain):
    _, src, _ = plain
    a = np.random.default_rng(13).normal(0, 0.02, (32, 3))
    b = a + [0.025, 0, 0.02]
    g = dict(
        src,
        bottom_center_m=[0.025, 0, 0.2],
        table={"normal": [0, 0, 1], "offset": -0.2},
    )
    with pytest.raises(ht.RegistrationShiftExceeded):
        ht.confirm_depth_fit(
            tmp_path, [(a, b)], src, g, np.eye(3), None, False, [0.07, 0.11]
        )


def test_over_rotation_is_not_a_recoverable_translation(tmp_path, plain, monkeypatch):
    a = np.random.default_rng(42).normal(0, 0.05, (50, 3))
    b = ht.Rotation.from_euler("z", 8, degrees=True).apply(a) + [0.005, 0.006, 0.03]
    monkeypatch.setattr(ht, "matched_points", lambda *args: (a, b))
    with pytest.raises(RuntimeError, match="跨视角变换超过") as exc:
        plain[0](tmp_path)
    assert not isinstance(exc.value, ht.RegistrationShiftExceeded)
    assert not (tmp_path / "registration.json").exists()
