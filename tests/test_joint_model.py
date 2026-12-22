import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from eye_in_hand_toolkit import joint_model as jm
from eye_in_hand_toolkit.transforms import pose_xyz_deg_to_transform, invert_transform


def test_fk_matches_installed_sdk_away_from_euler_singularities():
    sdk = pytest.importorskip("piper_sdk")
    joints = np.array([[5, 25, -30, 12, -20, 17], [-10, 50, -80, -15, 30, 40]])
    for offset in (0, 1):
        expected = []
        for q in joints:
            p = np.array(sdk.C_PiperForwardKinematics(offset).CalFK(np.radians(q))[-1])
            p[:3] /= 1000
            expected.append(pose_xyz_deg_to_transform(p))
        assert np.allclose(jm.forward_kinematics(joints, np.zeros(6), offset), expected, atol=1e-10)


def test_joint_model_fit_recovers_synthetic_offsets_and_unseen_poses():
    rng = np.random.default_rng(81)
    q = rng.uniform([-30, 5, -65, -40, -35, -60], [30, 55, -5, 40, 35, 60], (27, 6))
    offsets = [0, 20, -3, -.5, 24, 0]
    x = pose_xyz_deg_to_transform([-.05, .03, .06, 10, -15, 120])
    y = pose_xyz_deg_to_transform([.3, .1, .2, 50, 20, 100])
    g = jm.forward_kinematics(q, offsets)
    c = np.array([invert_transform(x) @ invert_transform(t) @ y for t in g])
    train = np.arange(27) % 3 != 0
    model, estimated_x, _ = jm.fit_model(q, c, train)
    assert np.allclose(model["joint_zero_offsets_deg"], offsets, atol=1e-5)
    assert np.allclose(estimated_x, x, atol=1e-6)
    assert jm.passes(jm.score_model(q[~train], c[~train], model, estimated_x))


def test_validation_requires_independent_multiaxis_data(monkeypatch, tmp_path):
    model = {"kind": jm.MODEL_KIND, "dh_is_offset": 0, "joint_zero_offsets_deg": [0, 20, -3, -.5, 24, 0]}
    q = np.tile([0, 25, -30, 0, 10, 0], (7, 1)).astype(float)
    q[:, 0] = np.linspace(-15, 15, 7)
    x = pose_xyz_deg_to_transform([-.05, .03, .06, 10, -15, 120])
    y = pose_xyz_deg_to_transform([.3, .1, .2, 50, 20, 100])
    c = np.array([invert_transform(x) @ invert_transform(t) @ y for t in jm.model_pose(q, model)])
    calibration = {"robot_model": model, "T_gripper_camera": x.tolist(), "T_base_target_train": y.tolist(), "camera_matrix": np.eye(3).tolist(), "distortion": [0]*5,
                   "board": {}, "source_image_hashes": ["source"], "fitting_passed": True}
    monkeypatch.setattr(jm, "observations", lambda *args: (q, c, [str(i) for i in range(7)], [.1]*7))
    r = jm.evaluate_session(tmp_path, calibration)
    assert not r["accepted"] and not r["multi_axis_motion"]
    q[:, 3] = [0, 10, -10, 15, -15, 5, 12]
    c[:] = [invert_transform(x) @ invert_transform(t) @ y for t in jm.model_pose(q, model)]
    assert jm.evaluate_session(tmp_path, calibration)["accepted"]
    y_shifted = y.copy()
    y_shifted[0, 3] += .006
    c[:] = [invert_transform(x) @ invert_transform(t) @ y_shifted for t in jm.model_pose(q, model)]
    shifted = jm.evaluate_session(tmp_path, calibration)
    assert jm.passes(shifted) and not shifted["absolute_reference_passed"] and not shifted["accepted"]
    calibration["source_image_hashes"] = ["0"]
    with pytest.raises(ValueError, match="相同图像"):
        jm.evaluate_session(tmp_path, calibration)


def test_corrected_model_cannot_execute_cartesian_pick(tmp_path):
    from types import SimpleNamespace
    import yaml
    from eye_in_hand_toolkit.cli import cmd_pick
    cfg, cal = tmp_path / "config.yaml", tmp_path / "cal.yaml"
    cfg.write_text("{}")
    cal.write_text(yaml.safe_dump({"accepted": True, "robot_model": {"kind": jm.MODEL_KIND}}))
    with pytest.raises(ValueError, match="拒绝自动抓放"):
        cmd_pick(SimpleNamespace(config=cfg, calibration=cal, execute=True))
