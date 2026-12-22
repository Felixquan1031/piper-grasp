"""gbag2 offline checks; no camera, CAN connection, or physical actuation."""
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / 'examples/piper_samples'
sys.path.insert(0, str(SAMPLES))


def test_gbag2_cli_uses_exact_new_image_two_pose_and_does_not_home_in_check_mode():
    result = subprocess.run(
        [str(ROOT / 'gbag2'), '--check-waypoints'],
        cwd=ROOT, text=True, capture_output=True, timeout=30, check=True)
    report = json.loads(result.stdout)
    assert report['status'] == 'endpoints_clear'
    assert report['waypoints'][0]['joint_deg'] == [
        -149.0, 63.885, -107.544, 0.0, 0.0, 0.0]
    assert report['waypoints'][1]['joint_deg'] == [
        -157.087, 101.462, -82.93, 14.432, 36.667, -3.291]
    assert report['waypoints'][1]['source_joint_rad'] == [
        -2.741685, 1.770846, -1.447402, 0.251886, 0.63996, -0.057439]
    assert report['order'] == [
        'grasp', 'lift', 'image_1', 'image_2', 'open', 'up0']
    assert '自动执行 up0' not in result.stdout


def test_gbag2_geometry_worker_starts_with_its_target_policy():
    from gbag2_geometry_worker import GeometryWorker
    worker = GeometryWorker()
    try:
        assert worker.process.is_alive()
    finally:
        worker.close()


def test_image_two_feedback_uses_the_requested_arrival_tolerance_only_for_j1():
    import pytest
    import gbag2
    gbag2.check_boundary_feedback([-158587, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        gbag2.check_boundary_feedback([-158588, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        gbag2.check_boundary_feedback([-157087, -301, 0, 0, 0, 0])


def test_top_clipped_handle_keeps_only_interior_material():
    import numpy as np
    import gbag2
    bag = np.ones((80, 100), dtype=bool)
    handle = np.zeros_like(bag)
    handle[:60, 30:50] = True
    part = {'kind': 'handle_material', 'mask_key': 'handle',
            'mask_score': .99, 'score': .8, 'bbox': [28, 0, 52, 62]}
    kept = gbag2.material_mask(part, {'handle': handle}, bag)
    assert not kept[:gbag2.TOP_EDGE_EXCLUSION_PX].any()
    assert kept[gbag2.TOP_EDGE_EXCLUSION_PX:].any()


def test_every_gbag2_arm_phase_is_fixed_at_25_percent(tmp_path):
    import threading
    import gbag2
    from common import NoCamera
    config = gbag2.load_config(gbag2.CONFIG)
    assert {config[key] for key in gbag2._ARM_SPEED_KEYS} == {25}
    arm = gbag2.BagController(NoCamera(), threading.Event(), tmp_path,
                              3, config=config)
    assert arm.speed == 25
    arm.speed = 17
    assert arm.speed == 25


def test_gbag2_ranks_straight_handle_leg_before_clipped_crown(monkeypatch):
    import gbag2

    crown = {'pixel': [50, 4], 'visible_strap_width_m': .020,
             'surface_rms_mm': .5}
    leg = {'pixel': [55, 41], 'visible_strap_width_m': .020,
           'surface_rms_mm': .5}
    geometry = {'mask_key': 'handle', **crown,
                'grasp_candidates': [crown, leg]}
    monkeypatch.setattr(
        gbag2, '_STANDARD_MEASURE_HANDLE',
        lambda frame, network, masks, pixel, config: (geometry, 'bag-mask'))
    network = {'objects': [{'parts': [{
        'mask_key': 'handle', 'bbox': [20, 0, 80, 100]}]}]}

    ranked, bagmask = gbag2.measure_handle(
        None, network, None, None, {})

    assert bagmask == 'bag-mask'
    assert ranked['pixel'] == [55, 41]
    assert ranked['grasp_candidates'][0]['path_rank'] == 0
    assert len(ranked['grasp_candidates']) == 2
    assert not ranked['candidate_ranking']['top_arc_rejected']


def test_gbag2_flexible_strap_may_slide_on_gripper_palm_only_during_contact():
    import gbag2

    assert gbag2.soft_handle_contact('link7', True)
    assert gbag2.soft_handle_contact('gripper_base', True)
    assert not gbag2.soft_handle_contact('gripper_base', False)
    assert not gbag2.soft_handle_contact('link6', True)


def test_transfer_path_uses_checked_clearance_waypoint_when_direct_path_fails():
    import numpy as np
    import gbag2

    start = np.zeros(6)
    target = np.ones(6)

    class Scene:
        def __init__(self):
            self.paths = []
            self.checks = []

        def check(self, q, opening, **kwargs):
            self.checks.append(np.asarray(q).tolist())

        def path(self, a, b, opening, cancel, **kwargs):
            cancel()
            a, b = np.asarray(a), np.asarray(b)
            self.paths.append((a.tolist(), b.tolist()))
            if np.allclose(a, start) and np.allclose(b, target):
                raise RuntimeError('direct blocked')

    scene = Scene()
    waypoints, report = gbag2.plan_transfer_path(
        scene, start, target, lambda: None, search_budget_s=2)

    assert waypoints == [[-89.68, 88.003, -114.674,
                          46.067, 9.942, -40.208]]
    assert report['method'] == 'one_bend_clearance_search'
    assert report['direct_error'] == 'direct blocked'
    assert len(scene.paths) == 3
