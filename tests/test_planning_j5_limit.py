"""Hard J5 planning ceilings; only synthetic inputs and frozen math, no CAN."""
import ast
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'examples/piper_samples'))
import bag_pick as bag
from bag_return_path import PlacementTrace, execute_reverse_return
from eye_in_hand_toolkit.planning_limits import MAX_PLANNED_J5_DEG, require_planned_j5


@pytest.mark.parametrize('angle', [-50., 0., 49.999, 50.])
def test_planning_accepts_both_boundaries(angle):
    point = [0., 20., -40., 0., angle, 0.]
    original = point.copy()
    require_planned_j5([point])
    assert point == original
    assert MAX_PLANNED_J5_DEG == 50.
    assert bag.LIMITS_MDEG[4] == (-70000, 70000)


@pytest.mark.parametrize('angle', [-70., -50.001, 50.001, 57.423, 70.])
def test_oversized_planning_target_is_rejected_not_clipped(angle):
    point = [0., 20., -40., 0., angle, 0.]
    with pytest.raises(ValueError, match='不能超过|不能低于'):
        require_planned_j5([point])
    assert point[4] == angle


@pytest.mark.parametrize('point', [[], [0.] * 5, [0.] * 7, [float('nan')] * 6, None])
def test_invalid_joint_rows_are_not_accepted(point):
    with pytest.raises(ValueError):
        require_planned_j5([point])


@pytest.mark.parametrize('maximum', [50.001, 70., True, float('nan')])
def test_task_config_cannot_relax_the_planning_ceiling(tmp_path, maximum):
    value = json.loads(bag.CONFIG.read_text())
    value['approach_j5_max_deg'] = maximum
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='J5'):
        bag.load_config(path)


def test_missing_optional_ceiling_defaults_to_fifty_not_seventy(tmp_path):
    value = json.loads(bag.CONFIG.read_text())
    value.pop('approach_j5_max_deg')
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(value))
    assert bag.load_config(path)['approach_j5_max_deg'] == 50.


@pytest.mark.parametrize('key', ['approach_joint_deg', 'release_joint_deg', 'retreat_joint_deg'])
def test_all_transfer_landmarks_reject_j5_above_fifty(key):
    config = bag.load_config(bag.CONFIG)
    config['placement'][key][4] = 57.423
    with pytest.raises(ValueError, match='J5'):
        bag.configured_waypoints(config)


def test_observation_and_candidate_limits_cannot_bypass_the_ceiling():
    config = bag.load_config(bag.CONFIG)
    config['observe_joint_deg'][4] = 50.001
    with pytest.raises(ValueError, match='J5'):
        bag.configured_observation(config)
    targets = np.tile([0., 20., -40., 0., 50.001, 0.], (3, 1))
    with pytest.raises(RuntimeError, match='J5'):
        bag.require_approach_joint_envelope(targets, {'approach_j5_max_deg': 70.})


def test_oversized_runtime_target_is_blocked_before_accessing_a_controller():
    arm = object.__new__(bag.BagController)
    with pytest.raises(ValueError, match='J5'):
        arm.go([0., 20., -40., 0., 57.423, 0.], retry_stopped_short=False)


def test_recorded_return_cannot_replay_an_over_limit_feedback_knot():
    start = [0., 20., -40., 0., 20., 0.]
    end = [20., 30., -50., 0., 40., 0.]
    trace = PlacementTrace(start, end)
    for point in (start, [10., 25., -45., 0., 50.001, 0.], end):
        trace.record(point)
    with pytest.raises(ValueError, match='J5'):
        trace.reverse_plan()
    with pytest.raises(ValueError, match='J5'):
        execute_reverse_return(SimpleNamespace(), {'target_deg': start,
            'joint_path_deg': [end, [10., 25., -45., 0., 57.423, 0.], start]}, {})


@pytest.mark.parametrize('action', ['grasp_bag', 'grasp_bottle', 'place_only_home'])
def test_placement_solver_tightens_the_optimizer_and_selector_not_the_frozen_files(action):
    source = ROOT / 'scheduler_runner_as2w_20261019/reposition_math/placement_runtime_source.py'
    tree = ast.parse(source.read_text())
    resolver = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'PlacementResolver')
    method = next(node for node in resolver.body if isinstance(node, ast.FunctionDef) and node.name == 'solve')
    original_limits = [[-150000, 150000], [0, 180000], [-170000, 0],
                       [-100000, 100000], [-70000, 70000], [-120000, 120000]]
    kinematics = {'LIMITS_MDEG': original_limits, 'model_pose': lambda *args: np.eye(4)}
    exec('def solve_ik(target, seed, config):\n    return LIMITS_MDEG[4]\n', kinematics)
    seen = []

    class SearchStarted(Exception):
        pass

    class Selector:
        def __init__(self, model, policy, limits, ik, fk):
            self.model, self.policy, self.limits, self.ik, self.fk = model, policy, limits, ik, fk
            seen.append((limits.copy(), ik(np.eye(4), np.zeros(6)), policy.hard_joint_margin_deg))

        def plan(self, *args):
            raise SearchStarted()

    modules = {'limit_aware_placement': SimpleNamespace(TargetSelector=Selector,
                                                       Policy=lambda **kwargs: SimpleNamespace(**kwargs)),
               'offline_planar_calibration': SimpleNamespace(np=np, frozen_kinematics=lambda *args: kinematics)}
    environment = {'copy': copy, 'Path': Path, 'ROOT': ROOT, 'math_modules': lambda: modules,
                   'BAG_RELEASE_HEIGHT_OFFSET_M': .04, 'placement_heading_range': lambda model: (0., 1.)}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), environment)
    solver = SimpleNamespace(ensure_valid=lambda: None, default_mode='as2w_calibrated', max_extrapolation_m=.3,
        reference={'model': {'nominal_tcp_height_in_arm_base_m': .3, 'arm_kinematic_model': {}},
                   'kinematics_snapshot_dir': '/unused', 'placement_policy': {'hard_joint_margin_deg': 3.},
                   'basket_long_axis_in_robot_deg': 0.})
    with pytest.raises(SearchStarted):
        environment['solve'](solver, action, {'x': 0., 'y': 0., 'yaw_rad': 0.})
    assert len(seen) == 2
    assert all(bounds[4].tolist() == [-50., 50.] and optimizer_range == [-50000, 50000] and margin == 3.
               for bounds, optimizer_range, margin in seen)
    assert original_limits[4] == [-70000, 70000]
