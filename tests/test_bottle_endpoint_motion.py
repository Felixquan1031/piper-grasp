"""Bottle approach execution keeps all six joints on one shared time base."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'examples/piper_samples')]
import bottle_pick as bottle


def geometry():
    return {'bottom_center_m': [.4, 0, 0], 'axis': [0., 0., 1.],
            'height_m': .17, 'radius_m': .028, 'table': {}}


def endpoint_config():
    return {**bottle.load_config(bottle.CONFIG), 'bottle_motion_profile': 'endpoint'}


def test_endpoint_approach_has_direct_route_and_coordinated_execution(monkeypatch):
    class Scene:
        def __init__(self, *args, **kwargs):
            pass

        def check(self, *args, **kwargs):
            return {'problems': []}

    monkeypatch.setattr(bottle, 'Scene', Scene)
    monkeypatch.setattr(bottle, 'finger_table_clearance',
                        lambda scene, q, table: .019
                        if q[1] > 60 and q[2] < -45 else .1)
    start = np.array([0., 0., -50., 0., 38., 0.])
    pre = np.array([3., 66., -22., 0., -54., -2.])
    route = bottle.plan_approach_waypoints(start, pre, pre + [0, 10, -5, 0, -5, 0],
                                            geometry(), endpoint_config())
    assert [row['name'] for row in route['waypoints']] == ['pregrasp', 'grasp']
    assert all(row['execution_profile'] == 'fixed_time_synchronized'
               for row in route['waypoints'])
    assert route['motion_checks'] == 'endpoint_only'
    assert route['clock_policy'] == 'monotonic_wall_time'
    assert route['joint_progress'] == 'shared_quintic_clock'
    assert route['grasp_path_check'] == 'synchronized_joint_interpolation'
    assert route['async_corner_mode'] == 'coordinated_joint_path'
    assert route['grasp_joint_path_checked']
    assert not route['grasp_async_envelope_checked']


def test_endpoint_approach_streams_before_final_endpoint_ack(monkeypatch, tmp_path):
    monkeypatch.setattr(bottle, 'robot_collision', lambda *args, **kwargs: None)
    monkeypatch.setattr(bottle, 'finger_table_clearance', lambda *args: .1)

    class Scene:
        def __init__(self, *args, **kwargs):
            pass

        def check(self, *args, **kwargs):
            return {'problems': []}

    monkeypatch.setattr(bottle, 'Scene', Scene)
    streamed = []
    def stream(arm, target, holding):
        streamed.append((np.asarray(target, float).copy(), holding))
    monkeypatch.setattr(bottle, 'stream_bottle_approach', stream)
    current = np.zeros(6)
    commands = []

    def state(**kwargs):
        return {'joints_mdeg': np.rint(current * 1000).astype(int).tolist(),
                'timestamps': [1., 1., 1.]}

    def go(target, holding=None, *, retry_stopped_short=True):
        current[:] = target
        commands.append(np.asarray(target, float).copy())

    def move_endpoint(arm, target, holding=None):
        current[:] = target
        commands.append(np.asarray(target, float).copy())
        return current.copy()

    monkeypatch.setattr(bottle, 'move_bottle_approach', move_endpoint)

    arm = SimpleNamespace(run=tmp_path, approach_opening=84.4,
                          bottle_motion_profile='endpoint', pose_guard=None,
                          bottle_motion_checks='continuous',
                          motion_guard=None, cancel_check=lambda: None,
                          event=lambda *args, **kwargs: None, state=state, go=go)
    target = np.array([3., 30., -70., 0., -10., 2.])
    bottle.approach_bottle(arm, {}, current.copy(), target, geometry(), .07, 'pregrasp')
    assert len(streamed) == 1
    np.testing.assert_allclose(streamed[0][0], target)
    assert streamed[0][1] == 84.4
    assert len(commands) == 1  # The endpoint is only a small final acknowledgement.
    np.testing.assert_allclose(commands[0], target)
    report = json.loads((tmp_path / 'pregrasp_motion.json').read_text())
    assert report['execution_profile'] == 'feedback_synchronized'
    assert report['feedback_synchronized'] is True


@pytest.mark.parametrize('clearance,should_stop', [(.0387, False), (.0234, True)])
def test_runtime_clearance_tolerance_only_stops_clear_deviation(monkeypatch, tmp_path,
                                                                clearance, should_stop):
    monkeypatch.setattr(bottle, 'robot_collision', lambda *args, **kwargs: None)
    monkeypatch.setattr(bottle, 'finger_table_clearance',
                        lambda scene, q, table: float(np.asarray(q)[0]))

    class Scene:
        def __init__(self, *args, **kwargs):
            pass

        def check(self, *args, **kwargs):
            return {'problems': []}

    monkeypatch.setattr(bottle, 'Scene', Scene)
    current = np.zeros(6)

    def move_endpoint(arm, target, holding=None):
        measured = np.array([clearance, 0., 0., 0., 0., 0.])
        arm.motion_guard(measured)
        current[:] = target
        return current.copy()

    monkeypatch.setattr(bottle, 'move_bottle_approach', move_endpoint)
    monkeypatch.setattr(bottle, 'stream_bottle_approach', move_endpoint)
    arm = SimpleNamespace(run=tmp_path, approach_opening=84.4,
                          bottle_motion_profile='endpoint',
                          bottle_motion_checks='continuous',
                          bottle_planning_clearance_m=.040,
                          bottle_runtime_clearance_m=.035,
                          pose_guard=None, motion_guard=None,
                          cancel_check=lambda: None,
                          event=lambda *args, **kwargs: None,
                          state=lambda **kwargs: {
                              'joints_mdeg': np.rint(current * 1000).astype(int).tolist()})
    target = np.array([5., 0., 0., 0., 0., 0.])
    if should_stop:
        with pytest.raises(RuntimeError, match='运行硬停下限'):
            bottle.approach_bottle(arm, {}, current.copy(), target, geometry(), .07, 'pregrasp')
    else:
        bottle.approach_bottle(arm, {}, current.copy(), target, geometry(), .07, 'pregrasp')


def test_endpoint_lift_has_one_controller_target(monkeypatch):
    target = np.array([10., 20., -20., 1., -10., 1.])
    monkeypatch.setattr(bottle, 'model_pose', lambda *args: np.eye(4))
    monkeypatch.setattr(bottle, 'solve_ik', lambda *args: target.copy())
    monkeypatch.setattr(bottle, 'robot_collision', lambda *args, **kwargs: None)
    monkeypatch.setattr(bottle, 'attached_bottle_table_clearance',
                        lambda q, *args: .001 + q[0] * .004)
    route = bottle.plan_guarded_lift(np.zeros(6), geometry(), endpoint_config())
    assert [row['name'] for row in route['waypoints']] == ['endpoint_lift']
    assert route['joint_progress'] == 'controller_movej_endpoint'
    assert route['waypoints'][0]['joint_deg'] == target.tolist()
