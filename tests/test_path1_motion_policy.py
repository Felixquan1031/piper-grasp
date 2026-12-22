"""Path1 precision exemption on virtual joints; never opens robot hardware."""
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples/piper_samples'))
import common
import bag_return_path as returning
from eye_in_hand_toolkit.grasp_tasks import completed_grasp_home, placement_return_completed


@pytest.fixture
def endpoint(monkeypatch, tmp_path):
    start = np.array([10., 20., -40., 0., 10., 0.])
    target = np.array([20., 30., -50., 0., 20., 0.])
    clock = SimpleNamespace(time=0., q=start.copy(), target=target.copy(),
                            offset=np.array([.8, .8, -.8, 0., .8, 0.]),
                            delay=0., frozen=False, commands=[], events=[], failure=None)
    monkeypatch.setattr(common.time, 'monotonic', lambda: clock.time)
    monkeypatch.setattr(common.time, 'time', lambda: 100. + clock.time)
    arm = common.Controller(common.NoCamera(), threading.Event(), tmp_path)

    def command(*values):
        clock.commands.append(list(values))
        clock.target = np.asarray(values) / 1000

    def state(**kwargs):
        arm.cancel_check()
        if clock.failure is not None:
            raise clock.failure
        joints = np.rint(clock.q * 1000).astype(int).tolist()
        arm.check_feedback_targets(joints)
        return {'joints_mdeg': joints, 'timestamps': [100. + clock.time] * 3,
                'motion_status': 1}

    def wait(seconds):
        clock.time += seconds
        if not clock.frozen and clock.time >= clock.delay:
            clock.q += np.clip(clock.target - clock.offset - clock.q, -20 * seconds, 20 * seconds)

    arm.robot = SimpleNamespace(MotionCtrl_2=lambda *args: None, JointCtrl=command)
    arm.state, arm.wait = state, wait
    arm.event = lambda phase, message, **kwargs: clock.events.append((phase, kwargs))
    return arm, clock, target


def test_path1_accepts_stopped_short_without_retries_and_restores_normal_precision(endpoint, tmp_path):
    arm, clock, target = endpoint
    with common.path1_motion_policy(arm):
        arm.go(target, retry_stopped_short=True)
    assert len(clock.commands) == 1
    assert max(abs(clock.q - target)) == pytest.approx(.8)
    assert clock.events[-1][1]['position_accuracy_checked'] is False
    assert clock.events[-1][1]['endpoint_retry_enabled'] is False
    assert arm.endpoint_position_check is True
    with pytest.raises(RuntimeError, match='关节到位超时'):
        arm.go(target, retry_stopped_short=False)
    assert json.loads((tmp_path / 'joint_motion_failure.json').read_text())['position_accuracy_checked'] is True


def test_path1_does_not_finish_before_delayed_motion_has_started(endpoint):
    arm, clock, target = endpoint
    clock.delay = .8
    with common.path1_motion_policy(arm):
        arm.go(target, retry_stopped_short=False)
    assert clock.time >= 1.5
    assert max(abs(clock.q - target)) == pytest.approx(.8)


def test_ignored_path1_command_cannot_silently_skip_the_waypoint(endpoint):
    arm, clock, target = endpoint
    clock.frozen = True
    with pytest.raises(RuntimeError, match='路径1运动未完成'):
        with common.path1_motion_policy(arm):
            arm.go(target, retry_stopped_short=False)
    assert len(clock.commands) == 1
    assert not any(phase == 'arrived' for phase, _ in clock.events)
    assert arm.endpoint_position_check is True and not arm.endpoint_motion_active


def test_noop_or_already_streamed_path1_can_finish_without_another_move(endpoint):
    arm, clock, target = endpoint
    clock.frozen = True
    with common.path1_motion_policy(arm, motion_started=True):
        arm.go(target, retry_stopped_short=False)
    assert clock.time >= .4
    assert clock.events[-1][1]['position_accuracy_checked'] is False


@pytest.mark.parametrize('failure', [RuntimeError('driver fault'), ValueError('stale CAN'), common.StopRequested('stop')])
def test_path1_still_propagates_health_and_stop_failures(endpoint, failure):
    arm, clock, target = endpoint
    clock.failure = failure
    with pytest.raises(type(failure), match=str(failure)):
        with common.path1_motion_policy(arm):
            arm.go(target, retry_stopped_short=False)
    assert not clock.commands
    assert arm.endpoint_position_check is True


def test_relaxed_trace_returns_to_actual_departure_without_a_nominal_path1_tail(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(returning.time, 'monotonic', lambda: clock[0])
    nominal = np.array([10., 20., -40., 0., 10., 0.])
    actual = nominal + [2., 2., -2., 0., 2., 0.]
    release = np.array([30., 40., -60., 0., 20., 0.])
    trace = returning.PlacementTrace(nominal, release, check_path1_position=False)
    for point in (actual, (actual + release) / 2, release):
        trace.record(point)
        clock[0] += .1
    plan = trace.reverse_plan()
    assert plan['target_deg'] == actual.tolist()
    assert plan['joint_path_deg'][-1] == actual.tolist()
    assert plan['nominal_path1_deg'] == nominal.tolist()
    assert plan['path1_position_accuracy_checked'] is False
    assert plan['nominal_path1_tail_max_deg'] == 0.
    trace.samples[-1]['joint_deg'][0] += .301
    with pytest.raises(RuntimeError, match='释放点'):
        trace.reverse_plan()


def test_collection_accepts_motion_completed_without_claiming_precise_path1_position():
    returned = {'status': 'path1_motion_completed', 'position_accuracy_checked': False}
    assert placement_return_completed(returned)
    assert not placement_return_completed({'status': 'path1_motion_completed'})
    assert not placement_return_completed({'status': 'failed', 'position_accuracy_checked': False})
    result = {'status': 'bottle_pick_transfer_release_verified', 'transfer_release': {
        'status': 'bottle_fixed_basket_release_completed', 'placement_return': returned,
        'homing': {'status': 'zero_reached'}}}
    assert completed_grasp_home(result, 'grasp_bottle') == {'status': 'zero_reached'}
