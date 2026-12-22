"""Placement feedback reversal with a fake clock and robot; never uses CAN."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'examples/piper_samples'))
import bag_return_path as returning
import gbag_motion as motion

PATH1 = np.array([10., 20., -40., 0., 10., 0.])
MIDDLE = np.array([12., 35., -42., 3., 12., 5.])
RELEASE = np.array([30., 40., -70., 0., 15., 10.])


@pytest.fixture
def clock(monkeypatch):
    value = [0.]
    monkeypatch.setattr(returning.time, 'monotonic', lambda: value[0])
    return value


def trace(clock):
    result = returning.PlacementTrace(PATH1, RELEASE)
    for point in (PATH1, MIDDLE, RELEASE):
        result.record(point)
        clock[0] += .1
    return result


def test_return_plan_reverses_the_measured_bend_instead_of_drawing_a_new_chord(clock):
    recorded = trace(clock)
    plan = recorded.reverse_plan()
    assert plan['joint_path_deg'] == [RELEASE.tolist(), MIDDLE.tolist(), PATH1.tolist()]
    assert plan['geometry_checked'] is False
    assert plan['object_attached_after_release'] is False
    assert plan['outbound_sample_count'] == 3
    assert recorded.report()['samples'][1]['joint_deg'] == MIDDLE.tolist()


def test_encoder_endpoint_correction_stays_within_existing_point_three_degree_gate(clock):
    recorded = returning.PlacementTrace(PATH1, RELEASE)
    recorded.record(PATH1 + .1)
    recorded.record(MIDDLE)
    recorded.record(RELEASE)
    plan = recorded.reverse_plan()
    assert plan['joint_path_deg'][-2] == (PATH1 + .1).tolist()
    assert plan['joint_path_deg'][-1] == PATH1.tolist()


@pytest.mark.parametrize('fault', ['missing', 'start', 'end', 'gap', 'limits', 'nonfinite'])
def test_invalid_outbound_trace_is_rejected_before_release(clock, fault):
    recorded = trace(clock)
    if fault == 'missing':
        recorded.samples = recorded.samples[:2]
    elif fault == 'start':
        recorded.samples[0]['joint_deg'][0] += .301
    elif fault == 'end':
        recorded.samples[-1]['joint_deg'][0] += .301
    elif fault == 'gap':
        recorded.samples[-1]['elapsed_s'] += 1.
    elif fault == 'limits':
        recorded.samples[1]['joint_deg'][1] = -1.
    else:
        with pytest.raises(ValueError):
            recorded.record([float('nan')] * 6)
        return
    with pytest.raises((RuntimeError, ValueError)):
        recorded.reverse_plan()


class FakeArm:
    def __init__(self, directory, clock):
        self.run = directory
        self.clock = clock
        self.q = RELEASE.copy()
        self.speed = 10
        self.robot = self
        self.active_segment = 'original'
        self.motion_guard = 'original_guard'
        self.endpoint_motion_active = False
        self.touched_arm = False
        self.commands = []
        self.endpoints = []
        self.mode_commands = []
        self.frozen = False
        self.opening = 85.
        self.enabled = True
        self.fault_after = None
        self.events = []

    def require_fresh_feedback_after_pause(self):
        return self.state()

    def state(self, **kwargs):
        return {'joints_mdeg': np.rint(self.q * 1000).astype(int).tolist()}

    def grip(self):
        return {'enabled': self.enabled and (self.fault_after is None or len(self.commands) < self.fault_after),
                'opening_mm': self.opening, 'effort_nm': 0.}

    def cancel_check(self):
        pass

    def event(self, phase, *args, **kwargs):
        self.events.append(phase)

    def MotionCtrl_2(self, *command):
        self.mode_commands.append(command)

    def JointCtrl(self, *values):
        point = np.asarray(values) / 1000
        self.commands.append(point)
        if not self.frozen:
            self.q = point.copy()

    def go(self, target, **kwargs):
        assert kwargs['retry_stopped_short'] is False
        if callable(self.motion_guard):self.motion_guard(self.q)
        self.endpoints.append(np.asarray(target).tolist())
        self.q = np.asarray(target).copy()

    def wait(self, seconds):
        self.clock[0] += seconds


def config():
    value = json.loads((ROOT / 'examples/piper_samples/bag_config.json').read_text())
    return {**value, 'bottle_transfer': value['bag_transfer']}


def distance_to_polyline(point, vertices):
    distances = []
    for start, end in zip(vertices[:-1], vertices[1:]):
        delta = end - start
        fraction = np.clip(np.dot(point - start, delta) / np.dot(delta, delta), 0., 1.)
        distances.append(np.max(abs(point - (start + delta * fraction))))
    return min(distances)


@pytest.mark.parametrize('blocked', [False, True])
def test_bag_homing_blends_only_the_checked_path1_corner(blocked):
    path = np.asarray([[106., 88., -83., -7., 43., 32.],
                       [55., 42., -85., -4., 14., 6.],
                       [26., 22., -84., -4., 20., -2.],
                       [24., 22., -85., -4., 21., -2.]])
    plan = {'joint_path_deg': path.tolist()}
    checked = []

    def check(samples, config, cancel):
        checked.extend(samples)
        assert np.max(abs(np.diff(samples, axis=0))) <= .5
        problems = ['table:link7'] if blocked else []
        return {'samples': [{'problems': problems} for _ in samples]}

    route = returning.prepare_bag_return(
        plan, config(), lambda: None, backend=SimpleNamespace(observation_path=check))
    assert len(checked) > 2
    if blocked:
        assert route.overlap_s == 0
        assert route.report()['path1_blend_fallback_reason'].endswith('table:link7')
        assert 'clearance_joint_path_deg' not in plan
        np.testing.assert_allclose(route.at(route.times[1]), path[-1], atol=1e-9)
        return
    assert route.report()['path1_blend_checked']
    for t in np.linspace(0., route.home_start, 50):
        assert distance_to_polyline(route.at(t), path) < 1e-9
    after_blend = route.at(route.leg_durations[0])
    np.testing.assert_allclose(after_blend, path[-1] * after_blend[2] / path[-1, 2], atol=1e-9)
    t = route.times[1]
    assert np.max(abs(route.at(t + .02) - route.at(t - .02))) / .04 > 1.
    np.testing.assert_allclose(route.at(route.duration), np.zeros(6), atol=1e-9)
    np.testing.assert_allclose(plan['clearance_joint_path_deg'][-len(checked):], checked)


def test_live_return_stream_follows_the_reverse_polyline_and_checks_only_final_arrival(tmp_path, clock):
    plan = trace(clock).reverse_plan()
    arm = FakeArm(tmp_path, clock)
    result = returning.execute_reverse_return(arm, plan, config())
    commands = np.asarray(arm.commands)
    vertices = np.asarray(plan['joint_path_deg'])
    assert result['status'] == 'path1_reached'
    assert len(commands) > 100
    assert max(distance_to_polyline(point, vertices) for point in commands) < .0011
    assert np.min(np.max(abs(commands - MIDDLE), axis=1)) < .3
    assert np.max(abs(np.diff(commands, axis=0))) <= .75 * config()['bottle_transfer']['home_speed_percent'] * .02 + .0011
    assert arm.endpoints == [PATH1.tolist()]
    assert np.allclose(arm.q, PATH1)
    assert arm.speed == 10
    assert arm.active_segment == 'original'
    assert arm.motion_guard == 'original_guard'
    assert arm.endpoint_motion_active is False
    assert json.loads((tmp_path / 'placement_return_result.json').read_text())['status'] == 'path1_reached'
    rows = [json.loads(line) for line in (tmp_path / 'joint_stream.jsonl').read_text().splitlines()]
    assert all(row['path_profile'] == 'recorded_joint_polyline' for row in rows)


@pytest.mark.parametrize('fault', ['moved', 'gripper_closed', 'gripper_disabled', 'bad_path'])
def test_return_preflight_fault_never_sends_an_arm_command(tmp_path, clock, fault):
    plan = trace(clock).reverse_plan()
    arm = FakeArm(tmp_path, clock)
    if fault == 'moved':
        arm.q[0] += .301
    elif fault == 'gripper_closed':
        arm.opening = .7
    elif fault == 'gripper_disabled':
        arm.enabled = False
    else:
        plan['joint_path_deg'][1][1] = -1.
    with pytest.raises((ValueError, RuntimeError)):
        returning.execute_reverse_return(arm, plan, config())
    assert not arm.commands
    assert not arm.mode_commands
    assert not arm.endpoints
    assert arm.speed == 10
    assert arm.endpoint_motion_active is False


@pytest.mark.parametrize('fault', ['stalled_joint', 'lost_open_gripper'])
def test_return_fault_has_no_shortcut_or_home_fallback(tmp_path, clock, fault):
    plan = trace(clock).reverse_plan()
    arm = FakeArm(tmp_path, clock)
    arm.frozen = fault == 'stalled_joint'
    if fault == 'lost_open_gripper':
        arm.fault_after = 6
    with pytest.raises(RuntimeError):
        returning.execute_reverse_return(arm, plan, config())
    assert arm.commands
    assert not arm.endpoints
    assert arm.speed == 10
    assert arm.active_segment == 'original'
    assert arm.endpoint_motion_active is False
    assert json.loads((tmp_path / 'placement_return_result.json').read_text())['status'] == 'failed'


def test_duplicate_feedback_points_do_not_break_polyline_streaming(tmp_path, clock):
    recorded = trace(clock)
    recorded.record(RELEASE)
    plan = recorded.reverse_plan()
    arm = FakeArm(tmp_path, clock)
    returning.execute_reverse_return(arm, plan, config())
    assert arm.endpoints == [PATH1.tolist()]


@pytest.mark.parametrize('persistent',[False,True])
def test_reverse_return_filters_force_spike_and_reports_persistent_load(tmp_path,clock,monkeypatch,persistent):
    import bottle_resume_release as release
    monkeypatch.setattr(release.time,'time',lambda:100.+clock[0])
    plan=trace(clock).reverse_plan();arm=FakeArm(tmp_path,clock)
    beginning=clock[0];original=arm.grip
    def grip():
        row=original();elapsed=clock[0]-beginning
        row.update(timestamp_s=100.+clock[0],effort_nm=.3 if
                   elapsed>=.5 and (persistent or elapsed<.54) else .05)
        return row
    arm.grip=grip
    if persistent:
        with pytest.raises(RuntimeError,match='持续超限'):
            returning.execute_reverse_return(arm,plan,config())
        report=json.loads((tmp_path/'empty_gripper_failure.json').read_text())
        assert report['reason_code']=='sustained_empty_gripper_effort'
        assert not arm.endpoints
    else:
        assert returning.execute_reverse_return(arm,plan,config())['status']=='path1_reached'
        assert not (tmp_path/'empty_gripper_failure.json').exists()


def test_recorded_failed_return_path_completes_with_a_simulated_single_force_spike(tmp_path,clock,monkeypatch):
    import bottle_resume_release as release
    source=ROOT/'results/user_samples/20261028_130935_bag/placement_return_plan.json'
    if not source.exists():pytest.skip('recorded return path unavailable')
    plan=json.loads(source.read_text());arm=FakeArm(tmp_path,clock)
    arm.q=np.asarray(plan['start_deg'],float)
    monkeypatch.setattr(release.time,'time',lambda:100.+clock[0])
    original=arm.grip
    def grip():
        row=original()
        row.update(timestamp_s=100.+clock[0],opening_mm=84.9,
                   effort_nm=.3 if 7.68<=clock[0]<7.70 else .05)
        return row
    arm.grip=grip
    result=returning.execute_reverse_return(arm,plan,config())
    assert result['status']=='path1_motion_completed'
    assert arm.q==pytest.approx(plan['target_deg'])
    assert not (tmp_path/'empty_gripper_failure.json').exists()


def test_gripper_loss_during_final_arrival_cannot_continue_to_home(tmp_path, clock):
    plan = trace(clock).reverse_plan()
    arm = FakeArm(tmp_path, clock)
    def final_arrival(target, **kwargs):
        arm.enabled = False
        arm.motion_guard(arm.q)
    arm.go = final_arrival
    with pytest.raises(RuntimeError, match='松爪反馈'):
        returning.execute_reverse_return(arm, plan, config())
    assert arm.motion_guard == 'original_guard'
    assert not arm.endpoints
    assert json.loads((tmp_path / 'placement_return_result.json').read_text())['status'] == 'failed'


def test_generic_stream_state_check_can_stop_before_the_next_command(tmp_path, clock):
    arm = FakeArm(tmp_path, clock)
    calls = []

    def guard(state):
        calls.append(True)
        if len(calls) == 3:
            raise RuntimeError('guard failed')

    with pytest.raises(RuntimeError, match='guard failed'):
        motion.stream_to_landmark(arm, PATH1, state_check=guard)
    assert len(arm.commands) == 1
