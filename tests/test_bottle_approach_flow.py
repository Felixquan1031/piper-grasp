"""Fast bottle approach landmarks, using simulated clocks and no hardware."""
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples/piper_samples'))
import common
import bottle_pick as pick


def approach_fixture(monkeypatch, tmp_path, case='arrive', speed=5):
    clock = SimpleNamespace(t=0., target=None, q=np.zeros(6, dtype=int))
    monkeypatch.setattr(common.time, 'monotonic', lambda: clock.t)
    monkeypatch.setattr(common.time, 'time', lambda: 100 + clock.t)
    arm = pick.Controller(common.NoCamera(), threading.Event(), tmp_path, speed)
    commands, modes, holding_args, endpoint_checks, live_checks = [], [], [], [], []

    def command(*target):
        commands.append((clock.t, list(target)))
        clock.target = np.asarray(target)
        if case == 'precommand_feedback':
            clock.t += .1

    arm.robot = SimpleNamespace(MotionCtrl_2=lambda *args: modes.append(args),
                                JointCtrl=command)
    arm.event = lambda *args, **kwargs: None
    arm.pose_guard = lambda q: endpoint_checks.append(np.asarray(q).copy())

    def motion_guard(q):
        live_checks.append(np.asarray(q).copy())
        if case == 'collision':
            raise RuntimeError('simulated live collision')

    arm.motion_guard = motion_guard

    def state(**kwargs):
        arm.cancel_check()
        holding_args.append(kwargs.get('holding'))
        if commands and case == 'driver_fault':
            raise RuntimeError('simulated driver fault')
        if commands and case == 'hold_slip':
            raise RuntimeError('simulated gripper hold slip')
        if commands and case == 'feedback_limit':
            clock.q[0] = 151000
        stamps = [100 + clock.t] * 3
        if case == 'frozen':
            stamps = [100.] * 3
        elif commands and case == 'precommand_feedback':
            # These packets updated after the baseline read, but before the
            # command was actually sent. They cannot acknowledge this move.
            stamps = [100.05] * 3
        elif case.startswith('frozen_group_'):
            stamps[int(case[-1])] = 100.
        return {'joints_mdeg': clock.q.tolist(), 'timestamps': stamps}

    def wait(dt):
        clock.t += dt
        if case == 'stop':
            arm.stopped.set()
        if clock.target is not None and case not in ('jam', 'feedback_limit'):
            clock.q = clock.target.copy()
            if case == 'boundary':
                clock.q[3] -= 300

    arm.state, arm.wait = state, wait
    return SimpleNamespace(arm=arm, clock=clock, commands=commands, modes=modes,
                           holding_args=holding_args, endpoint_checks=endpoint_checks,
                           live_checks=live_checks)


@pytest.mark.parametrize('speed', [5, 18])
def test_intermediate_landmark_advances_on_fresh_arrival_without_settling(monkeypatch, tmp_path, speed):
    f = approach_fixture(monkeypatch, tmp_path, speed=speed)
    target = np.array([0, 0, 0, 4., 0, 0])
    pick.move_bottle_approach(f.arm, target, holding=84.4)
    assert 0 < f.clock.t < .4
    assert f.commands == [(0., [0, 0, 0, 4000, 0, 0])]
    assert f.modes == [(1, 1, speed, 0)]
    assert f.holding_args and all(value == 84.4 for value in f.holding_args)
    assert f.live_checks
    np.testing.assert_allclose(f.endpoint_checks[-1], target)
    assert not f.arm.endpoint_motion_active and f.arm.active_segment is None


@pytest.mark.parametrize('case', ['frozen', 'frozen_group_0', 'frozen_group_1',
                                 'frozen_group_2', 'precommand_feedback', 'jam', 'boundary'])
def test_old_feedback_or_unreached_landmark_never_advances(monkeypatch, tmp_path, case):
    f = approach_fixture(monkeypatch, tmp_path, case)
    with pytest.raises(RuntimeError):
        pick.move_bottle_approach(f.arm, [0, 0, 0, 4., 0, 0], holding=84.4)
    assert len(f.commands) == 1  # No endpoint reissues while trying to settle.
    assert 8 <= f.clock.t <= 12.1
    assert not f.arm.endpoint_motion_active and f.arm.active_segment is None


@pytest.mark.parametrize('case,reason', [('collision', 'live collision'),
                                       ('stop', '停止请求'),
                                       ('driver_fault', 'driver fault'),
                                       ('hold_slip', 'hold slip')])
def test_fast_approach_keeps_live_protections(monkeypatch, tmp_path, case, reason):
    f = approach_fixture(monkeypatch, tmp_path, case)
    with pytest.raises(RuntimeError, match=reason):
        pick.move_bottle_approach(f.arm, [0, 0, 0, 4., 0, 0], holding=84.4)
    assert len(f.commands) == 1
    assert f.clock.t < .4
    assert not f.arm.endpoint_motion_active and f.arm.active_segment is None


def test_fast_approach_rejects_out_of_range_feedback_while_moving(monkeypatch, tmp_path):
    f = approach_fixture(monkeypatch, tmp_path, 'feedback_limit')
    with pytest.raises(ValueError, match='名义范围'):
        pick.move_bottle_approach(f.arm, [0, 0, 0, 4., 0, 0], holding=84.4)
    assert len(f.commands) == 1
    assert not f.arm.endpoint_motion_active and f.arm.active_segment is None


def test_fast_approach_rejects_out_of_range_target_before_sending(monkeypatch, tmp_path):
    f = approach_fixture(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match='名义范围'):
        pick.move_bottle_approach(f.arm, [151., 0, 0, 0, 0, 0], holding=84.4)
    assert not f.commands
    assert not f.arm.endpoint_motion_active and f.arm.active_segment is None
