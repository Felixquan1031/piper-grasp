"""Virtual homing feedback: no hardware connection or physical actuation."""
from contextlib import contextmanager
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples/piper_samples'))
import common
import go_zero


def fixture(monkeypatch, tmp_path, failure=None):
    clock = SimpleNamespace(t=0., q=np.array([6000, 3000, -1500, 0, 0, 0]),
                            target=None, opening=0., grip_target=None)
    monkeypatch.setattr(go_zero.time, 'monotonic', lambda: clock.t)
    monkeypatch.setattr(go_zero.time, 'time', lambda: 100 + clock.t)
    arm = go_zero.HomingController(common.NoCamera(), threading.Event(), tmp_path)
    commands, grips = [], []

    def command(*target):
        commands.append((clock.t, clock.q.copy(), np.array(target)))
        clock.target = np.array(target)

    def grip_command(target, effort, code, zero):
        grips.append((clock.t, target, effort, code, zero))
        clock.grip_target = target / 1000

    arm.robot = SimpleNamespace(
        JointCtrl=command, MotionCtrl_2=lambda *a: None, GripperCtrl=grip_command,
        GetArmLowSpdInfoMsgs=lambda: SimpleNamespace(**{f'motor_{i}': SimpleNamespace(can_id=0x260+i) for i in range(1,7)}),
        ArmParamEnquiryAndConfig=lambda *a: None,
        GetGripperTeachingPendantParamFeedback=lambda: SimpleNamespace(
            time_stamp=100 + clock.t,
            arm_gripper_teaching_param_feedback=SimpleNamespace(max_range_config=100)))
    arm.event = lambda *a, **kw: None

    def state(self, *args, **kw):
        self.cancel_check()
        if failure == 'driver' and clock.t > .3:
            raise RuntimeError('driver fault')
        q = clock.q.copy()
        if failure == 'corridor' and clock.t > .3:
            q[3] += 1500
        self.check_pose(q / 1000)
        return {'joints_mdeg': q.tolist(), 'timestamps': [100 if failure == 'frozen' else 100 + clock.t] * 3}

    monkeypatch.setattr(common.Controller, 'state', state)
    arm.grip = lambda: {'timestamp_s': 100 + clock.t, 'opening_mm': clock.opening,
                        'effort_nm': .1, 'enabled': failure != 'disabled', 'status_code': 0}

    def wait(dt):
        clock.t += dt
        if failure == 'stop' and clock.t > .3:
            arm.stopped.set()
        if clock.target is not None and failure != 'stall':
            # Different axis speeds reproduce asynchronous MOVEJ feedback.
            delta = clock.target-clock.q
            amount = np.minimum(abs(delta), [300, 250, 200, 200, 200, 200])
            clock.q += np.sign(delta).astype(int)*amount
        if clock.grip_target is not None and failure != 'grip_stall':
            delta = clock.grip_target - clock.opening
            clock.opening += np.sign(delta) * min(abs(delta), 8)

    arm.wait = wait
    return arm, clock, commands, grips


def test_one_zero_target_and_final_arrival_verified(monkeypatch, tmp_path):
    arm, clock, commands, _ = fixture(monkeypatch, tmp_path)
    arm.go([0]*6)
    assert len(commands) == 1
    assert np.array_equal(commands[0][2], np.zeros(6))
    rows = [json.loads(line) for line in (tmp_path/'joint_motion.jsonl').read_text().splitlines()]
    assert all(row['speed_percent'] == 18 for row in rows)
    assert np.max(abs(clock.q)) < 200
    assert arm.active_segment is None and not arm.endpoint_motion_active
    assert rows[-1]['elapsed_s'] >= .4


def test_home_path_accepts_small_boundary_feedback_but_rejects_commands_beyond_limits():
    measured = np.array([0, -2, 195, 0, 0, 0]) / 1000
    path = go_zero.home_path(measured, via_waypoint=False)
    assert np.allclose(path[0], measured)
    assert np.array_equal(path[-1], np.zeros(6))
    go_zero.HomingController(common.NoCamera(), threading.Event(), Path('.')).check_feedback_targets(
        [0, -2, 195, 0, 0, 0])
    with pytest.raises(ValueError, match='超过 300 mdeg'):
        go_zero.home_path([0, -301 / 1000, 0, 0, 0, 0], via_waypoint=False)


def test_boundary_recovery_path_is_bounded_inward_and_collision_clear():
    current = np.array([-.893, -22.472, 4.079, 1.726, -.771, 6.727])
    path = go_zero.home_path(current, via_waypoint=False, allow_recovery=True)
    np.testing.assert_allclose(path[0], current)
    np.testing.assert_array_equal(path[-1], np.zeros(6))
    violations = np.array([
        go_zero.boundary_violations_mdeg(np.rint(row * 1000)) for row in path
    ])
    assert np.all(np.diff(violations, axis=0) <= 1)
    result = go_zero.check_home_path(
        path, go_zero.gripper_home_config(close=True), lambda: None)
    assert result['initial_escape_from_table'] is False
    with pytest.raises(ValueError, match='恢复包络'):
        go_zero.home_path([0, -31, 0, 0, 0, 0], via_waypoint=False,
                          allow_recovery=True)
    with pytest.raises(ValueError, match='恢复包络'):
        go_zero.home_path([151, 0, 0, 0, 0, 0], via_waypoint=False,
                          allow_recovery=True)


def test_boundary_recovery_event_contains_only_json_serializable_scalars(tmp_path):
    arm = go_zero.HomingController(common.NoCamera(), threading.Event(), tmp_path,
                                   auto_enable=True)
    events = []
    arm.event = lambda phase, message, **extra: events.append({
        'phase': phase, 'message': message, **extra})
    state = {'joints_mdeg': [-893, -22472, 4079, 1726, -771, 6727]}
    arm._begin_boundary_recovery(state)
    json.dumps(events, ensure_ascii=False, allow_nan=False)
    assert events[0]['joints'] == [
        {'joint': 2, 'feedback_deg': -22.472, 'outside_by_deg': 22.472},
        {'joint': 3, 'feedback_deg': 4.079, 'outside_by_deg': 4.079},
    ]
    assert all(type(row['joint']) is int for row in events[0]['joints'])


@pytest.mark.parametrize('failure', ['stop', 'driver', 'corridor', 'frozen', 'stall'])
def test_continuous_homing_keeps_feedback_and_stop_guards(monkeypatch, tmp_path, failure):
    arm, clock, commands, _ = fixture(monkeypatch, tmp_path, failure)
    with pytest.raises(RuntimeError):
        arm.go([0]*6)
    assert commands
    if failure in ('frozen', 'stall'):
        # No fresh progress must never advance to the second waypoint.
        assert all(np.array_equal(row[2], commands[0][2]) for row in commands)
        assert clock.t < 9


def test_gripper_opens_concurrently_without_rezero_or_emergency_stop(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    result = arm.home(go_zero.gripper_home_config())
    assert grips[0][0] == commands[0][0]
    assert grips[0][0] < commands[-1][0]
    assert all(row[1:] == (85400, 200, 1, 0) for row in grips)
    assert result['logical_position_mm'] == 0
    assert result['encoder_zero_changed'] is False
    assert arm.gripper_home is None


def test_direct_zero_closes_gripper_only_after_joint_arrival(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    clock.opening = 85.4
    gripper = go_zero.gripper_home_config(close=True)
    result = arm.home(gripper, via_waypoint=False, gripper_after_zero=True)
    assert len(commands) == 1
    np.testing.assert_array_equal(commands[0][2], np.zeros(6))
    assert np.max(abs(clock.q)) < 200
    assert grips and grips[0][0] > commands[0][0] + .4
    assert all(row[1:] == (-600, 200, 1, 0) for row in grips)
    assert result['zero_definition'] == 'full_close'
    assert result['logical_position_mm'] == 0


def test_auto_enable_recovers_disabled_gripper_negative_zero_drift_after_zero(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    arm.auto_enable = True
    clock.opening = -3.1
    status = SimpleNamespace(enabled=False)
    original_command = arm.robot.GripperCtrl
    def gripper_command(*args):
        status.enabled = True
        original_command(*args)
    arm.robot.GripperCtrl = gripper_command
    arm.grip = lambda: {
        'timestamp_s': 100 + clock.t, 'opening_mm': clock.opening,
        'effort_nm': 0., 'enabled': status.enabled, 'status_code': 0}
    result = arm.home(go_zero.gripper_home_config(close=True), via_waypoint=False,
                      gripper_after_zero=True)
    assert np.max(abs(clock.q)) < 200
    assert grips and grips[0][0] > commands[0][0] + .4
    assert all(row[1:] == (-600, 200, 1, 0) for row in grips)
    assert result['actual_feedback_mm'] == pytest.approx(-.6)
    assert result['zero_definition'] == 'full_close'
    startup = [json.loads(line) for line in
               (tmp_path/'gripper_startup.jsonl').read_text().splitlines()]
    assert startup[-1]['enabled'] is True
    assert startup[-1]['enable_confirmed'] is True


def test_enabled_gripper_closed_stop_offset_continues_without_reenable(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    arm.auto_enable = True
    clock.opening = -1.2
    result = arm.home(go_zero.gripper_home_config(close=True), via_waypoint=False,
                      gripper_after_zero=True)
    assert result['actual_feedback_mm'] == pytest.approx(-1.2)
    assert result['logical_position_mm'] == pytest.approx(-.6)
    assert not grips
    assert not (tmp_path/'gripper_startup.jsonl').exists()


def test_auto_enable_refuses_gripper_feedback_outside_startup_envelope(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    arm.auto_enable = True
    clock.opening = -5.1
    arm.grip = lambda: {
        'timestamp_s': 100 + clock.t, 'opening_mm': clock.opening,
        'effort_nm': 0., 'enabled': False, 'status_code': 0}
    gripper = go_zero.gripper_home_config(close=True)
    with pytest.raises(RuntimeError, match='超出可信范围'):
        arm._start_gripper_home(gripper)
    assert not grips


@pytest.mark.parametrize('failure', ['disabled', 'grip_stall'])
def test_gripper_failure_prevents_success(monkeypatch, tmp_path, failure):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path, failure)
    with pytest.raises(RuntimeError, match='夹爪'):
        arm.home(go_zero.gripper_home_config())
    assert not (tmp_path/'gripper_home_result.json').exists()
    if failure == 'disabled':
        assert not commands and not grips


def test_joint_path_checks_opening_sweep_and_cancellation(monkeypatch):
    checked = []
    path = common.segment([0, 0, 0, 0, -5, 0], [0]*6)
    def scene(opening):
        assert opening == .07
        return SimpleNamespace(check=lambda q: checked.append(q.copy()) or {'problems': []})
    monkeypatch.setattr(go_zero, 'make_home_scene', scene)
    go_zero.check_home_path(path, go_zero.gripper_home_config(), lambda: None)
    assert np.array_equal(checked, path)
    with pytest.raises(RuntimeError, match='cancel'):
        go_zero.check_home_path(path, go_zero.gripper_home_config(), lambda: (_ for _ in ()).throw(RuntimeError('cancel')))


@pytest.mark.parametrize('ready_at', [0., .08])
def test_connection_proceeds_immediately_when_feedback_ready(monkeypatch, tmp_path, ready_at):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    stamp = lambda: 100 + clock.t if clock.t >= ready_at else 0.
    monkeypatch.setattr(go_zero, 'read_state', lambda robot: {'timestamps': [stamp()]*3, 'motors': [{'enabled': True}]*6})
    arm.robot.GetArmGripperMsgs = lambda: SimpleNamespace(time_stamp=stamp())
    arm.wait_for_connection_feedback()
    assert ready_at <= clock.t < ready_at + .011
    assert not commands and not grips


def test_missing_connection_feedback_times_out_without_motion(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(go_zero, 'read_state', lambda robot: {'timestamps': [0.]*3})
    arm.robot.GetArmGripperMsgs = lambda: SimpleNamespace(time_stamp=0.)
    with pytest.raises(RuntimeError, match='有效关节及夹爪反馈'):
        arm.wait_for_connection_feedback()
    assert 1.2 <= clock.t < 1.22
    assert not commands and not grips


def test_fresh_but_unhealthy_connection_is_rejected(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(go_zero, 'read_state', lambda robot: {'timestamps': [100.]*3, 'motors': [{'enabled': True}]*6})
    arm.robot.GetArmGripperMsgs = lambda: SimpleNamespace(time_stamp=100.)
    arm.state = lambda: (_ for _ in ()).throw(RuntimeError('driver fault'))
    with pytest.raises(RuntimeError, match='driver fault'):
        arm.wait_for_connection_feedback()
    assert clock.t == 0 and not commands and not grips


def test_startup_waits_for_every_axis_even_with_fresh_aggregate_timestamp(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    arm.robot.GetArmGripperMsgs = lambda: SimpleNamespace(time_stamp=100+clock.t)
    arm.robot.GetArmLowSpdInfoMsgs = lambda: SimpleNamespace(**{
        f'motor_{i}': SimpleNamespace(can_id=0x260+i if i == 1 or clock.t >= .08 else 0)
        for i in range(1,7)})
    monkeypatch.setattr(go_zero, 'read_state', lambda robot: {
        'timestamps': [100+clock.t]*3,
        'motors': [{'enabled': i == 1 or clock.t >= .08} for i in range(1,7)]})
    def state():
        assert clock.t >= .08, 'Do not validate default disabled flags before receipt'
    arm.state = state
    arm.wait_for_connection_feedback()
    assert .08 <= clock.t < .091 and not commands and not grips
    report = json.loads((tmp_path/'startup_feedback.json').read_text())
    assert report['status'] == 'ready' and report['disabled_joints'] == []


def test_real_disabled_axis_is_named_and_never_auto_enabled(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    arm.robot.GetArmGripperMsgs = lambda: SimpleNamespace(time_stamp=100.)
    monkeypatch.setattr(go_zero, 'read_state', lambda robot: {
        'timestamps': [100.]*3, 'motors': [{'enabled': i != 4} for i in range(1,7)]})
    arm.state = lambda: (_ for _ in ()).throw(ValueError('关节尚未全部使能'))
    with pytest.raises(RuntimeError, match='J4'):
        arm.wait_for_connection_feedback()
    assert not commands and not grips
    assert json.loads((tmp_path/'startup_feedback.json').read_text())['disabled_joints'] == [4]


def startup_state(clock, enabled, mode=0, move_mode=0, fault=False):
    return {
        'joints_mdeg': clock.q.astype(int).tolist(),
        'timestamps': [100 + clock.t] * 3,
        'mode': mode, 'arm_status': 0, 'move_mode': move_mode,
        'teach_status': 0, 'motion_status': 0, 'error_code': 0,
        'motors': [
            {'enabled': enabled, 'fault': fault and index == 0,
             'fault_reasons': ['driver_error_status'] if fault and index == 0 else []}
            for index in range(6)
        ],
    }


def test_explicit_auto_enable_prepares_disabled_standby_without_joint_motion(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    arm.auto_enable = True
    controller = SimpleNamespace(enabled=False, mode=0, move_mode=0,
                                 enable_calls=0, mode_calls=[])
    monkeypatch.setattr(go_zero, 'read_state', lambda robot: startup_state(
        clock, controller.enabled, controller.mode, controller.move_mode))
    arm.robot.GetArmGripperMsgs = lambda: SimpleNamespace(time_stamp=100 + clock.t)
    def enable():
        controller.enable_calls += 1
        controller.enabled = True
        return False  # SDK return describes its pre-command sample; feedback decides.
    def select_mode(*args):
        controller.mode_calls.append(args)
        controller.mode, controller.move_mode = 1, 1
    arm.robot.EnablePiper = enable
    arm.robot.MotionCtrl_2 = select_mode
    arm.state = lambda: startup_state(clock, True, 1, 1)
    arm.wait_for_connection_feedback()
    assert controller.enable_calls == 1
    assert controller.mode_calls == [(1, 1, 18, 0)]
    assert not commands and not grips
    report = json.loads((tmp_path/'startup_feedback.json').read_text())
    assert report['status'] == 'ready' and report['auto_enabled'] is True
    assert report['initial_disabled_joints'] == [1, 2, 3, 4, 5, 6]
    assert report['final_disabled_joints'] == []


def test_auto_enable_then_recovers_gravity_sag_to_strict_zero(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    clock.q = np.array([-893, -22472, 4079, 1726, -771, 6727])
    arm.auto_enable = True
    controller = SimpleNamespace(enabled=False, mode=0, move_mode=0)
    monkeypatch.setattr(go_zero, 'read_state', lambda robot: startup_state(
        clock, controller.enabled, controller.mode, controller.move_mode))
    arm.robot.GetArmGripperMsgs = lambda: SimpleNamespace(time_stamp=100 + clock.t)
    def enable():
        controller.enabled = True
        return False
    def select_mode(*args):
        controller.mode, controller.move_mode = 1, 1
    arm.robot.EnablePiper = enable
    arm.robot.MotionCtrl_2 = select_mode
    arm.wait_for_connection_feedback()
    assert arm.boundary_recovery_active is True
    report = json.loads((tmp_path/'startup_feedback.json').read_text())
    assert report['boundary_recovery_required'] is True
    assert report['initial_boundary_violations_deg'][1:3] == [22.472, 4.079]
    path = go_zero.home_path(clock.q / 1000, via_waypoint=False,
                             allow_recovery=arm.boundary_recovery_active)
    go_zero.check_home_path(path, go_zero.gripper_home_config(close=True), lambda: None)
    arm.go(np.zeros(6))
    assert arm.boundary_recovery_active is False
    assert np.max(abs(clock.q)) < 200
    recovery = json.loads((tmp_path/'boundary_recovery.json').read_text())
    assert recovery['status'] == 'recovered_to_nominal_range'
    assert commands and not grips


@pytest.mark.parametrize(('start_mdeg', 'home_feedback_mdeg', 'error'), [
    pytest.param([0, 2000, -1000, 0, 0, 0], None, None, id='already-in-range'),
    pytest.param([0, -500, 500, 0, 0, 0], [0, 15, -20, 0, 0, 0], None, id='recover-and-place'),
    pytest.param([-329, -22765, 4299, 1517, -1118, -5033], None, 'self:link1:link5',
                 id='collision-blocks-homing'),
    pytest.param([0, -500, 500, 0, 0, 0], [0, -50, 50, 0, 0, 0], '关节 2, 3',
                 id='settled-outside-limits'),
])
def test_place_only_startup_requires_in_range_feedback(monkeypatch, tmp_path, start_mdeg,
                                                       home_feedback_mdeg, error):
    project = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(project))
    from scheduler_runner_as2w_20261019 import calibrated_placement, placement_only

    simulated, clock, commands, grips = fixture(monkeypatch, tmp_path)
    clock.q = np.array(start_mdeg)
    if home_feedback_mdeg is not None:
        send_joint = simulated.robot.JointCtrl

        def joint_command(*target):
            send_joint(*target)
            clock.target = np.array(home_feedback_mdeg)

        simulated.robot.JointCtrl = joint_command

    @contextmanager
    def connection(arm):
        arm.robot, arm.wait = simulated.robot, simulated.wait
        arm._check_startup_state(startup_state(clock, enabled=False))
        yield

    release = [10, 20, -40, 0, 0, 0]
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({
        'as2w_calibrated_placement': {
            'object_kind': 'bottle',
            'height_offset_m': placement_only.release_height_offset('place_only_home'),
            'release_joint_deg': release,
            'basket_entry_exit': {'joint_path_deg': [release] * 26},
        },
        'placement': dict(approach_joint_deg=release, release_joint_deg=release,
                          retreat_joint_deg=release),
    }))
    placement_starts = []

    def execute_placement(arm, config, write, *, initial):
        assert not arm.boundary_recovery_active
        placement_starts.append(initial)

    monkeypatch.setattr(go_zero.HomingController, 'connection', connection)
    monkeypatch.setattr(calibrated_placement, 'validate_payload', lambda *_: None)
    monkeypatch.setattr(common, 'require_desktop_closed', lambda: None)
    monkeypatch.setattr(common, 'check_calibration', lambda: None)
    monkeypatch.setattr(common, 'context', lambda _: (simulated.stopped, tmp_path))
    monkeypatch.setattr(placement_only, 'execute_cycle', execute_placement)
    monkeypatch.setattr(sys, 'argv', ['placement_only.py', '--project', str(project),
                                    '--config', str(config), '--execute'])
    if error is None:
        placement_only.main()
        assert placement_starts == [[q / 1000 for q in (home_feedback_mdeg or start_mdeg)]]
    else:
        with pytest.raises((RuntimeError, ValueError), match=error):
            placement_only.main()
        assert not placement_starts
    assert [target.tolist() for _, _, target in commands] == ([[0] * 6] if home_feedback_mdeg else [])
    assert not grips


def test_auto_enable_leaves_an_already_ready_arm_untouched(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    arm.auto_enable = True
    writes = []
    monkeypatch.setattr(go_zero, 'read_state', lambda robot: startup_state(
        clock, True, mode=1, move_mode=1))
    arm.robot.GetArmGripperMsgs = lambda: SimpleNamespace(time_stamp=100 + clock.t)
    arm.robot.EnablePiper = lambda: writes.append('enable')
    arm.robot.MotionCtrl_2 = lambda *args: writes.append(('mode', args))
    arm.state = lambda: startup_state(clock, True, 1, 1)
    arm.wait_for_connection_feedback()
    assert not writes and not commands and not grips
    report = json.loads((tmp_path/'startup_feedback.json').read_text())
    assert report['status'] == 'ready' and report['auto_enabled'] is False


def test_auto_enable_does_not_write_when_feedback_reports_fault(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    arm.auto_enable = True
    writes = []
    monkeypatch.setattr(go_zero, 'read_state', lambda robot: startup_state(
        clock, False, mode=0, move_mode=0, fault=True))
    arm.robot.GetArmGripperMsgs = lambda: SimpleNamespace(time_stamp=100 + clock.t)
    arm.robot.EnablePiper = lambda: writes.append('enable')
    arm.robot.MotionCtrl_2 = lambda *args: writes.append(('mode', args))
    with pytest.raises(RuntimeError, match='驱动异常'):
        arm.wait_for_connection_feedback()
    assert not writes and not commands and not grips


def test_auto_enable_refuses_to_take_over_another_control_mode(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    arm.auto_enable = True
    writes = []
    monkeypatch.setattr(go_zero, 'read_state', lambda robot: startup_state(
        clock, False, mode=3, move_mode=1))
    arm.robot.GetArmGripperMsgs = lambda: SimpleNamespace(time_stamp=100 + clock.t)
    arm.robot.EnablePiper = lambda: writes.append('enable')
    arm.robot.MotionCtrl_2 = lambda *args: writes.append(('mode', args))
    with pytest.raises(RuntimeError, match='Slave'):
        arm.wait_for_connection_feedback()
    assert not writes and not commands and not grips


def test_gripper_parameter_feedback_does_not_add_fixed_wait(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    arm.home(go_zero.gripper_home_config())
    assert commands[0][0] == 0 and grips[0][0] == 0


def test_missing_gripper_parameter_feedback_blocks_motion(monkeypatch, tmp_path):
    arm, clock, commands, grips = fixture(monkeypatch, tmp_path)
    arm.robot.GetGripperTeachingPendantParamFeedback = lambda: SimpleNamespace(time_stamp=0.)
    with pytest.raises(RuntimeError, match='量程反馈缺失'):
        arm.home(go_zero.gripper_home_config())
    assert .5 <= clock.t < .52 and not commands and not grips


def test_swept_finger_solids_cover_all_openings_and_preserve_cached_assets():
    from scipy.spatial import ConvexHull
    original = common.Scene(common.guard.CAL, [10., 10., .01], opening=0., gripper_offset_m=[0, .0027, 0])
    originals = dict(original.meshes)
    swept = go_zero.make_home_scene(.07)
    for name in original.meshes:
        assert original.meshes[name] is originals[name]
    equations = {name: ConvexHull(swept.vertices[name]).equations for name in ('link7', 'link8')}
    for q in ([0]*6, [-.64, 72.395, -39.754, -.75, -42.803, 1.47]):
        target = swept.transforms(q)
        for opening in (0., .035, .07):
            original.opening = opening
            source = original.transforms(q)
            for name, planes in equations.items():
                points = original.vertices[name] @ source[name][:3, :3].T + source[name][:3, 3]
                local = (points-target[name][:3, 3]) @ target[name][:3, :3]
                assert np.max(local @ planes[:, :3].T + planes[:, 3]) < 1e-9


def test_swept_scene_keeps_collisions_detected_by_opening_samples():
    swept = go_zero.make_home_scene(.07)
    original = common.Scene(common.guard.CAL, [10., 10., .01], opening=0., gripper_offset_m=[0, .0027, 0])
    detected = set()
    for q in ([0]*6, [0, 90, -90, 0, -30, 0], [0, 170, -10, 0, 60, 0]):
        problems = set(swept.check(q)['problems'])
        for opening in np.linspace(0., .07, 15):
            original.opening = opening
            sampled = set(original.check(q)['problems'])
            detected.update(sampled)
            assert sampled <= problems
    assert detected  # Exercise actual collisions, not only empty results.


def test_waypoint_all_axes_arrive_before_zero_is_sent(monkeypatch, tmp_path):
    arm, clock, commands, _ = fixture(monkeypatch, tmp_path)
    arm.home(go_zero.gripper_home_config())
    assert len(commands) == 2
    waypoint = np.rint(go_zero.HOME_WAYPOINT_DEG*1000).astype(int)
    np.testing.assert_array_equal(commands[0][2], waypoint)
    assert np.max(abs(commands[1][1]-waypoint)) < 200
    np.testing.assert_array_equal(commands[1][2], np.zeros(6))
    assert commands[1][0] > commands[0][0] + .4


@pytest.mark.parametrize('failure', ['stall','frozen','driver','stop'])
def test_waypoint_failure_never_sends_zero(monkeypatch, tmp_path, failure):
    arm, clock, commands, _ = fixture(monkeypatch, tmp_path, failure)
    with pytest.raises(RuntimeError):
        arm.home(go_zero.gripper_home_config())
    waypoint = np.rint(go_zero.HOME_WAYPOINT_DEG*1000).astype(int)
    assert commands and all(np.array_equal(row[2], waypoint) for row in commands)
    assert not arm.endpoint_motion_active
    assert not (tmp_path/'gripper_home_result.json').exists()


def test_waypoint_radian_conversion_and_both_preflight_legs():
    from eye_in_hand_toolkit.jog_control import check_targets
    target = go_zero.HOME_WAYPOINT_DEG
    np.testing.assert_allclose(target, [-150,63.885,-107.544,0,0,0])
    check_targets(np.rint(target*1000).astype(int).tolist())
    path = go_zero.home_path(np.array([0,15,-10,0,-20,0]))
    hits = np.flatnonzero(np.all(path == target, axis=1))
    assert len(hits)==1 and 0 < hits[0] < len(path)-1
    np.testing.assert_array_equal(path[-1], np.zeros(6))
    assert np.max(abs(np.diff(path,axis=0))) <= .500001
