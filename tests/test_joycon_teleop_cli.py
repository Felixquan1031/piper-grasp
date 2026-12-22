from contextlib import contextmanager
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eye_in_hand_toolkit.joycon_teleop import JoyconSample


@pytest.fixture
def app(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts/joycon_piper_teleop.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("joycon_cli_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "TELEMETRY_ROOT", tmp_path / "logs")
    return module


@pytest.fixture
def clock(app, monkeypatch):
    now = [100.0]
    def sleep(seconds):
        now[0] += seconds
    fake = SimpleNamespace(monotonic=lambda: now[0], time=lambda: 1000 + now[0], sleep=sleep)
    monkeypatch.setattr(app, 'time', fake)
    monkeypatch.setattr(importlib.import_module('feedback_confirmation'), 'time', fake)
    return now


@pytest.fixture
def transport(app, monkeypatch):
    calls = []
    locked = [False]

    @contextmanager
    def lock():
        locked[0] = True
        try:
            yield
        finally:
            locked[0] = False

    class Bridge:
        def __init__(self, *args):
            assert locked[0]
            calls.append("open")

        def health(self, **kwargs):
            return {"joints_mdeg": [0, 20000, -40000, 0, 10000, 0]}

        def wait_for_feedback(self):
            pass

        def read_pose(self):
            return np.array([0.2, 0, 0.2, 0, 0, 0])

        def read_gripper(self):
            return {"opening_mm": 60}

        def pause(self):
            assert locked[0], "exclusive CAN ownership must include cleanup"
            calls.append("pause")

        def emergency_stop(self):
            calls.append("emergency")

        def close(self):
            assert locked[0]
            calls.append("close")

    class Source:
        button_names = ("sr", "x")

        def __init__(self, **kwargs):
            pass

        def sample(self):
            return JoyconSample(np.array([0.2, 0, 0.2, 0, 0, 0]), 1, 0, {"x": True})

        def close(self):
            pass

    monkeypatch.setattr(app, "_piper_lock", lock)
    monkeypatch.setattr(app, "PiperTeleopBridge", Bridge)
    monkeypatch.setattr(app, "JoyconPoseSource", Source)
    return calls


def test_controller_only_does_not_open_or_lock_can(app, transport, monkeypatch):
    def unexpected():
        raise AssertionError("controller-only mode must not acquire the CAN lock")

    monkeypatch.setattr(app, "_piper_lock", unexpected)
    assert app.main(["--controller-only"]) == 0
    assert transport == []


def test_preview_cleanup_does_not_send_pause(app, transport):
    assert app.main([]) == 0
    assert transport == ["open", "close"]


def test_preview_error_cannot_send_emergency_or_pause(app, transport, monkeypatch):
    def unavailable(**kwargs):
        raise RuntimeError("controller unavailable")

    monkeypatch.setattr(app, "JoyconPoseSource", unavailable)
    with pytest.raises(RuntimeError, match="controller unavailable"):
        app.main(["--emergency-stop-on-error"])
    assert transport == ["open", "close"]


def test_preview_missing_can_feedback_closes_without_constructing_joycon(app, transport, monkeypatch):
    def missing_feedback(self):
        raise RuntimeError("等待 CAN 首批完整反馈超时")

    def unexpected(**kwargs):
        raise AssertionError("Joy-Con must wait until arm feedback is ready")

    monkeypatch.setattr(app.PiperTeleopBridge, "wait_for_feedback", missing_feedback)
    monkeypatch.setattr(app, "JoyconPoseSource", unexpected)
    with pytest.raises(RuntimeError, match="首批完整反馈超时"):
        app.main([])
    assert transport == ["open", "close"]


def test_execute_stop_keeps_lock_until_pause_and_close(app, transport):
    assert app.main(["--execute", "--confirm-risk"]) == 0
    assert transport == ["open", "pause", "close"]


def test_execute_pauses_before_waiting_for_hid_cleanup(app, transport, monkeypatch):
    def close_source(self):
        assert transport == ["open", "pause"]

    monkeypatch.setattr(app.JoyconPoseSource, "close", close_source)
    assert app.main(["--execute", "--confirm-risk"]) == 0


def test_execute_rejects_zero_posture_before_opening_joycon(app, transport, monkeypatch):
    monkeypatch.setattr(app.PiperTeleopBridge, "health", lambda self, **kwargs: {"joints_mdeg": [0] * 6})

    def unexpected(**kwargs):
        raise AssertionError("unverified zero posture must fail before opening the controller")

    monkeypatch.setattr(app, "JoyconPoseSource", unexpected)
    with pytest.raises(RuntimeError, match="零位附近"):
        app.main(["--execute", "--confirm-risk"])
    assert transport == ["open", "pause", "close"]


def test_each_deadman_engagement_discards_targets_accumulated_while_paused(app):
    actual = np.array([0.2, 0, 0.2, 10, 0, 0])
    accumulated = np.array([0.35, 0.1, 0.3, 35, 0, 0])
    rebases = []
    targets = []

    class Source:
        buttons = iter(({"sr": False}, {"sr": True}, {"sr": False}, {"sr": True}, {"x": True}))

        def sample(self):
            return JoyconSample(accumulated.copy(), 1, 0, next(self.buttons))

        def rebase_pose(self, pose):
            rebases.append(pose.copy())
            return JoyconSample(pose.copy(), 1, 0, {"sr": True})

    class Bridge:
        def health(self, **kwargs):
            return {"joints_mdeg": [0, 20000, -40000, 0, 20000, 0]}

        def read_pose(self):
            return actual.copy()

        def pause(self):
            pass

        def send_endpoint(self, pose):
            targets.append(pose.copy())

    limits = app.PoseLimits((0.1, -0.2, 0.05, -90, -90, -90), (0.4, 0.2, 0.4, 90, 90, 90))
    app._execute(Bridge(), Source(), limits, {}, deadman_button="sr", stop_button="x", duration_s=1, rate_hz=1000)
    assert len(rebases) == 2
    assert targets == [], "aligning the hand reference must not send an endpoint target"


def test_only_deliberate_hand_motion_sends_a_bounded_endpoint_target(app):
    actual = np.array([0.2, 0, 0.2, 10, 0, 0])
    readings = iter([
        (actual.copy(), {"sr": True}),
        (actual + [0.0001, 0, 0, 0.1, 0, 0], {"sr": True}),
        (actual + [0.02, 0, 0, 2, 0, 0], {"sr": True}),
        (actual.copy(), {"x": True}),
    ])
    targets = []

    class Source:
        def sample(self):
            pose, buttons = next(readings)
            return JoyconSample(pose, 1, 0, buttons)

        def rebase_pose(self, pose):
            return JoyconSample(pose.copy(), 1, 0, {"sr": True})

    class Bridge:
        def health(self, **kwargs):
            return {"joints_mdeg": [0, 20000, -40000, 0, 20000, 0]}

        def read_pose(self):
            return actual.copy()

        def send_endpoint(self, pose):
            targets.append(pose.copy())

    limits = app.PoseLimits((0.1, -0.2, 0.05, -90, -90, -90), (0.4, 0.2, 0.4, 90, 90, 90))
    app._execute(Bridge(), Source(), limits, {}, deadman_button="sr", stop_button="x", duration_s=1, rate_hz=1000)
    np.testing.assert_allclose(targets, [[0.203, 0, 0.2, 12, 0, 0]])


def test_extra_workspace_bounds_are_opt_in(app):
    actual = np.array([0.42, 0.21, 0.36, -177.512, 88.054, -179.712])
    assert app._make_limits({}, actual) is None
    assert app._make_limits({'teleop': {'workspace_enabled': False}}, actual) is None


def test_explicit_workspace_accepts_euler_ranges_crossing_180(app):
    actual = np.array([0.054344, 0, 0.221477, -177.512, 88.054, -179.712])
    config = {'teleop': {'workspace_enabled': True, 'workspace_m': {
        'x': [0.02, 0.4], 'y': [-0.2, 0.2], 'z': [0.08, 0.34]}}}
    limits = app._make_limits(config, actual)
    assert limits.contains(actual)
    value = actual.copy()
    value[3:] = [2.488, 91.946, 0.288]
    assert limits.contains(value)


def test_unrestricted_execute_accepts_feedback_outside_old_box_and_euler_branch_flip(app):
    actual = np.array([0.42, 0, 0.221477, -177.512, 88.054, -179.712])
    equivalent = actual.copy()
    equivalent[3:] = [2.488, 91.946, 0.288]
    moved = equivalent.copy()
    moved[2] += 0.02
    readings = iter([(actual, {'sr': True}), (equivalent, {'sr': True}),
                     (moved, {'sr': True}), (actual, {'sr': False}), (actual, {'x': True})])
    targets = []
    pauses = []

    class Source:
        def sample(self):
            pose, buttons = next(readings)
            return JoyconSample(pose.copy(), 1, 0, buttons)

        def rebase_pose(self, pose):
            return JoyconSample(pose.copy(), 1, 0, {'sr': True})

    class Bridge:
        def health(self, **kwargs):
            return {"joints_mdeg": [0, 20000, -40000, 0, 20000, 0]}

        def read_pose(self):
            return actual.copy()

        def send_endpoint(self, pose):
            targets.append(pose.copy())

        def pause(self):
            pauses.append(True)

    app._execute(Bridge(), Source(), None, {}, deadman_button='sr', stop_button='x',
                 duration_s=1, rate_hz=1000)
    assert len(targets) == 1, 'equivalent Euler feedback must not generate a command'
    np.testing.assert_allclose(targets[0][:3], actual[:3] + [0, 0, 0.003])
    assert app.orientation_distance_deg(actual[3:], targets[0][3:]) < 1e-10
    assert len(pauses) == 1






def test_preparation_flag_cannot_silently_enable_motion(app, transport):
    with pytest.raises(SystemExit):
        app.main(["--prepare-start"])
    assert transport == []


def test_preparation_flag_skips_only_the_requested_working_posture(app, transport, monkeypatch):
    def unexpected(_path):
        raise AssertionError("working posture must not be sent back to the preparation pose")

    monkeypatch.setattr(app, "_screen_start_path", unexpected)
    monkeypatch.setattr(app.PiperTeleopBridge, "health", lambda self, **kwargs:
                        {"joints_mdeg": [0, 20000, -40000, 0, 20000, 0]})
    assert app.main(["--prepare-start", "--execute", "--confirm-risk"]) == 0
    assert transport == ["open", "pause", "close"]


def test_x_exits_preparation_before_any_arm_write(app):
    class Source:
        def sample(self):
            return JoyconSample(np.zeros(6), 0, 0, {"x": True})

    assert not app._prepare_start(object(), Source(), None, np.array([[0]*6, [0,2,-4,0,2,0]]),
                                   deadman_button="sr", stop_button="x", rate_hz=20)


@pytest.mark.parametrize("initial", [[0]*6, [0, -.039, -.065, 0, 0, 0]])
def test_preparation_is_deadman_gated_and_requires_release_before_teleop(app, monkeypatch, initial):
    monkeypatch.setattr(app.time, "sleep", lambda _seconds: None)
    actual = np.asarray(initial, dtype=float)
    goal = np.array([0, 2, -4, 0, 2, 0])
    flags = {"samples": 0, "sr": False, "rebased": False}
    writes = []

    class Source:
        def sample(self):
            flags["samples"] += 1
            flags["sr"] = flags["samples"] > 1 and not flags["rebased"]
            return JoyconSample(np.zeros(6), 0, 0, {"sr": flags["sr"]})

        def rebase_pose(self, _pose):
            flags["rebased"] = True

    class Bridge:
        def health(self, **kwargs):
            return {"joints_mdeg": (actual * 1000).tolist(), "motion_status": 0}

        def read_pose(self):
            return np.array([0.055, 0, 0.22, 0, 85, 0])

        def send_joints(self, target, *, max_speed_percent):
            assert max_speed_percent == 5
            assert flags["sr"], "preparation must never send a target without SR held"
            assert np.max(np.abs(target-actual)) <= 0.100001
            writes.append(target.copy())
            actual[:] = target

        def pause(self):
            pass

    limits = app.PoseLimits((0.02, -0.2, 0.08, -35, 50, -45), (0.4, 0.2, 0.34, 35, 120, 45))
    assert app._prepare_start(Bridge(), Source(), limits, np.stack([np.zeros(6), goal]),
                              deadman_button="sr", stop_button="x", rate_hz=20)
    assert writes
    assert flags["rebased"] and not flags["sr"]
    np.testing.assert_allclose(actual, goal, atol=1e-8)


def test_preparation_cannot_keep_advancing_when_joints_do_not_follow(app, clock):
    writes = []

    class Source:
        def sample(self):
            return JoyconSample(np.zeros(6), 0, 0, {"sr": True})

    class Bridge:
        def health(self, **kwargs):
            return {"joints_mdeg": [0] * 6, "motion_status": 0}

        def read_pose(self):
            return np.array([0.055, 0, 0.22, 0, 85, 0])

        def send_joints(self, target, *, max_speed_percent):
            assert max_speed_percent == 5
            writes.append(target.copy())

    limits = app.PoseLimits((0.02, -0.2, 0.08, -35, 50, -45), (0.4, 0.2, 0.34, 35, 120, 45))
    with pytest.raises(RuntimeError, match="未跟上目标"):
        app._prepare_start(Bridge(), Source(), limits, np.array([[0]*6, [0,2,-4,0,2,0]]),
                           deadman_button="sr", stop_button="x", rate_hz=20)
    assert len(writes) <= 5
    assert clock[0] >= 101


def test_short_feedback_excursion_recovers_without_exiting(app, clock):
    bridge = SimpleNamespace()
    def bad():
        raise app.TeleopFeedbackError('temporary joint feedback')
    assert not app._feedback_check(bridge, 'joint', {'timestamps': [clock[0]]}, bad)[0]
    clock[0] += .1
    assert not app._feedback_check(bridge, 'joint', {'timestamps': [clock[0]]}, bad)[0]
    clock[0] += .1
    assert app._feedback_check(bridge, 'joint', {'timestamps': [clock[0]]}, lambda: 42) == (True, 42)
    assert app.feedback_monitor(bridge).last_report['recovered']


def test_continuous_new_bad_feedback_waits_one_second_and_keeps_evidence(app, clock):
    bridge = SimpleNamespace()
    def bad():
        raise app.TeleopFeedbackError('persistent joint feedback')
    for tick in range(20):
        clock[0] = 100 + tick * .05
        assert not app._feedback_check(bridge, 'joint', {'timestamps': [clock[0]]}, bad)[0]
    clock[0] = 101
    with pytest.raises(RuntimeError, match='连续 1 秒未恢复') as caught:
        app._feedback_check(bridge, 'joint', {'timestamps': [clock[0]]}, bad)
    assert caught.value.feedback_evidence['consecutive_samples'] == 21
    assert caught.value.feedback_evidence['duration_s'] == pytest.approx(1)


def test_invalid_numbers_are_not_treated_as_a_recoverable_feedback_condition(app, clock):
    def invalid():
        raise ValueError('nonfinite input')
    with pytest.raises(ValueError, match='nonfinite'):
        app._feedback_check(SimpleNamespace(), 'joint', {'timestamps': [clock[0]]}, invalid)
    assert clock[0] == 100


def test_preparation_waits_for_the_last_valid_target_without_advancing_then_recovers(app, clock):
    actual = np.zeros(6)
    goal = np.array([0, 2, -4, 0, 2, 0])
    writes = []
    rebased = [False]

    class Source:
        def sample(self):
            return JoyconSample(np.zeros(6), 0, 0, {'sr': not rebased[0]})
        def rebase_pose(self, pose):
            rebased[0] = True

    class Bridge:
        def health(self, **kwargs):
            if clock[0] >= 100.5 and writes:
                actual[:] = writes[-1][1]
            return {'joints_mdeg': (actual*1000).tolist(), 'motion_status': 0,
                    'timestamps': [clock[0]]}
        def read_pose(self):
            return np.array([.055, 0, .22, 0, 85, 0])
        def send_joints(self, target, **kwargs):
            writes.append((clock[0], target.copy()))
        def pause(self):
            assert rebased[0] or np.max(abs(actual-goal)) <= .4

    assert app._prepare_start(Bridge(), Source(), None, np.stack([np.zeros(6), goal]),
                              deadman_button='sr', stop_button='x', rate_hz=20)
    assert sum(stamp < 100.5 for stamp, _ in writes) == 5
    assert writes[5][0] - writes[4][0] >= .25
    np.testing.assert_allclose(actual, goal)


def test_x_remains_immediate_while_waiting_for_feedback(app, clock):
    buttons = iter([{'sr': True}, {'x': True}])
    class Source:
        def sample(self):
            return JoyconSample(np.zeros(6), 0, 0, next(buttons))
    class Bridge:
        def health(self, **kwargs):
            return {'joints_mdeg': [0, -101, -65, 0, 0, 0], 'motion_status': 0,
                    'timestamps': [clock[0]]}
    assert not app._prepare_start(Bridge(), Source(), None, np.array([[0]*6, [0,2,-4,0,2,0]]),
                                  deadman_button='sr', stop_button='x', rate_hz=20)
    assert clock[0] == pytest.approx(100.05)


def test_real_controller_fault_is_not_delayed(app, clock):
    class Source:
        def sample(self):
            return JoyconSample(np.zeros(6), 0, 0, {'sr': True})
    class Bridge:
        def health(self, **kwargs):
            raise RuntimeError('主控制器报告异常')
    with pytest.raises(RuntimeError, match='主控制器'):
        app._prepare_start(Bridge(), Source(), None, np.array([[0]*6, [0,2,-4,0,2,0]]),
                           deadman_button='sr', stop_button='x', rate_hz=20)
    assert clock[0] == 100


def test_startup_retries_a_transient_model_snapshot_before_opening_joycon(app, transport, clock, monkeypatch):
    attempts = []
    monkeypatch.setattr(app.PiperTeleopBridge, 'health',
                        lambda self, **kwargs: {'joints_mdeg': [0]*6, 'timestamps': [clock[0]]})
    def plan(*args):
        attempts.append(clock[0])
        if len(attempts) == 1:
            raise app.TeleopFeedbackError('temporary model snapshot')
        return np.array([[0]*6, [0,2,-4,0,2,0]]), np.zeros((2,6))
    monkeypatch.setattr(app, 'make_start_path', plan)
    monkeypatch.setattr(app, '_screen_start_path', lambda path: None)
    monkeypatch.setattr(app, '_prepare_start', lambda *args, **kwargs: False)
    assert app.main(['--prepare-start', '--execute', '--confirm-risk']) == 0
    assert attempts == pytest.approx([100, 100.02])
    assert transport == ['open', 'pause', 'close']


def test_teleop_feedback_recovery_rebases_and_discards_targets_from_the_wait(app, clock):
    joints = np.array([0, 20, -40, 0, 20, 0.])
    actual = np.array([.052, 0, .381, 0, 85, 0.])
    phase = [0]
    writes, pauses, rebases = [], [], []
    class Source:
        def sample(self):
            phase[0] += 1
            buttons = {'x': True} if phase[0] == 5 else {'sr': True}
            target = actual.copy()
            if phase[0] >= 2:
                target[2] += .03
            return JoyconSample(target, 0, 0, buttons)
        def rebase_pose(self, pose):
            rebases.append(phase[0])
            return JoyconSample(pose.copy(), 0, 0, {'sr': True})
    class Bridge:
        def health(self, **kwargs):
            q = joints.copy()
            if phase[0] == 3:
                q[1] = -.101
            return {'joints_mdeg': (q*1000).tolist(), 'timestamps': [clock[0]]}
        def read_pose(self):
            return actual.copy()
        def send_endpoint(self, target):
            writes.append(phase[0])
        def pause(self):
            pauses.append(phase[0])
    app._execute(Bridge(), Source(), None, {},
                 deadman_button='sr', stop_button='x', duration_s=2, rate_hz=20)
    assert writes == [2]
    assert pauses == [3]
    assert rebases == [1, 4]




def test_deadman_release_pauses_before_the_next_feedback_check_during_a_wait(app, clock):
    phase = [0]
    paused = []
    writes = []
    class Source:
        def sample(self):
            phase[0] += 1
            buttons = {'sr': True} if phase[0] <= 6 else {'sr': False} if phase[0] == 7 else {'x': True}
            return JoyconSample(np.zeros(6), 0, 0, buttons)
    class Bridge:
        def health(self, **kwargs):
            if phase[0] == 7:
                assert paused == [7]
            return {'joints_mdeg': [0]*6, 'motion_status': 0, 'timestamps': [clock[0]]}
        def send_joints(self, target, **kwargs):
            writes.append(phase[0])
        def pause(self):
            paused.append(phase[0])
    assert not app._prepare_start(Bridge(), Source(), None, np.array([[0]*6, [0,2,-4,0,2,0]]),
                                  deadman_button='sr', stop_button='x', rate_hz=20)
    assert writes == [1, 2, 3, 4, 5]
    assert paused == [7]
    assert clock[0] < 101


def test_native_stream_advances_at_50hz_despite_encoder_lag_and_records_response(app, clock):
    phase = [0]
    actual = np.array([.052, 0, .381, 0, 85, 0.])
    writes, pauses = [], []
    log = io.StringIO()

    class Source:
        def sample(self):
            phase[0] += 1
            pose = actual.copy()
            pose[2] += min(50, phase[0]-1)*.002
            buttons = {'x': True} if phase[0] == 55 else {'sr': phase[0] < 54, 'r': phase[0] <= 51}
            return JoyconSample(pose, 0, 0, buttons)
        def rebase_pose(self, pose):
            return JoyconSample(pose.copy(), 0, 0, {'sr': True})
        def diagnostics(self):
            return {'input_age_s': {'joycon': .01}, 'stick_evdev': [0, 0], 'stick_normalized': [0, 0]}

    class Bridge:
        def health(self, **kwargs):
            return {'joints_mdeg': [0, 20000, -40000, 0, 20000, 0], 'timestamps': [clock[0]]}
        def read_pose(self):
            return actual.copy()
        def send_endpoint(self, target):
            writes.append((clock[0], target.copy()))
        def send_joints(self, target):
            raise AssertionError('the realtime path must not solve or send local joint steps')
        def pause(self):
            pauses.append(phase[0])

    app._execute(Bridge(), Source(), None, {}, deadman_button='sr', stop_button='x',
                 duration_s=0, rate_hz=50, telemetry=log)
    assert len(writes) == 52
    np.testing.assert_allclose(np.diff([t for t, _ in writes]), .02, atol=1e-10)
    np.testing.assert_allclose([q[2]-actual[2] for _, q in writes[:50]], np.arange(1, 51)*.002)
    np.testing.assert_allclose(writes[-1][1], writes[49][1])
    assert pauses == [54]
    cycles = [row for row in map(json.loads, log.getvalue().splitlines()) if row['event'] == 'cycle']
    assert cycles[1]['buttons']['r']
    assert cycles[1]['input']['input_age_s']['joycon'] == .01
    assert cycles[1]['target_pose_xyz_deg'][2] == pytest.approx(.383)
    assert cycles[1]['actual_pose_xyz_deg'][2] == .381
    assert cycles[1]['loop_interval_ms'] == pytest.approx(20)


def test_short_joycon_gap_pauses_then_rebases_without_replaying_accumulated_targets(app, clock):
    phase = [0]
    actual = np.array([.052, 0, .381, 0, 85, 0.])
    writes, pauses, rebases = [], [], []

    class Source:
        def sample(self):
            phase[0] += 1
            if phase[0] in (3, 4):
                raise app.JoyconInputStaleError('report gap')
            pose = actual.copy()
            pose[2] += .2 if phase[0] == 5 else .002
            return JoyconSample(pose, 0, 0, {'x': True} if phase[0] == 7 else {'sr': True})
        def rebase_pose(self, pose):
            rebases.append(phase[0])
            return JoyconSample(pose.copy(), 0, 0, {'sr': True})

    class Bridge:
        def health(self, **kwargs):
            return {'joints_mdeg': [0, 20000, -40000, 0, 20000, 0]}
        def read_pose(self):
            return actual.copy()
        def send_endpoint(self, target):
            writes.append((phase[0], target.copy()))
        def pause(self):
            pauses.append(phase[0])

    app._execute(Bridge(), Source(), None, {}, deadman_button='sr', stop_button='x', duration_s=0, rate_hz=50)
    assert rebases == [1, 5]
    assert pauses == [3]
    assert [phase for phase, _ in writes] == [2, 6]
    assert all(target[2] == pytest.approx(.383) for _, target in writes)


def test_persistent_joycon_gap_waits_one_second_without_sending_targets(app, clock):
    calls = []
    bridge = SimpleNamespace(pause=lambda: calls.append('pause'), health=lambda **kwargs: {})
    def stale():
        raise app.JoyconInputStaleError('report gap')
    source = SimpleNamespace(sample=stale)
    for _ in range(50):
        assert app._sample_or_wait(bridge, source) is None
        clock[0] += .02
    clock[0] = 101.001
    with pytest.raises(app.JoyconInputStaleError, match='1 秒仍未恢复'):
        app._sample_or_wait(bridge, source)
    assert calls == ['pause']


def test_old_joint_ik_config_is_rejected_before_opening_hardware(app, transport, tmp_path):
    config = tmp_path / 'old.yaml'
    config.write_text('robot:\n  control_backend: joint_ik\n')
    with pytest.raises(ValueError, match='cartesian'):
        app.main(['--config', str(config), '--execute', '--confirm-risk'])
    assert not transport


def test_normal_session_saves_start_stop_and_end_log(app, transport):
    app.main(['--execute', '--confirm-risk'])
    logs = list(app.TELEMETRY_ROOT.glob('*/teleop.jsonl'))
    assert len(logs) == 1
    records = [json.loads(row) for row in logs[0].read_text().splitlines()]
    assert [row['event'] for row in records] == ['start', 'operator_stop', 'end']
    assert records[0]['config']['robot']['speed_percent'] == 18
