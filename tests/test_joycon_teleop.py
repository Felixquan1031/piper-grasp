import numpy as np
import pytest
import sys
from types import SimpleNamespace
from scipy.spatial.transform import Rotation

from eye_in_hand_toolkit.joycon_teleop import (
    PoseLimits,
    JoyconPoseSource,
    PiperTeleopBridge,
    TeleopFeedbackError,
    bound_pose_step,
    check_cartesian_start,
    euler_near_reference,
    orientation_distance_deg,
    pose_to_piper_units,
    shortest_angle_delta_deg,
)


def test_pose_limits_clamp_reports_limit():
    limits = PoseLimits((0.1, -0.2, 0.05, -90, -90, -90), (0.4, 0.2, 0.4, 90, 90, 90))
    value, clipped = limits.clamp((0.5, 0, 0.1, 0, 120, 0))
    assert clipped
    np.testing.assert_allclose(value, [0.4, 0, 0.1, 0, 90, 0])


def test_bound_pose_step_wraps_orientation_at_180_degrees():
    actual = [0.2, 0.0, 0.2, 179.0, 0.0, -179.0]
    target = [0.2, 0.0, 0.2, -179.0, 0.0, 179.0]
    value = bound_pose_step(actual, target, 0.01, 2.0)
    np.testing.assert_allclose(value[:3], actual[:3])
    assert orientation_distance_deg(value[3:], actual[3:]) == pytest.approx(2)
    assert orientation_distance_deg(value[3:], target[3:]) < orientation_distance_deg(actual[3:], target[3:])


def test_recorded_euler_branch_flip_is_not_a_workspace_violation():
    limits = PoseLimits((0.02, -0.2, 0.08, -35, 50, -45), (0.4, 0.2, 0.34, 35, 120, 45))
    actual = [0.054344, -0.000030, 0.221477, -177.512, 88.054, -179.712]
    equivalent = [2.488, 91.946, 0.288]
    assert limits.contains(actual)
    clamped, clipped = limits.clamp(actual)
    assert not clipped
    np.testing.assert_allclose(clamped[3:], equivalent, atol=1e-10)
    assert orientation_distance_deg(actual[3:], equivalent) < 1e-10


def test_rotation_step_does_not_interpolate_through_a_false_180_degree_jump():
    actual = [0.054344, 0, 0.221477, -177.512, 88.054, -179.712]
    target = [0.054344, 0, 0.221477, 2.488, 92.946, 0.288]
    result = bound_pose_step(actual, target, 0.003, 0.2)
    assert orientation_distance_deg(actual[3:], result[3:]) == pytest.approx(0.2)
    assert orientation_distance_deg(result[3:], target[3:]) == pytest.approx(0.8)
    normalized = euler_near_reference(result[3:], actual[3:])
    assert np.max(np.abs(normalized - actual[3:])) < 0.3


def test_equivalent_euler_representation_does_not_request_any_rotation():
    actual = [0.054344, 0, 0.221477, -177.512, 88.054, -179.712]
    target = [0.054344, 0, 0.221477, 2.488, 91.946, 0.288]
    np.testing.assert_allclose(bound_pose_step(actual, target, 0.003, 2), actual)


def test_rotation_step_remains_valid_at_exact_pitch_gimbal_lock():
    actual = [0.1, 0, 0.2, 10, 89, 20]
    target = [0.1, 0, 0.2, 10, 91, 20]
    result = bound_pose_step(actual, target, 0.003, 1)
    assert orientation_distance_deg(actual[3:], result[3:]) == pytest.approx(1)
    assert orientation_distance_deg(result[3:], target[3:]) == pytest.approx(1)


def test_sdk_angles_are_wrapped_without_changing_the_rotation():
    units = pose_to_piper_units([0.2, 0, 0.2, 181, 92, -181])
    assert units[3:] == (-179000, 92000, 179000)
    expected = Rotation.from_euler('xyz', [181, 92, -181], degrees=True)
    actual = Rotation.from_euler('xyz', np.array(units[3:])/1000, degrees=True)
    assert (actual.inv()*expected).magnitude() < 1e-12


def test_pose_to_piper_units_uses_millimetre_thousandths_and_millidegrees():
    assert pose_to_piper_units([0.123456, -0.02, 0.3, 1.234, -2.0, 90.0]) == (
        123456,
        -20000,
        300000,
        1234,
        -2000,
        90000,
    )


def test_shortest_angle_delta_is_signed():
    np.testing.assert_allclose(shortest_angle_delta_deg([179, -179], [-179, 179]), [-2, 2])


def test_held_deadman_cannot_survive_stale_joycon_reports(monkeypatch, fake_stick):
    import eye_in_hand_toolkit.joycon_teleop as teleop

    clock = [100.0]
    monkeypatch.setattr(teleop.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(teleop.time, "sleep", lambda _seconds: None)

    class Handle:
        def register_update_hook(self, callback):
            callback(self)

    controller = SimpleNamespace(joycon=Handle(), gyro=Handle(), button=Handle())
    for attribute in JoyconPoseSource._RIGHT_BUTTONS.values():
        setattr(controller.button, attribute, False)
    controller.button.right_sr = True
    controller.get_control = lambda mode: ([0.2, 0, 0.2, 0, 0, 0], 1, 0)
    monkeypatch.setitem(sys.modules, "joyconrobotics", SimpleNamespace(JoyconRobotics=lambda **kwargs: controller))
    source = JoyconPoseSource(
        device="right",
        initial_pose_xyz_deg=[0.2, 0, 0.2, 0, 0, 0],
        limits=PoseLimits((0.1, -0.2, 0.05, -90, -90, -90), (0.4, 0.2, 0.4, 90, 90, 90)),
        initial_gripper_state=1,
    )
    assert source.sample().buttons["sr"]
    clock[0] += 0.6
    with pytest.raises(RuntimeError, match="输入已过期"):
        source.sample()


def test_orientation_uses_relative_hand_angles_and_rebases_after_pause(monkeypatch, fake_stick):
    import eye_in_hand_toolkit.joycon_teleop as teleop

    monkeypatch.setattr(teleop.time, "sleep", lambda _seconds: None)
    raw = np.array([0.2, 0, 0.2, 21.0, -10.0, 179.0])

    class Handle:
        def register_update_hook(self, callback):
            callback(self)

    controller = SimpleNamespace(joycon=Handle(), gyro=Handle(), button=Handle())
    for attribute in JoyconPoseSource._RIGHT_BUTTONS.values():
        setattr(controller.button, attribute, False)

    def get_control(mode):
        return np.r_[raw[:3], np.deg2rad(raw[3:])], 1, 0

    controller.get_control = get_control
    controller.set_position = lambda xyz: raw.__setitem__(slice(0, 3), xyz)
    received = {}

    def create_controller(**kwargs):
        received.update(kwargs)
        return controller

    monkeypatch.setitem(sys.modules, "joyconrobotics", SimpleNamespace(JoyconRobotics=create_controller))
    initial = [0.2, 0, 0.2, 30.0, -45.0, 10.0]
    source = JoyconPoseSource(
        device="right", initial_pose_xyz_deg=initial,
        limits=PoseLimits((0.1, -0.2, 0.05, -90, -90, -90), (0.4, 0.2, 0.4, 90, 90, 90)),
        initial_gripper_state=1, euler_reverse=[-1, 1, -1],
    )
    assert received["offset_euler_rad"] == [0, 0, 0]
    np.testing.assert_allclose(source.sample().pose_xyz_deg, initial)
    raw[3:] = [26.0, -13.0, -179.0]
    np.testing.assert_allclose(source.sample().pose_xyz_deg[3:], [35, -48, 12])

    actual = [0.25, 0.01, 0.18, 31, -42, 8]
    np.testing.assert_allclose(source.rebase_pose(actual).pose_xyz_deg, actual)
    np.testing.assert_allclose(source.sample().pose_xyz_deg, actual)
    raw[3:] = [27, -12, -178]
    np.testing.assert_allclose(source.sample().pose_xyz_deg[3:], [32, -41, 9])
    source.close()


def test_unrestricted_source_does_not_apply_upstream_xyz_limits(monkeypatch, fake_stick):
    import eye_in_hand_toolkit.joycon_teleop as teleop

    monkeypatch.setattr(teleop.time, "sleep", lambda _seconds: None)

    class Handle:
        def register_update_hook(self, callback):
            callback(self)

    controller = SimpleNamespace(joycon=Handle(), gyro=Handle(), button=Handle())
    for attribute in JoyconPoseSource._RIGHT_BUTTONS.values():
        setattr(controller.button, attribute, False)
    controller.get_control = lambda _mode: ([0.42, 0.21, 0.36, 0, 0, 0], 1, 0)
    received = {}

    def create_controller(**kwargs):
        received.update(kwargs)
        return controller

    monkeypatch.setitem(sys.modules, 'joyconrobotics', SimpleNamespace(JoyconRobotics=create_controller))
    source = JoyconPoseSource(device='right', initial_pose_xyz_deg=[0.42, 0.21, 0.36, 0, 0, 0],
                             limits=None, initial_gripper_state=1)
    assert received['limit_dof'] is False
    np.testing.assert_allclose(source.sample().pose_xyz_deg[:3], [0.42, 0.21, 0.36])
    source.close()


@pytest.fixture
def startup_feedback(monkeypatch):
    import can
    import eye_in_hand_toolkit.joycon_teleop as teleop

    clock = [100.0]
    monkeypatch.setattr(teleop.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(teleop.time, "time", lambda: clock[0])
    monkeypatch.setattr(teleop, "read_state", lambda _robot: {"timestamps": [100.0] * 3})
    low = SimpleNamespace(**{f"motor_{i}": SimpleNamespace(can_id=0x260+i) for i in range(1, 7)})
    robot = SimpleNamespace(
        GetArmLowSpdInfoMsgs=lambda: low,
        GetArmEndPoseMsgs=lambda: SimpleNamespace(time_stamp=100.0),
        GetArmGripperMsgs=lambda: SimpleNamespace(time_stamp=100.0),
    )
    bridge = object.__new__(PiperTeleopBridge)
    bridge.robot = robot
    bridge.can_interface = "can_test"
    bridge.feedback_stale_s = 0.5
    closed = []

    def frames(ids):
        pending = iter(ids)

        class Listener:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                closed.append(True)

            def recv(self, timeout):
                clock[0] += min(0.005, timeout)
                value = next(pending, None)
                return None if value is None else SimpleNamespace(arbitration_id=value, is_error_frame=False)

        monkeypatch.setattr(can, "Bus", lambda **kwargs: Listener())

    return bridge, frames, closed


def test_startup_waits_for_complete_first_can_cycle(startup_feedback):
    bridge, frames, closed = startup_feedback
    frames([*range(0x2A1, 0x2A9), *range(0x261, 0x267)])
    bridge.wait_for_feedback(timeout_s=0.2)
    assert closed == [True]


def test_fresh_group_timestamp_cannot_hide_missing_pose_frame(startup_feedback):
    bridge, frames, closed = startup_feedback
    frames([value for value in [*range(0x2A1, 0x2A9), *range(0x261, 0x267)] if value != 0x2A4])
    with pytest.raises(RuntimeError, match="0x2A4"):
        bridge.wait_for_feedback(timeout_s=0.2)
    assert closed == [True]


@pytest.mark.parametrize("joints", [[0] * 6, [500, 500, -500, 500, 500, 500]])
def test_cartesian_start_rejects_the_unverified_zero_joint_posture(joints):
    with pytest.raises(RuntimeError, match="零位附近"):
        check_cartesian_start({"joints_mdeg": joints})


def test_working_posture_still_must_obey_joint_limits():
    check_cartesian_start({"joints_mdeg": [0, 20000, -40000, 0, 10000, 0]})
    with pytest.raises(TeleopFeedbackError, match="超出名义范围"):
        check_cartesian_start({"joints_mdeg": [0, -5000, -40000, 0, 10000, 0]})


def test_health_reports_target_limit_status_even_when_error_bitmask_is_zero(monkeypatch):
    import eye_in_hand_toolkit.joycon_teleop as teleop

    monkeypatch.setattr(teleop.time, "time", lambda: 100.0)
    state = {"timestamps": [100.0] * 3, "arm_status": 4, "error_code": 0,
             "mode": 1, "move_mode": 0, "joints_mdeg": [0] * 6}
    monkeypatch.setattr(teleop, "read_state", lambda _robot: state)
    bridge = object.__new__(PiperTeleopBridge)
    bridge.robot = object()
    with pytest.raises(ValueError, match="arm_status=0x04（目标角度超限）.*error_code=0x0000"):
        bridge.health()


@pytest.mark.parametrize("speed_percent", [5, 18, 20])
def test_replacement_target_keeps_configured_speed_before_resuming_a_paused_plan(speed_percent):
    calls = []
    bridge = object.__new__(PiperTeleopBridge)
    bridge._plan_paused = True
    bridge._closed = False
    bridge.speed_percent = speed_percent
    bridge.robot = SimpleNamespace(
        MotionCtrl_1=lambda *args: calls.append(("track", args)),
        MotionCtrl_2=lambda *args: calls.append(("mode", args)),
        EndPoseCtrl=lambda *args: calls.append(("pose", args)),
        JointCtrl=lambda *args: calls.append(("joints", args)),
    )
    bridge.send_endpoint([0.055, 0, 0.22, 0, 85, 0])
    assert [name for name, _ in calls] == ["mode", "pose", "track"]
    assert calls[0] == ("mode", (1, 0, speed_percent, 0))
    assert calls[-1] == ("track", (0, 2, 0))
    bridge.pause()
    calls.clear()
    bridge.send_joints([0, 2, -4, 0, 2, 0])
    assert [name for name, _ in calls] == ["joints", "mode", "joints", "track"]
    assert calls[1] == ("mode", (1, 1, speed_percent, 0))
    assert calls[0] == calls[2] == ("joints", (0, 2000, -4000, 0, 2000, 0))


def test_preparation_speed_cap_does_not_change_the_18_percent_teleop_speed():
    calls = []
    bridge = object.__new__(PiperTeleopBridge)
    bridge._plan_paused = False
    bridge.speed_percent = 18
    bridge.robot = SimpleNamespace(
        MotionCtrl_2=lambda *args: calls.append(args),
        JointCtrl=lambda *args: None,
    )
    bridge.send_joints([0, 2, -4, 0, 2, 0], max_speed_percent=5)
    bridge.send_joints([0, 2, -4, 0, 2, 0])
    assert calls == [(1, 1, 5, 0), (1, 1, 18, 0)]
    assert bridge.speed_percent == 18


def test_small_negative_target_is_still_rejected_without_a_write():
    bridge = object.__new__(PiperTeleopBridge)
    with pytest.raises(ValueError, match="超出名义范围"):
        bridge.send_joints([0, -.039, -4, 0, 2, 0])


@pytest.mark.parametrize("cap", [0, 21, float("nan")])
def test_invalid_joint_speed_cap_is_rejected_before_any_write(cap):
    bridge = object.__new__(PiperTeleopBridge)
    bridge.speed_percent = 18
    with pytest.raises(ValueError, match="speed cap"):
        bridge.send_joints([0, 2, -4, 0, 2, 0], max_speed_percent=cap)


@pytest.fixture
def fake_stick(monkeypatch):
    import eye_in_hand_toolkit.joycon_teleop as teleop
    stick = SimpleNamespace(read=lambda: np.zeros(2), close=lambda: None,
                            raw=[0, 0], normalized=np.zeros(2), path='/fake/event')
    monkeypatch.setattr(teleop, '_CalibratedStick', lambda device: stick)
    return stick


@pytest.mark.parametrize('raw, expected', [([1114, -1026], [0, 0]),
                                          ([32767, 0], [1, 0]),
                                          ([-32767, 0], [-1, 0]),
                                          ([0, -32767], [0, -1])])
def test_kernel_calibrated_stick_has_deadzone_and_full_directional_range(monkeypatch, raw, expected):
    import struct
    import eye_in_hand_toolkit.joycon_teleop as teleop
    stick = teleop._CalibratedStick.__new__(teleop._CalibratedStick)
    stick.fd, stick.axes, stick.raw = 10, (3, 4), [0, 0]
    def ioctl(fd, command, buffer):
        assert fd == 10 and len(buffer) == 24
        axis = command - 0x80184540
        assert axis in (3, 4)
        return struct.pack('6i', raw[axis-3], -32767, 32767, 0, 500, 0)
    monkeypatch.setattr(teleop.fcntl, 'ioctl', ioctl)
    np.testing.assert_allclose(stick.read(), expected)
    assert stick.raw == raw


def test_partial_stick_deflection_is_proportional_and_diagonal_speed_is_bounded(monkeypatch):
    import struct
    import eye_in_hand_toolkit.joycon_teleop as teleop
    stick = teleop._CalibratedStick.__new__(teleop._CalibratedStick)
    stick.fd, stick.axes, stick.raw = 10, (3, 4), [0, 0]
    raw = [16384, 0]
    monkeypatch.setattr(teleop.fcntl, 'ioctl', lambda fd, cmd, buf:
                        struct.pack('6i', raw[cmd-0x80184543], -32767, 32767, 0, 500, 0))
    assert .42 < stick.read()[0] < .45
    raw[:] = [32767, -32767]
    assert np.linalg.norm(stick.read()) == pytest.approx(1)


def test_r_and_calibrated_stick_integrate_real_time_and_rebase_directions(monkeypatch, fake_stick):
    import eye_in_hand_toolkit.joycon_teleop as teleop
    clock = [100.]
    monkeypatch.setattr(teleop.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(teleop.time, 'sleep', lambda seconds: None)
    class Handle:
        def register_update_hook(self, hook):
            hook(self)
    controller = SimpleNamespace(joycon=Handle(), gyro=Handle(), button=Handle())
    for attribute in JoyconPoseSource._RIGHT_BUTTONS.values():
        setattr(controller.button, attribute, False)
    raw = np.array([.2, 0, .2, 21, -10, 179.])
    controller.get_control = lambda mode: (np.r_[raw[:3], np.deg2rad(raw[3:])], 0, 0)
    monkeypatch.setitem(sys.modules, 'joyconrobotics', SimpleNamespace(JoyconRobotics=lambda **kwargs: controller))
    source = JoyconPoseSource(device='right', initial_pose_xyz_deg=[.2, 0, .2, 0, 0, 0],
                             limits=None, initial_gripper_state=0, linear_speed_m_s=.1)
    def sample():
        clock[0] += .02
        source._last_reports = dict.fromkeys(source._last_reports, clock[0])
        return source.sample().pose_xyz_deg.copy()
    controller.button.r = True
    for _ in range(100):
        pose = sample()
    np.testing.assert_allclose(pose[:3], [.2, 0, .4], atol=1e-10)
    controller.button.r = False
    np.testing.assert_allclose(sample()[:3], [.2, 0, .4], atol=1e-10)
    fake_stick.read = lambda: np.array([0, -1.])
    for _ in range(50):
        pose = sample()
    np.testing.assert_allclose(pose[:3], [.3, 0, .4], atol=1e-10)
    fake_stick.read = lambda: np.zeros(2)
    controller.button.stick_r_btn = True
    np.testing.assert_allclose(sample()[:3], [.3, 0, .398], atol=1e-10)
    source.close()
