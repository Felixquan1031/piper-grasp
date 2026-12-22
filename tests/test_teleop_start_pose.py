import numpy as np
import pytest

from eye_in_hand_toolkit.joycon_teleop import PoseLimits, TeleopFeedbackError
from eye_in_hand_toolkit.jog_control import check_targets
from eye_in_hand_toolkit.piper_teleop_ik import PiperTeleopIK
from eye_in_hand_toolkit.teleop_start_pose import check_start_corridor, make_start_path, next_start_target


LIMITS = PoseLimits((0.02, -0.2, 0.08, -35, 50, -45), (0.4, 0.2, 0.50, 35, 120, 45))
FEEDBACK = np.array([0.054952, 0, 0.203386, 0, 85, 0])


def test_start_plan_leaves_joint_boundaries_without_a_cartesian_command():
    path, poses = make_start_path([0] * 6, FEEDBACK, LIMITS)
    np.testing.assert_allclose(path[0], [0] * 6)
    np.testing.assert_allclose(path[-1], [0, 20, -40, 0, 20, 0])
    assert all(LIMITS.contains(pose) for pose in poses)
    assert poses[-1, 2] - poses[0, 2] == pytest.approx(0.177400759, abs=1e-8)
    np.testing.assert_allclose(poses[:, 3:], np.tile([0, 85, 0], (len(poses), 1)), atol=1e-8)


def test_unknown_model_is_rejected():
    with pytest.raises(RuntimeError, match="模型不一致"):
        make_start_path([0] * 6, FEEDBACK + [0.02, 0, 0, 0, 0, 0], LIMITS)


def test_start_plan_cannot_enlarge_cartesian_workspace():
    tight = PoseLimits((0.02, -0.2, 0.08, -35, 50, -45), (0.4, 0.2, 0.21, 35, 120, 45))
    with pytest.raises(RuntimeError, match="离开当前配置的工作空间"):
        make_start_path([0] * 6, FEEDBACK, tight)


def test_each_preparation_step_keeps_joint_motion_coordinated_and_bounded():
    target = next_start_target([0] * 6, [0, 2, -4, 0, 2, 0])
    np.testing.assert_allclose(target, [0, 0.05, -0.1, 0, 0.05, 0])
    check_start_corridor(target, [0] * 6, [0, 2, -4, 0, 2, 0])
    with pytest.raises(RuntimeError, match="离开已检查的路径"):
        check_start_corridor([1, 0, 0, 0, 0, 0], [0] * 6, [0, 2, -4, 0, 2, 0])


@pytest.mark.parametrize("j2,j3", [(-0.039, -0.065), (-0.1, 0.1)])
def test_small_boundary_feedback_keeps_raw_reading_and_all_commands_in_range(j2, j3):
    current = np.array([0, j2, j3, 0, 0, 0])
    goal = np.array([0, 2, -4, 0, 2, 0])
    path, _ = make_start_path(current, PiperTeleopIK().pose(current), LIMITS)
    np.testing.assert_array_equal(path[0], current)
    for target in path[1:]:
        check_targets(target * 1000)
    check_start_corridor(current, np.zeros(6), goal)
    target = next_start_target(current, goal)
    check_targets(target * 1000)
    assert np.max(np.abs(target - current)) <= 0.100000001
    np.testing.assert_array_equal(current, [0, j2, j3, 0, 0, 0])


def test_feedback_beyond_the_boundary_allowance_still_stops_preparation():
    current = np.array([0, -0.101, -0.065, 0, 0, 0])
    with pytest.raises(TeleopFeedbackError, match="反馈.*0.1°"):
        make_start_path(current, PiperTeleopIK().pose(current), LIMITS)
    with pytest.raises(TeleopFeedbackError, match="反馈.*0.1°"):
        check_start_corridor(current, np.zeros(6), [0, 2, -4, 0, 2, 0])


def test_preparation_never_clips_an_invalid_goal_into_range():
    with pytest.raises(ValueError, match="超出名义范围"):
        next_start_target(np.zeros(6), [0, 181, -4, 0, 2, 0])


def test_boundary_correction_cannot_exceed_a_smaller_requested_step():
    with pytest.raises(RuntimeError, match="超过准备单步"):
        next_start_target([0, -.1, 0, 0, 0, 0], [0, 2, -4, 0, 2, 0], max_step_deg=.01)


def test_nonzero_current_posture_is_screened_at_quarter_degree_intervals():
    current = np.array([.613, 1.976, -3.99, -29.837, 2.006, 30.308])
    path, poses = make_start_path(current, PiperTeleopIK().pose(current), None)
    np.testing.assert_allclose(path[0], current)
    np.testing.assert_allclose(path[-1], [0, 20, -40, 0, 20, 0])
    assert np.max(np.abs(np.diff(path, axis=0))) <= .250001
    assert .38 < poses[-1, 2] < .39
